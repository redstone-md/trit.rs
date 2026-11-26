//! Constrained decoding: a [`Constraint`] consulted for every sampled token,
//! and an incremental JSON validator guided by a JSON Schema subset.
//!
//! [`JsonMachine`] reads a JSON document byte by byte and rejects any byte
//! that cannot lead to a document valid against its [`Schema`], so text it
//! accepted can always be completed ([`JsonMachine::completion`] finds a
//! short completion). It never accepts a prefix without a valid continuation,
//! which is what lets a sampler mask tokens without ever getting stuck.
//!
//! Supported schema keywords: `type` (also arrays of types), `properties`,
//! `required`, `additionalProperties`, `items`, `enum`, `const`, `anyOf` /
//! `oneOf` (as alternatives), `allOf` of one schema, `nullable` and local
//! `$ref`s (`#`, `#/$defs/…`, `#/definitions/…`). Other keywords are ignored.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;

use crate::{bail, Result};

/// A rule on the text a model may generate, checked token by token.
pub trait Constraint {
    /// Whether text with these bytes may come next.
    fn allows(&self, bytes: &[u8]) -> bool;

    /// Accept the bytes of a generated token (which [`Constraint::allows`] approved).
    fn advance(&mut self, bytes: &[u8]);

    /// Whether the text may end here (an end-of-turn token is allowed).
    fn can_end(&self) -> bool;

    /// Bytes that complete the output from here (empty when it may end now),
    /// used to close it before the token budget runs out; `None` if unknown.
    fn completion(&self) -> Option<Vec<u8>> {
        None
    }

    /// [`Constraint::completion`] after `bytes` (`None` if they are not allowed).
    fn completion_after(&self, bytes: &[u8]) -> Option<Vec<u8>> {
        let _ = bytes;
        None
    }

    /// An independent copy of the current state (speculative decoding checks
    /// draft tokens on it); `None` if the constraint cannot be copied.
    fn fork(&self) -> Option<Box<dyn Constraint>> {
        None
    }
}

/// Index of a schema node.
type NodeId = usize;

/// Node accepting any JSON value.
const ANY: NodeId = 0;
/// Node accepting nothing (schema `false`).
const NEVER: NodeId = 1;

/// Consecutive whitespace bytes allowed between JSON tokens, so that a weak
/// model cannot pad forever.
const MAX_WS: u8 = 24;
/// Longest accepted number, in bytes.
const MAX_NUMBER: u8 = 32;
/// Most exponent digits of a number.
const MAX_EXPONENT: u8 = 2;
/// Parse states kept alive at once (alternatives of `anyOf`).
const MAX_STATES: usize = 64;
/// `$ref` / single-alternative hops followed when a value starts.
const MAX_HOPS: u8 = 32;
/// Nesting of schemas compiled at once.
const MAX_SCHEMA_DEPTH: usize = 64;

mod types {
    pub const OBJECT: u8 = 1;
    pub const ARRAY: u8 = 2;
    pub const STRING: u8 = 4;
    pub const NUMBER: u8 = 8;
    pub const INTEGER: u8 = 16;
    pub const BOOLEAN: u8 = 32;
    pub const NULL: u8 = 64;
    pub const ALL: u8 = 127;

    /// Bit of a JSON Schema type name (unknown names give none).
    pub fn parse(name: &str) -> u8 {
        match name {
            "object" => OBJECT,
            "array" => ARRAY,
            "string" => STRING,
            "number" => NUMBER,
            "integer" => INTEGER,
            "boolean" => BOOLEAN,
            "null" => NULL,
            _ => 0,
        }
    }
}

/// A property of an object schema.
#[derive(Debug, Clone)]
struct Prop {
    /// The name as it appears between the quotes of a JSON key.
    key: Vec<u8>,
    node: NodeId,
    required: bool,
}

/// Values of given types, with their structure.
#[derive(Debug, Clone)]
struct Spec {
    types: u8,
    props: Vec<Prop>,
    /// Schema of other keys; `None` forbids them.
    additional: Option<NodeId>,
    /// Properties must appear in their order (and none may be skipped if required).
    ordered: bool,
    items: NodeId,
}

impl Spec {
    fn of_types(types: u8) -> Self {
        Self { types, props: Vec::new(), additional: Some(ANY), ordered: false, items: ANY }
    }
}

#[derive(Debug, Clone)]
enum Node {
    Spec(Spec),
    /// One of these exact serialisations (`enum` / `const`).
    Literal(Vec<Vec<u8>>),
    /// Any of these schemas.
    AnyOf(Vec<NodeId>),
}

/// A compiled JSON Schema (or several, for the alternatives of tool calls).
#[derive(Debug, Clone)]
pub struct Schema {
    nodes: Vec<Node>,
    root: NodeId,
}

impl Schema {
    fn base() -> Self {
        Self { nodes: vec![Node::Spec(Spec::of_types(types::ALL)), Node::AnyOf(Vec::new())], root: ANY }
    }

    /// Any JSON value.
    pub fn any() -> Self {
        Self::base()
    }

    /// Any JSON object (`response_format: json_object`).
    pub fn any_object() -> Self {
        let mut s = Self::base();
        s.root = s.push(Node::Spec(Spec::of_types(types::OBJECT)));
        s
    }

    /// Compile a JSON Schema.
    pub fn compile(schema: &Value) -> Result<Self> {
        let mut s = Self::base();
        s.root = s.add(schema)?;
        Ok(s)
    }

    /// Objects `{"name": <one of the names>, "arguments": <its schema>}` in
    /// that key order: the JSON of a Hermes-style tool call.
    pub fn tool_calls<'a>(tools: impl IntoIterator<Item = (&'a str, &'a Value)>) -> Result<Self> {
        let mut s = Self::base();
        let mut alternatives = Vec::new();
        for (name, parameters) in tools {
            let arguments = s.add(parameters)?;
            let name = s.push(Node::Literal(vec![serde_json::to_vec(name)?]));
            let props = [("name", name), ("arguments", arguments)]
                .iter()
                .map(|(key, node)| Prop { key: key.as_bytes().to_vec(), node: *node, required: true })
                .collect();
            let call = Spec { types: types::OBJECT, props, additional: None, ordered: true, items: ANY };
            alternatives.push(s.push(Node::Spec(call)));
        }
        s.root = s.push(Node::AnyOf(alternatives));
        Ok(s)
    }

    fn push(&mut self, node: Node) -> NodeId {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    /// Compile `schema` into this arena; its `$ref`s resolve against itself.
    fn add(&mut self, schema: &Value) -> Result<NodeId> {
        Compiler { schema: self, root: schema, refs: HashMap::new() }.node(schema, 0)
    }

    fn spec(&self, node: NodeId) -> &Spec {
        match &self.nodes[node] {
            Node::Spec(s) => s,
            _ => unreachable!("object and array frames come from specs"),
        }
    }

    /// Whether the bytes `literals[pick][..pos]` of a literal frame are a whole literal.
    fn literal_done(&self, node: NodeId, pick: usize, pos: usize) -> bool {
        let cands = self.literals(node);
        cands.iter().any(|c| c.as_slice() == &cands[pick][..pos])
    }

    fn literals(&self, node: NodeId) -> &[Vec<u8>] {
        match &self.nodes[node] {
            Node::Literal(c) => c,
            _ => unreachable!("literal frames come from literal nodes"),
        }
    }
}

/// Translation of one JSON Schema document into nodes.
struct Compiler<'a> {
    schema: &'a mut Schema,
    root: &'a Value,
    /// Nodes of the `$ref`s seen so far (also while they are compiled, for recursion).
    refs: HashMap<String, NodeId>,
}

impl Compiler<'_> {
    fn node(&mut self, s: &Value, depth: usize) -> Result<NodeId> {
        if depth > MAX_SCHEMA_DEPTH {
            bail!(Config, "the JSON schema is nested too deeply");
        }
        let m = match s {
            Value::Bool(true) => return Ok(ANY),
            Value::Bool(false) => return Ok(NEVER),
            Value::Object(m) => m,
            _ => bail!(Config, "a JSON schema must be an object or a boolean"),
        };
        if let Some(r) = m.get("$ref") {
            let r = r.as_str().ok_or_else(|| crate::TritError::config("'$ref' must be a string"))?;
            return self.reference(r, depth);
        }
        let nullable = m.get("nullable").and_then(Value::as_bool).unwrap_or(false);
        let with_null = |mut c: Vec<Vec<u8>>| {
            if nullable && !c.iter().any(|v| v == b"null") {
                c.push(b"null".to_vec());
            }
            c
        };
        if let Some(c) = m.get("const") {
            return Ok(self.schema.push(Node::Literal(with_null(vec![serde_json::to_vec(c)?]))));
        }
        if let Some(e) = m.get("enum") {
            let items = e.as_array().ok_or_else(|| crate::TritError::config("'enum' must be an array"))?;
            let c = items.iter().map(serde_json::to_vec).collect::<std::result::Result<Vec<_>, _>>()?;
            return Ok(self.schema.push(Node::Literal(with_null(c))));
        }
        for key in ["anyOf", "oneOf", "allOf"] {
            let Some(alts) = m.get(key) else { continue };
            let alts = alts.as_array().ok_or_else(|| crate::TritError::config(format!("'{key}' must be an array")))?;
            // allOf is only understood with one member (the usual `$ref` wrapper).
            if key == "allOf" && alts.len() != 1 {
                continue;
            }
            let mut ids = alts.iter().map(|a| self.node(a, depth + 1)).collect::<Result<Vec<_>>>()?;
            if nullable {
                ids.push(self.schema.push(Node::Literal(vec![b"null".to_vec()])));
            }
            return Ok(self.schema.push(Node::AnyOf(ids)));
        }
        self.spec(m, nullable, depth).map(|spec| self.schema.push(Node::Spec(spec)))
    }

    fn spec(&mut self, m: &serde_json::Map<String, Value>, nullable: bool, depth: usize) -> Result<Spec> {
        let mut t = match m.get("type") {
            Some(Value::String(name)) => types::parse(name),
            Some(Value::Array(names)) => names.iter().filter_map(Value::as_str).map(types::parse).fold(0, |a, b| a | b),
            _ => 0,
        };
        if t == 0 {
            // No (known) type: infer it from the structure keywords, else anything.
            let object = ["properties", "required", "additionalProperties"].iter().any(|k| m.contains_key(*k));
            t = match (object, m.contains_key("items")) {
                (true, _) => types::OBJECT,
                (false, true) => types::ARRAY,
                _ => types::ALL,
            };
        }
        if nullable {
            t |= types::NULL;
        }
        let mut spec = Spec::of_types(t);
        if let Some(Value::Object(props)) = m.get("properties") {
            for (name, schema) in props {
                let node = self.node(schema, depth + 1)?;
                spec.props.push(Prop { key: json_key(name)?, node, required: false });
            }
        }
        spec.additional = match m.get("additionalProperties") {
            None | Some(Value::Bool(true)) => Some(ANY),
            Some(Value::Bool(false)) => None,
            Some(s) => Some(self.node(s, depth + 1)?),
        };
        if let Some(Value::Array(required)) = m.get("required") {
            for name in required.iter().filter_map(Value::as_str) {
                let key = json_key(name)?;
                match spec.props.iter_mut().find(|p| p.key == key) {
                    Some(p) => p.required = true,
                    None => spec.props.push(Prop { key, node: spec.additional.unwrap_or(ANY), required: true }),
                }
            }
        }
        if let Some(items) = m.get("items").filter(|i| i.is_object() || i.is_boolean()) {
            spec.items = self.node(items, depth + 1)?;
        }
        Ok(spec)
    }

    fn reference(&mut self, r: &str, depth: usize) -> Result<NodeId> {
        if let Some(&id) = self.refs.get(r) {
            return Ok(id);
        }
        let target = r
            .strip_prefix('#')
            .and_then(|pointer| self.root.pointer(pointer))
            .ok_or_else(|| crate::TritError::config(format!("unsupported or unresolvable '$ref': {r}")))?;
        // Reserve the node first, so that recursive references find it.
        let id = self.schema.push(Node::AnyOf(Vec::new()));
        self.refs.insert(r.to_string(), id);
        let body = self.node(target, depth + 1)?;
        self.schema.nodes[id] = Node::AnyOf(vec![body]);
        Ok(id)
    }
}

/// `name` as it appears between the quotes of a JSON key.
fn json_key(name: &str) -> Result<Vec<u8>> {
    let quoted = serde_json::to_vec(name)?;
    Ok(quoted[1..quoted.len() - 1].to_vec())
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

/// Progress of a `\u` escape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Esc {
    None,
    /// After a backslash.
    Backslash,
    /// Hex digits of a `\u` escape: `left` still to come, `value` so far; `low`
    /// when it must be the low half of a surrogate pair.
    Hex {
        left: u32,
        value: u32,
        low: bool,
    },
    /// After a high surrogate: `\` of the low half expected.
    PairBackslash,
    /// After a high surrogate and `\`: `u` expected.
    PairU,
}

/// Position inside a string: escapes and multi-byte UTF-8 characters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StrState {
    esc: Esc,
    /// Continuation bytes still expected, and the range of the next one.
    need: u8,
    lo: u8,
    hi: u8,
}

/// What a string byte did.
enum StrStep {
    Continue,
    Close,
    Reject,
}

impl StrState {
    const NEW: Self = Self { esc: Esc::None, need: 0, lo: 0x80, hi: 0xBF };

    fn step(&mut self, b: u8) -> StrStep {
        if self.need > 0 {
            if !(self.lo..=self.hi).contains(&b) {
                return StrStep::Reject;
            }
            self.need -= 1;
            (self.lo, self.hi) = (0x80, 0xBF);
            return StrStep::Continue;
        }
        match self.esc {
            Esc::Backslash => {
                self.esc = match b {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => Esc::None,
                    b'u' => Esc::Hex { left: 4, value: 0, low: false },
                    _ => return StrStep::Reject,
                };
                StrStep::Continue
            }
            Esc::Hex { left, value, low } => {
                let Some(d) = (b as char).to_digit(16) else { return StrStep::Reject };
                let (value, left) = ((value << 4) | d, left - 1);
                // The code units this escape can still reach.
                let (min, max) = (value << (4 * left), ((value + 1) << (4 * left)) - 1);
                let viable = if low { max >= 0xDC00 && min <= 0xDFFF } else { !(min >= 0xDC00 && max <= 0xDFFF) };
                if !viable {
                    return StrStep::Reject;
                }
                self.esc = match left {
                    0 if !low && (0xD800..=0xDBFF).contains(&value) => Esc::PairBackslash,
                    0 => Esc::None,
                    _ => Esc::Hex { left, value, low },
                };
                StrStep::Continue
            }
            Esc::PairBackslash if b == b'\\' => {
                self.esc = Esc::PairU;
                StrStep::Continue
            }
            Esc::PairU if b == b'u' => {
                self.esc = Esc::Hex { left: 4, value: 0, low: true };
                StrStep::Continue
            }
            Esc::PairBackslash | Esc::PairU => StrStep::Reject,
            Esc::None => match b {
                b'"' => StrStep::Close,
                b'\\' => {
                    self.esc = Esc::Backslash;
                    StrStep::Continue
                }
                0..=0x1F => StrStep::Reject,
                0x20..=0x7F => StrStep::Continue,
                _ => match utf8_lead(b) {
                    Some((need, lo, hi)) => {
                        (self.need, self.lo, self.hi) = (need, lo, hi);
                        StrStep::Continue
                    }
                    None => StrStep::Reject,
                },
            },
        }
    }

    /// Whether the string may be closed by the next byte.
    fn clean(&self) -> bool {
        self.need == 0 && self.esc == Esc::None
    }

    /// A byte that keeps the string valid and moves towards its end.
    fn suggest(&self) -> u8 {
        if self.need > 0 {
            return self.lo;
        }
        match self.esc {
            Esc::None => b'"',
            Esc::Backslash => b'n',
            Esc::PairBackslash => b'\\',
            Esc::PairU => b'u',
            Esc::Hex { left, low, .. } => {
                // A digit of the smallest reachable code unit: 0 (or a low surrogate).
                let target: u32 = if low { 0xDC00 } else { 0 };
                b"0123456789abcdef"[((target >> (4 * (left - 1))) & 0xF) as usize]
            }
        }
    }
}

/// Continuation bytes after a UTF-8 lead byte and the range of the first one.
fn utf8_lead(b: u8) -> Option<(u8, u8, u8)> {
    match b {
        0xC2..=0xDF => Some((1, 0x80, 0xBF)),
        0xE0 => Some((2, 0xA0, 0xBF)),
        0xE1..=0xEC | 0xEE..=0xEF => Some((2, 0x80, 0xBF)),
        0xED => Some((2, 0x80, 0x9F)),
        0xF0 => Some((3, 0x90, 0xBF)),
        0xF1..=0xF3 => Some((3, 0x80, 0xBF)),
        0xF4 => Some((3, 0x80, 0x8F)),
        _ => None,
    }
}

/// Position inside a number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumAt {
    Minus,
    Zero,
    Int,
    Dot,
    Frac,
    Exp,
    ExpSign,
    ExpDigits,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Num {
    at: NumAt,
    integer: bool,
    len: u8,
    /// Exponent digits so far.
    exp: u8,
}

enum NumStep {
    Continue,
    /// The number ended before this byte.
    End,
    Reject,
}

/// Whether a number may end at `at`.
fn endable(at: NumAt) -> bool {
    matches!(at, NumAt::Zero | NumAt::Int | NumAt::Frac | NumAt::ExpDigits)
}

impl Num {
    fn can_end(&self) -> bool {
        endable(self.at)
    }

    fn step(&mut self, b: u8, first: bool) -> NumStep {
        use NumAt::*;
        let next = match (first, self.at, b) {
            (true, _, b'-') => Some(Minus),
            (true, _, b'0') | (false, Minus, b'0') => Some(Zero),
            (true, _, b'1'..=b'9') | (false, Minus, b'1'..=b'9') => Some(Int),
            (false, Int, b'0'..=b'9') => Some(Int),
            (false, Zero | Int, b'.') if !self.integer => Some(Dot),
            (false, Dot | Frac, b'0'..=b'9') => Some(Frac),
            (false, Zero | Int | Frac, b'e' | b'E') if !self.integer => Some(Exp),
            (false, Exp, b'+' | b'-') => Some(ExpSign),
            // Two exponent digits at most, so that the value fits a float.
            (false, Exp | ExpSign | ExpDigits, b'0'..=b'9') if self.exp < MAX_EXPONENT => Some(ExpDigits),
            _ => None,
        };
        match next {
            // Within the length limit, leaving room for a digit the number still needs.
            Some(at) if self.len + 1 + !endable(at) as u8 <= MAX_NUMBER => {
                self.exp += (at == ExpDigits) as u8;
                self.at = at;
                self.len += 1;
                NumStep::Continue
            }
            _ if !first && self.can_end() => NumStep::End,
            _ => NumStep::Reject,
        }
    }

    /// A byte the number needs before it can end.
    fn need(&self) -> Option<u8> {
        (!self.can_end()).then_some(b'0')
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObjAt {
    /// After `{`: a key or `}`.
    Open,
    /// After `,`: a key.
    Key,
    /// After a key: `:`.
    Colon,
    /// After a value: `,` or `}`.
    Comma,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Obj {
    node: NodeId,
    at: ObjAt,
    /// Which properties of the spec were given.
    used: Vec<bool>,
    /// Other keys given (raw), to reject repeats.
    extra: Vec<Vec<u8>>,
    /// Schema of the value after the current key.
    value: NodeId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrAt {
    Open,
    Comma,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Frame {
    /// A value of this node is expected (after optional whitespace).
    Value(NodeId),
    Object(Obj),
    Array {
        items: NodeId,
        at: ArrAt,
    },
    /// A key of the object below: its raw bytes so far.
    Key {
        s: StrState,
        raw: Vec<u8>,
    },
    Str(StrState),
    Number(Num),
    /// `enum` / `const`: the bytes so far are `literals[pick][..pos]`.
    Literal {
        node: NodeId,
        pick: usize,
        pos: usize,
    },
    Word {
        word: &'static [u8],
        pos: usize,
    },
}

/// One way of reading the text so far: the stack of open values.
#[derive(Debug, Clone, PartialEq, Eq)]
struct State {
    stack: Vec<Frame>,
    /// Whitespace bytes in a row.
    ws: u8,
}

impl State {
    /// Count a whitespace byte; `false` beyond the limit.
    fn bump_ws(&mut self) -> bool {
        self.ws += 1;
        self.ws <= MAX_WS
    }

    /// A whole value was read (a trailing number or literal may still grow).
    fn complete(&self, schema: &Schema) -> bool {
        match self.stack.as_slice() {
            [] => true,
            [Frame::Number(n)] => n.can_end(),
            [Frame::Literal { node, pick, pos }] => schema.literal_done(*node, *pick, *pos),
            _ => false,
        }
    }
}

impl Schema {
    /// Properties of the object `o` that may be given next.
    fn allowed<'s>(&'s self, o: &'s Obj) -> impl Iterator<Item = (usize, &'s Prop)> + 's {
        let spec = self.spec(o.node);
        let from = if spec.ordered { o.used.iter().rposition(|&u| u).map_or(0, |l| l + 1) } else { 0 };
        spec.props.iter().enumerate().filter(move |(i, _)| {
            // In order, properties may be skipped only when optional.
            !o.used[*i] && (!spec.ordered || (*i >= from && !spec.props[from..*i].iter().any(|p| p.required)))
        })
    }

    fn required_done(&self, o: &Obj) -> bool {
        self.spec(o.node).props.iter().zip(&o.used).all(|(p, &u)| u || !p.required)
    }

    fn can_add_key(&self, o: &Obj) -> bool {
        self.spec(o.node).additional.is_some() || self.allowed(o).next().is_some()
    }

    /// Whether a key starting with `raw` may still be completed.
    fn key_viable(&self, o: &Obj, raw: &[u8]) -> bool {
        self.spec(o.node).additional.is_some() || self.allowed(o).any(|(_, p)| p.key.starts_with(raw))
    }

    /// Record the complete key `raw`; returns the schema of its value.
    fn key_done(&self, o: &mut Obj, raw: Vec<u8>) -> Option<NodeId> {
        let spec = self.spec(o.node);
        let found = self.allowed(o).find(|(_, p)| p.key == raw).map(|(i, p)| (i, p.node));
        if let Some((i, node)) = found {
            o.used[i] = true;
            return Some(node);
        }
        let additional = spec.additional?;
        if spec.props.iter().any(|p| p.key == raw) || o.extra.contains(&raw) {
            return None;
        }
        o.extra.push(raw);
        Some(additional)
    }

    /// Feed byte `b` to `st`, pushing every successor state onto `out`.
    fn step(&self, mut st: State, b: u8, out: &mut Vec<State>) {
        loop {
            let Some(top) = st.stack.last_mut() else { return };
            if is_ws(b) && matches!(top, Frame::Value(_) | Frame::Object(_) | Frame::Array { .. }) {
                if st.bump_ws() {
                    out.push(st);
                }
                return;
            }
            match top {
                Frame::Value(node) => {
                    let node = *node;
                    st.stack.pop();
                    return self.start_value(st, node, b, out, 0);
                }
                Frame::Number(n) => match n.step(b, false) {
                    NumStep::Continue => break,
                    // The number ended; the byte belongs to the enclosing value.
                    NumStep::End => drop(st.stack.pop()),
                    NumStep::Reject => return,
                },
                Frame::Word { word, pos } => {
                    if word[*pos] != b {
                        return;
                    }
                    *pos += 1;
                    if *pos == word.len() {
                        st.stack.pop();
                    }
                    break;
                }
                Frame::Literal { node, pick, pos } => {
                    let cands = self.literals(*node);
                    let prefix = &cands[*pick][..*pos];
                    if let Some(i) = cands.iter().position(|c| c.len() > *pos && c.starts_with(prefix) && c[*pos] == b) {
                        (*pick, *pos) = (i, *pos + 1);
                        let prefix = &cands[i][..*pos];
                        let longer = cands.iter().any(|c| c.len() > *pos && c.starts_with(prefix));
                        if cands[i].len() == *pos && !longer {
                            st.stack.pop();
                        }
                        break;
                    }
                    if !self.literal_done(*node, *pick, *pos) {
                        return;
                    }
                    // A complete literal ends before this byte.
                    st.stack.pop();
                }
                Frame::Str(s) => match s.step(b) {
                    StrStep::Continue => break,
                    StrStep::Close => {
                        st.stack.pop();
                        break;
                    }
                    StrStep::Reject => return,
                },
                Frame::Key { .. } => {
                    if self.step_key(&mut st, b) {
                        break;
                    }
                    return;
                }
                Frame::Object(o) => {
                    match (o.at, b) {
                        (ObjAt::Open | ObjAt::Key, b'"') if self.can_add_key(o) => {
                            o.at = ObjAt::Colon;
                            st.stack.push(Frame::Key { s: StrState::NEW, raw: Vec::new() });
                        }
                        (ObjAt::Open | ObjAt::Comma, b'}') if self.required_done(o) => drop(st.stack.pop()),
                        (ObjAt::Colon, b':') => {
                            o.at = ObjAt::Comma;
                            let value = o.value;
                            st.stack.push(Frame::Value(value));
                        }
                        (ObjAt::Comma, b',') if self.can_add_key(o) => o.at = ObjAt::Key,
                        _ => return,
                    }
                    break;
                }
                Frame::Array { items, at } => {
                    let items = *items;
                    match (*at, b) {
                        (_, b']') => drop(st.stack.pop()),
                        (ArrAt::Comma, b',') => st.stack.push(Frame::Value(items)),
                        (ArrAt::Open, _) => {
                            // The first item starts with this byte.
                            *at = ArrAt::Comma;
                            st.stack.push(Frame::Value(items));
                            continue;
                        }
                        _ => return,
                    }
                    break;
                }
            }
        }
        st.ws = 0;
        out.push(st);
    }

    /// Feed `b` to the key on top of `st` (above its object); `false` rejects it.
    fn step_key(&self, st: &mut State, b: u8) -> bool {
        let (key, rest) = st.stack.split_last_mut().expect("a key frame");
        let (Frame::Key { s, raw }, Some(Frame::Object(o))) = (key, rest.last_mut()) else { unreachable!("keys belong to objects") };
        match s.step(b) {
            StrStep::Reject => false,
            StrStep::Continue => {
                raw.push(b);
                self.key_viable(o, raw)
            }
            StrStep::Close => {
                let Some(value) = self.key_done(o, std::mem::take(raw)) else { return false };
                o.value = value;
                st.stack.pop();
                true
            }
        }
    }

    /// Start a value of `node` with its first byte `b`.
    fn start_value(&self, mut st: State, node: NodeId, b: u8, out: &mut Vec<State>, hops: u8) {
        match &self.nodes[node] {
            Node::AnyOf(alts) => {
                if hops < MAX_HOPS {
                    for &alt in alts {
                        self.start_value(st.clone(), alt, b, out, hops + 1);
                    }
                }
            }
            Node::Literal(cands) => {
                if let Some(pick) = cands.iter().position(|c| c.first() == Some(&b)) {
                    st.stack.push(Frame::Literal { node, pick, pos: 0 });
                    self.step(st, b, out);
                }
            }
            Node::Spec(spec) => {
                let t = spec.types;
                let frame = match b {
                    b'{' if t & types::OBJECT != 0 => {
                        Frame::Object(Obj { node, at: ObjAt::Open, used: vec![false; spec.props.len()], extra: Vec::new(), value: ANY })
                    }
                    b'[' if t & types::ARRAY != 0 => Frame::Array { items: spec.items, at: ArrAt::Open },
                    b'"' if t & types::STRING != 0 => Frame::Str(StrState::NEW),
                    b'-' | b'0'..=b'9' if t & (types::NUMBER | types::INTEGER) != 0 => {
                        let mut n = Num { at: NumAt::Minus, integer: t & types::NUMBER == 0, len: 0, exp: 0 };
                        match n.step(b, true) {
                            NumStep::Continue => Frame::Number(n),
                            _ => return,
                        }
                    }
                    b't' if t & types::BOOLEAN != 0 => Frame::Word { word: b"true", pos: 1 },
                    b'f' if t & types::BOOLEAN != 0 => Frame::Word { word: b"false", pos: 1 },
                    b'n' if t & types::NULL != 0 => Frame::Word { word: b"null", pos: 1 },
                    _ => return,
                };
                st.stack.push(frame);
                st.ws = 0;
                out.push(st);
            }
        }
    }

    /// A byte that `st` accepts and that leads towards the end of the value.
    fn suggest(&self, st: &State) -> Option<u8> {
        for (i, frame) in st.stack.iter().enumerate().rev() {
            match frame {
                Frame::Value(node) => return self.suggest_value(*node, 0),
                Frame::Number(n) => match n.need() {
                    Some(b) => return Some(b),
                    None => continue,
                },
                Frame::Word { word, pos } => return Some(word[*pos]),
                Frame::Literal { node, pick, pos } => {
                    let cands = self.literals(*node);
                    let prefix = &cands[*pick][..*pos];
                    let shortest = cands.iter().filter(|c| c.starts_with(prefix)).min_by_key(|c| c.len())?;
                    if shortest.len() == *pos {
                        continue;
                    }
                    return Some(shortest[*pos]);
                }
                Frame::Str(s) => return Some(s.suggest()),
                Frame::Key { s, raw } => {
                    if !s.clean() {
                        return Some(s.suggest());
                    }
                    let Frame::Object(o) = &st.stack[i - 1] else { unreachable!("keys belong to objects") };
                    let target =
                        self.allowed(o).map(|(_, p)| p).filter(|p| p.key.starts_with(raw)).min_by_key(|p| (!p.required, p.key.len()));
                    return Some(match target {
                        Some(p) if p.key.len() > raw.len() => p.key[raw.len()],
                        _ => b'"',
                    });
                }
                Frame::Object(o) => {
                    let missing = !self.required_done(o);
                    return Some(match o.at {
                        ObjAt::Open if missing => b'"',
                        ObjAt::Comma if missing => b',',
                        ObjAt::Open | ObjAt::Comma => b'}',
                        ObjAt::Key => b'"',
                        ObjAt::Colon => b':',
                    });
                }
                Frame::Array { .. } => return Some(b']'),
            }
        }
        None
    }

    /// The first byte of a short value of `node`.
    fn suggest_value(&self, node: NodeId, hops: u8) -> Option<u8> {
        match &self.nodes[node] {
            Node::AnyOf(alts) => alts.iter().filter(|_| hops < MAX_HOPS).find_map(|&a| self.suggest_value(a, hops + 1)),
            Node::Literal(c) => c.iter().min_by_key(|c| c.len()).and_then(|c| c.first().copied()),
            Node::Spec(s) => {
                use types::*;
                let order = [(NULL, b'n'), (INTEGER | NUMBER, b'0'), (BOOLEAN, b'f'), (STRING, b'"'), (ARRAY, b'['), (OBJECT, b'{')];
                order.iter().find(|(mask, _)| s.types & mask != 0).map(|(_, b)| *b)
            }
        }
    }
}

/// Longest completion [`JsonMachine::completion`] looks for.
const MAX_COMPLETION: usize = 4096;

/// Incremental validator of one JSON value against a [`Schema`]: the set
/// of parse states consistent with the bytes read so far.
#[derive(Debug, Clone)]
pub struct JsonMachine {
    schema: Arc<Schema>,
    states: Vec<State>,
}

impl JsonMachine {
    /// Expect one value of `schema` (leading whitespace allowed).
    pub fn new(schema: Arc<Schema>) -> Self {
        let root = schema.root;
        Self { schema, states: vec![State { stack: vec![Frame::Value(root)], ws: 0 }] }
    }

    fn successors(&self, bytes: &[u8]) -> Vec<State> {
        let mut states = self.states.clone();
        for &b in bytes {
            let mut next = Vec::with_capacity(states.len());
            for st in states {
                self.schema.step(st, b, &mut next);
            }
            dedup(&mut next);
            next.truncate(MAX_STATES);
            if next.is_empty() {
                return next;
            }
            states = next;
        }
        states
    }

    /// Whether `bytes` may come next.
    pub fn accepts(&self, bytes: &[u8]) -> bool {
        !self.successors(bytes).is_empty()
    }

    /// Read `bytes` if they may come next (else nothing changes).
    pub fn feed(&mut self, bytes: &[u8]) -> bool {
        let next = self.successors(bytes);
        let ok = !next.is_empty();
        if ok {
            self.states = next;
        }
        ok
    }

    /// Whether a whole value was read. A number or literal at the end may
    /// still grow; any other byte then belongs to the text after the value.
    pub fn is_complete(&self) -> bool {
        self.states.iter().any(|s| s.complete(&self.schema))
    }

    /// A byte that may come next and leads towards the end of the value.
    pub fn suggest(&self) -> Option<u8> {
        self.schema.suggest(self.states.first()?)
    }

    /// Bytes that complete the value from here (empty if complete).
    pub fn completion(&self) -> Option<Vec<u8>> {
        let mut m = self.clone();
        let mut out = Vec::new();
        while !m.is_complete() {
            let b = m.suggest().filter(|_| out.len() < MAX_COMPLETION)?;
            if !m.feed(&[b]) {
                return None;
            }
            out.push(b);
        }
        Some(out)
    }
}

/// Drop repeated states (alternatives that read the text the same way).
fn dedup(states: &mut Vec<State>) {
    let mut i = 1;
    while i < states.len() {
        if states[..i].contains(&states[i]) {
            states.remove(i);
        } else {
            i += 1;
        }
    }
}

impl Constraint for JsonMachine {
    fn allows(&self, bytes: &[u8]) -> bool {
        self.accepts(bytes)
    }

    fn advance(&mut self, bytes: &[u8]) {
        self.feed(bytes);
    }

    fn can_end(&self) -> bool {
        self.is_complete()
    }

    fn completion(&self) -> Option<Vec<u8>> {
        JsonMachine::completion(self)
    }

    fn completion_after(&self, bytes: &[u8]) -> Option<Vec<u8>> {
        let mut m = self.clone();
        m.feed(bytes).then(|| JsonMachine::completion(&m)).flatten()
    }

    fn fork(&self) -> Option<Box<dyn Constraint>> {
        Some(Box::new(self.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use serde_json::json;

    fn machine(schema: &Value) -> JsonMachine {
        JsonMachine::new(Arc::new(Schema::compile(schema).unwrap()))
    }

    /// Whether `text` is accepted as a complete value.
    fn complete(m: &JsonMachine, text: &str) -> bool {
        let mut m = m.clone();
        m.feed(text.as_bytes()) && m.is_complete()
    }

    fn random_value(rng: &mut StdRng, depth: u32) -> Value {
        let pick = rng.gen_range(0..if depth > 3 { 5 } else { 7 });
        let chars = ["a", "é", "\"", "\\", "\n", "😀", "\u{1}", "/", " ", "z", "\u{7f}", "中"];
        match pick {
            0 => Value::Null,
            1 => Value::Bool(rng.gen()),
            2 => json!(rng.gen_range(-1000i64..1000)),
            3 => json!(rng.gen_range(-1e6f64..1e6) * 10f64.powi(rng.gen_range(-20..20))),
            4 => Value::String((0..rng.gen_range(0..6)).map(|_| chars[rng.gen_range(0..chars.len())]).collect()),
            5 => Value::Array((0..rng.gen_range(0..4)).map(|_| random_value(rng, depth + 1)).collect()),
            _ => Value::Object((0..rng.gen_range(0..4)).map(|i| (format!("k{i}{}", chars[i % 3]), random_value(rng, depth + 1))).collect()),
        }
    }

    /// Feed `text` in random pieces (which may split UTF-8 characters).
    fn feed_in_pieces(m: &mut JsonMachine, text: &[u8], rng: &mut StdRng) -> bool {
        let mut i = 0;
        while i < text.len() {
            let n = rng.gen_range(1..=5).min(text.len() - i);
            if !m.accepts(&text[i..i + n]) || !m.feed(&text[i..i + n]) {
                return false;
            }
            i += n;
        }
        true
    }

    #[test]
    fn accepts_random_valid_json_in_random_pieces() {
        let mut rng = StdRng::seed_from_u64(1);
        let any = machine(&json!(true));
        for _ in 0..500 {
            let v = random_value(&mut rng, 0);
            for text in [serde_json::to_string(&v).unwrap(), serde_json::to_string_pretty(&v).unwrap()] {
                let mut m = any.clone();
                assert!(feed_in_pieces(&mut m, text.as_bytes(), &mut rng), "{text}");
                assert!(m.is_complete(), "{text}");
                // Python-style escapes are valid too.
                let escaped = text.replace('😀', "\\ud83d\\ude00").replace('é', "\\u00e9");
                assert!(complete(&any, &escaped), "{escaped}");
            }
        }
    }

    /// Random walks over accepted bytes: every complete text and every
    /// completion must parse (and pass `check`).
    fn walk(m0: &JsonMachine, seed: u64, check: impl Fn(&Value)) {
        let mut rng = StdRng::seed_from_u64(seed);
        let alphabet: Vec<u8> =
            b"{}[]\",: \n0123456789.eE+-tfnrulasx\\/bu".iter().copied().chain([0xC3, 0xA9, 0xE4, 0xB8, 0xAD, 0xF0, 0x9F]).collect();
        let parse =
            |text: &[u8]| -> Value { serde_json::from_slice(text).unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(text))) };
        for _ in 0..300 {
            let mut m = m0.clone();
            let mut text = Vec::new();
            for _ in 0..rng.gen_range(0..60) {
                let options: Vec<u8> = alphabet.iter().copied().filter(|&b| m.accepts(&[b])).collect();
                if options.is_empty() {
                    break;
                }
                let b = options[rng.gen_range(0..options.len())];
                assert!(m.feed(&[b]));
                text.push(b);
                if m.is_complete() {
                    check(&parse(&text));
                }
            }
            let tail = m.completion().unwrap_or_else(|| panic!("no completion after {:?}", String::from_utf8_lossy(&text)));
            text.extend(&tail);
            check(&parse(&text));
        }
    }

    #[test]
    fn everything_accepted_completes_to_valid_json() {
        walk(&machine(&json!({})), 2, |_| {});
        walk(&JsonMachine::new(Arc::new(Schema::any_object())), 3, |v| assert!(v.is_object()));
    }

    fn weather() -> Value {
        json!({
            "type": "object",
            "properties": {
                "city": { "type": "string" },
                "unit": { "enum": ["celsius", "fahrenheit"] },
                "days": { "type": "integer" },
                "tags": { "type": "array", "items": { "type": ["string", "null"] } },
                "geo": { "anyOf": [
                    { "type": "null" },
                    { "type": "object", "properties": { "lat": { "type": "number" } }, "required": ["lat"], "additionalProperties": false },
                ] },
            },
            "required": ["city", "unit"],
            "additionalProperties": false,
        })
    }

    /// The JSON Schema validation that `weather()` needs.
    fn valid_weather(v: &Value) {
        let o = v.as_object().expect("object");
        assert!(o["city"].is_string() && ["celsius", "fahrenheit"].contains(&o["unit"].as_str().unwrap()), "{v}");
        assert!(o.keys().all(|k| ["city", "unit", "days", "tags", "geo"].contains(&k.as_str())), "{v}");
        assert!(o.get("days").is_none_or(|d| d.is_i64() || d.is_u64()), "{v}");
        assert!(o.get("tags").is_none_or(|t| t.as_array().unwrap().iter().all(|x| x.is_string() || x.is_null())), "{v}");
        assert!(o.get("geo").is_none_or(|g| g.is_null() || (g["lat"].is_number() && g.as_object().unwrap().len() == 1)), "{v}");
    }

    #[test]
    fn schema_walks_stay_valid() {
        walk(&machine(&weather()), 4, valid_weather);
    }

    #[test]
    fn schema_keywords() {
        let m = machine(&weather());
        assert!(complete(&m, r#"{"city": "Paris", "unit": "celsius"}"#));
        assert!(complete(&m, r#"{ "unit":"fahrenheit" , "city":"", "days": -3, "tags": ["a", null], "geo": {"lat": 1.5e3} }"#));
        for bad in [
            r#"{"city": "Paris"}"#,
            r#"{"city": "Paris", "unit": "kelvin"}"#,
            r#"{"city": "Paris", "unit": "celsius", "x": 1}"#,
            r#"{"city": "Paris", "unit": "celsius", "days": 1.5}"#,
            r#"{"city": "Paris", "city": "Rome", "unit": "celsius"}"#,
            r#"{"city": 3, "unit": "celsius"}"#,
            r#"{"city": "a", "unit": "celsius", "geo": {}}"#,
            r#"[]"#,
        ] {
            assert!(!complete(&m, bad), "{bad}");
        }
        // Rejection happens at the first impossible byte.
        assert!(!m.accepts(br#"{"cix"#));
        assert!(m.accepts(br#"{"city": "Paris", "unit": "cel"#));
        assert!(!m.accepts(br#"{"city": "Paris", "unit": "celx"#));
        assert!(!m.accepts(br#"{"city": "Paris"}"#));

        let nullable = machine(&json!({ "type": "string", "nullable": true }));
        assert!(complete(&nullable, "null") && complete(&nullable, "\"x\"") && !complete(&nullable, "1"));
        let numbers = machine(&json!({ "enum": [10, 1, "a"] }));
        assert!(complete(&numbers, "1") && complete(&numbers, "10") && complete(&numbers, "\"a\"") && !complete(&numbers, "100"));
        let in_array = machine(&json!({ "type": "array", "items": { "enum": [10, 1] } }));
        assert!(complete(&in_array, "[1, 10, 1]"));
        let constant = machine(&json!({ "const": { "a": [1] } }));
        assert!(complete(&constant, r#"{"a":[1]}"#) && !complete(&constant, r#"{"a":[2]}"#));
        let free = machine(&json!({ "type": "object", "additionalProperties": { "type": "integer" } }));
        assert!(complete(&free, r#"{"x": 1, "y": 2}"#) && !complete(&free, r#"{"x": "1"}"#) && !complete(&free, r#"{"x": 1, "x": 2}"#));
        let integer = machine(&json!({ "type": "integer" }));
        assert!(complete(&integer, "-0") && !integer.accepts(b"01") && !integer.accepts(b"1."));
        assert!(Schema::compile(&json!({ "$ref": "#/$defs/missing" })).is_err());
        assert!(Schema::compile(&json!(3)).is_err());
        assert!(complete(&machine(&json!({ "type": "custom" })), "[1]"), "unknown types accept anything");
        assert!(!machine(&json!(false)).accepts(b"1"));
    }

    #[test]
    fn recursive_refs() {
        let tree = json!({
            "$defs": { "node": {
                "type": "object",
                "properties": { "v": { "type": "integer" }, "kids": { "type": "array", "items": { "$ref": "#/$defs/node" } } },
                "required": ["v"],
                "additionalProperties": false,
            } },
            "allOf": [{ "$ref": "#/$defs/node" }],
        });
        let m = machine(&tree);
        assert!(complete(&m, r#"{"v": 1, "kids": [{"v": 2, "kids": []}, {"v": 3}]}"#));
        assert!(!complete(&m, r#"{"v": 1, "kids": [{"kids": []}]}"#));
        let mut deep = m.clone();
        assert!(deep.feed(br#"{"v": 1, "kids": [{"v": 2, "kids": [{"#));
        assert_eq!(String::from_utf8(deep.completion().unwrap()).unwrap(), r#""v":0}]}]}"#);
    }

    #[test]
    fn tool_call_objects() {
        let weather = weather();
        let empty = json!({ "type": "object", "properties": {} });
        let m = JsonMachine::new(Arc::new(Schema::tool_calls([("get_weather", &weather), ("now", &empty)]).unwrap()));
        assert!(complete(&m, r#"{"name": "now", "arguments": {}}"#));
        assert!(complete(&m, "\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\", \"unit\": \"celsius\"}}"));
        assert!(!complete(&m, r#"{"name": "get_weather", "arguments": {}}"#));
        assert!(!m.accepts(br#"{"arguments""#), "the name comes first");
        assert!(!m.accepts(br#"{"name": "other"#));
        let mut started = m.clone();
        assert!(started.feed(br#"{"name": "get_"#));
        assert_eq!(String::from_utf8(started.completion().unwrap()).unwrap(), r#"weather","arguments":{"city":"","unit":"celsius"}}"#);
        assert_eq!(
            String::from_utf8(m.completion().unwrap()).unwrap(),
            r#"{"name":"get_weather","arguments":{"city":"","unit":"celsius"}}"#
        );
    }

    #[test]
    fn whitespace_numbers_and_strings_are_checked() {
        let m = machine(&json!({}));
        assert!(m.accepts(" ".repeat(MAX_WS as usize).as_bytes()));
        assert!(!m.accepts(" ".repeat(MAX_WS as usize + 1).as_bytes()));
        assert!(!m.accepts("1".repeat(MAX_NUMBER as usize + 1).as_bytes()));
        // A complete number may still grow or end.
        let mut n = m.clone();
        assert!(n.feed(b"12") && n.is_complete() && n.accepts(b"3") && !n.accepts(b" "));
        assert!(!m.accepts(b"\"\\ud800\"") && m.accepts(b"\"\\ud800\\udc00\"") && !m.accepts(b"\"\\udc"));
        assert!(!m.accepts(b"\"\xC3\x28") && !m.accepts(b"\"\xED\xA0") && !m.accepts(b"\"\x01"));
    }
}
