//! Parse states of the JSON validator and the byte-level transitions
//! between them, driven by a compiled [`Schema`].

use super::lexer::{is_ws, Num, NumAt, NumStep, StrState, StrStep};
use super::schema::{types, Node, Prop, Schema};
use super::{NodeId, ANY, MAX_HOPS, MAX_WS};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ObjAt {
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
pub(super) struct Obj {
    pub(super) node: NodeId,
    pub(super) at: ObjAt,
    /// Which properties of the spec were given.
    pub(super) used: Vec<bool>,
    /// Other keys given (raw), to reject repeats.
    pub(super) extra: Vec<Vec<u8>>,
    /// Schema of the value after the current key.
    pub(super) value: NodeId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ArrAt {
    Open,
    Comma,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Frame {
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
pub(super) struct State {
    pub(super) stack: Vec<Frame>,
    /// Whitespace bytes in a row.
    pub(super) ws: u8,
}

impl State {
    /// Count a whitespace byte; `false` beyond the limit.
    fn bump_ws(&mut self) -> bool {
        self.ws += 1;
        self.ws <= MAX_WS
    }

    /// A whole value was read (a trailing number or literal may still grow).
    pub(super) fn complete(&self, schema: &Schema) -> bool {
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
        if !self.free_key(o, &raw) {
            return None;
        }
        o.extra.push(raw);
        Some(additional)
    }

    /// Whether `raw` names no property of `o` and no other key given before.
    fn free_key(&self, o: &Obj, raw: &[u8]) -> bool {
        !self.spec(o.node).props.iter().any(|p| p.key == raw) && !o.extra.iter().any(|k| k == raw)
    }

    /// Feed byte `b` to `st`, pushing every successor state onto `out`.
    pub(super) fn step(&self, mut st: State, b: u8, out: &mut Vec<State>) {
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
    pub(super) fn suggest(&self, st: &State) -> Option<u8> {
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
                    let Frame::Object(o) = &st.stack[i - 1] else { unreachable!("keys belong to objects") };
                    return Some(self.suggest_key(o, s, raw));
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

    /// The next byte of the key `raw` (read as `s`) of the object `o`: the
    /// next byte of the shortest property it may still name (required ones
    /// first), else of a new free key (`additionalProperties`).
    fn suggest_key(&self, o: &Obj, s: &StrState, raw: &[u8]) -> u8 {
        let target = self.allowed(o).map(|(_, p)| p).filter(|p| p.key.starts_with(raw)).min_by_key(|p| (!p.required, p.key.len()));
        match target {
            // The property's spelling, even inside a multi-byte character or an escape.
            Some(p) if p.key.len() > raw.len() => p.key[raw.len()],
            Some(_) => b'"',
            None if !s.clean() => s.suggest(),
            None if self.free_key(o, raw) => b'"',
            // A free key may not repeat a key given before: make it longer.
            None => b'_',
        }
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
