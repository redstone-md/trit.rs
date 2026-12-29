//! Parse states of the JSON validator and the byte-level transitions
//! between them, driven by a compiled [`Schema`].

use std::collections::{BinaryHeap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use super::closing::ENDLESS;
use super::lexer::{is_ws, Num, NumStep, StrState, StrStep, Text};
use super::limits::Span;
use super::schema::{types, Node, Prop, Schema, Spec};
use super::{NodeId, ANY, MAX_STATES, MAX_WS};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct Obj {
    pub(super) node: NodeId,
    pub(super) at: ObjAt,
    /// Which properties of the spec were given.
    pub(super) used: Vec<bool>,
    /// Other keys given (raw), to reject repeats.
    pub(super) extra: Vec<Vec<u8>>,
    /// Bytes of the required properties not given yet, each with its
    /// shortest value and a comma.
    pub(super) owed: usize,
    /// Schema of the value after the current key.
    pub(super) value: NodeId,
}

impl Obj {
    /// An object of `spec` (the node `node`) without members yet.
    fn new(node: NodeId, spec: &Spec) -> Self {
        Self { node, at: ObjAt::Open, used: vec![false; spec.props.len()], extra: Vec::new(), owed: spec.owed, value: ANY }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum ArrAt {
    Open,
    Comma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Arr {
    pub(super) items: NodeId,
    pub(super) at: ArrAt,
    /// Items started, and how many there may be.
    pub(super) given: usize,
    pub(super) allowed: Span<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum Frame {
    /// A value of this node is expected (after optional whitespace).
    Value(NodeId),
    Object(Obj),
    Array(Arr),
    /// A key of the object below: its raw bytes so far.
    Key {
        s: StrState,
        raw: Vec<u8>,
    },
    Str(Text),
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

/// The frames around another one, innermost first. States share them: a byte
/// can lead to thousands of states, each as deep as the text is nested.
type Stack = Option<Arc<Open>>;

/// A frame with another one on top of it.
#[derive(Debug)]
pub(super) struct Open {
    pub(super) frame: Frame,
    pub(super) below: Stack,
    /// Bytes of the shortest ending of this frame and those below.
    size: usize,
    /// Hash of them.
    print: u64,
}

impl Drop for Open {
    /// Without recursion: values nest as deep as the text is long.
    fn drop(&mut self) {
        let mut next = self.below.take();
        while let Some(mut open) = next.and_then(Arc::into_inner) {
            next = open.below.take();
        }
    }
}

pub(super) fn size_of(stack: &Stack) -> usize {
    stack.as_ref().map_or(0, |open| open.size)
}

fn print_of(frame: &Frame, below: &Stack, ws: u8) -> u64 {
    let mut hasher = DefaultHasher::new();
    (frame, below.as_ref().map(|open| open.print), ws).hash(&mut hasher);
    hasher.finish()
}

/// One way of reading the text so far: the stack of open values.
#[derive(Debug, Clone)]
pub(super) struct State {
    /// The innermost frame, `None` after the whole value.
    pub(super) top: Option<Frame>,
    pub(super) below: Stack,
    /// Whitespace bytes in a row.
    ws: u8,
    /// Bytes of the shortest ending (set by [`Successors::push`]).
    pub(super) size: usize,
}

impl State {
    /// Before a value of `node`.
    pub(super) fn expecting(schema: &Schema, node: NodeId) -> Self {
        Self { top: Some(Frame::Value(node)), below: None, ws: 0, size: schema.costs[node] }
    }

    /// After the whole value.
    pub(super) fn finished() -> Self {
        Self { top: None, below: None, ws: 0, size: 0 }
    }

    /// Count a whitespace byte; `false` beyond the limit.
    fn bump_ws(&mut self) -> bool {
        self.ws += 1;
        self.ws <= MAX_WS
    }

    /// Put `frame` on top.
    fn push(&mut self, schema: &Schema, frame: Frame) {
        if let Some(top) = self.top.replace(frame) {
            let below = self.below.take();
            let size = schema.frame_size(&top).saturating_add(size_of(&below));
            let print = print_of(&top, &below, 0);
            self.below = Some(Arc::new(Open { frame: top, below, size, print }));
        }
    }

    /// Take the top frame off.
    fn pop(&mut self) {
        let below = self.below.take();
        self.top = below.as_ref().map(|open| open.frame.clone());
        self.below = below.and_then(|open| open.below.clone());
    }

    /// The frames, innermost first.
    pub(super) fn frames(&self) -> impl Iterator<Item = &Frame> {
        let below = std::iter::successors(self.below.as_deref(), |open| open.below.as_deref());
        self.top.iter().chain(below.map(|open| &open.frame))
    }

    /// A whole value was read (a trailing number or literal may still grow).
    pub(super) fn complete(&self, schema: &Schema) -> bool {
        match (&self.top, &self.below) {
            (None, _) => true,
            (Some(Frame::Number(n)), None) => n.can_end(),
            (Some(Frame::Literal { node, pick, pos }), None) => schema.literal_done(*node, *pick, *pos),
            _ => false,
        }
    }
}

impl Schema {
    /// Properties of the object `o` that may be given next (never those without a value).
    pub(super) fn allowed<'s>(&'s self, o: &'s Obj) -> impl Iterator<Item = (usize, &'s Prop)> + 's {
        let spec = self.spec(o.node);
        // In order, properties may be skipped only when optional.
        let from = if spec.ordered { o.used.iter().rposition(|&u| u).map_or(0, |last| last + 1) } else { 0 };
        let due = spec.props[from..].iter().position(|p| spec.ordered && p.required);
        let to = due.map_or(spec.props.len(), |n| from + n + 1);
        let props = spec.props[from..to].iter().enumerate().map(move |(n, p)| (from + n, p));
        props.filter(|(i, p)| !o.used[*i] && self.costs[p.node] != ENDLESS)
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
        let found = self.allowed(o).find(|(_, p)| p.key == raw).map(|(i, _)| i);
        if let Some(i) = found {
            let p = &spec.props[i];
            o.used[i] = true;
            o.owed -= if p.required { self.member_cost(p) } else { 0 };
            return Some(p.node);
        }
        let additional = spec.additional?;
        // It must name no property and no other key given before.
        if spec.props.iter().any(|p| p.key == raw) || o.extra.contains(&raw) {
            return None;
        }
        o.extra.push(raw);
        Some(additional)
    }

    /// Feed byte `b` to `st`, pushing every successor state onto `out`.
    pub(super) fn step(&self, mut st: State, b: u8, out: &mut Successors<'_>) {
        loop {
            let Some(top) = &mut st.top else { return };
            if is_ws(b) && matches!(top, Frame::Value(_) | Frame::Object(_) | Frame::Array(_)) {
                if st.bump_ws() {
                    out.push(st);
                }
                return;
            }
            match top {
                Frame::Value(node) => {
                    let node = *node;
                    return self.start_value(&st, node, b, out);
                }
                Frame::Number(n) => match n.step(b, false) {
                    NumStep::Continue => break,
                    // The number ended; the byte belongs to the enclosing value.
                    NumStep::End => st.pop(),
                    NumStep::Reject => return,
                },
                Frame::Word { word, pos } => {
                    if word[*pos] != b {
                        return;
                    }
                    *pos += 1;
                    if *pos == word.len() {
                        st.pop();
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
                            let node = *node;
                            st.pop();
                            if let (Node::Names { calls, .. }, Some(Frame::Object(o))) = (&self.nodes[node], &mut st.top) {
                                // What follows is up to the tool named.
                                *o = Obj { at: ObjAt::Comma, ..Obj::new(calls[i], self.spec(calls[i])) };
                            }
                        }
                        break;
                    }
                    if !self.literal_done(*node, *pick, *pos) {
                        return;
                    }
                    // A complete literal ends before this byte.
                    st.pop();
                }
                Frame::Str(s) => match s.step(b) {
                    StrStep::Continue => break,
                    StrStep::Close => {
                        st.pop();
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
                            st.push(self, Frame::Key { s: StrState::NEW, raw: Vec::new() });
                        }
                        (ObjAt::Open | ObjAt::Comma, b'}') if self.required_done(o) => st.pop(),
                        (ObjAt::Colon, b':') => {
                            o.at = ObjAt::Comma;
                            let value = o.value;
                            st.push(self, Frame::Value(value));
                        }
                        (ObjAt::Comma, b',') if self.can_add_key(o) => o.at = ObjAt::Key,
                        _ => return,
                    }
                    break;
                }
                Frame::Array(a) => {
                    let more = a.given < a.allowed.max;
                    match (a.at, b) {
                        (_, b']') if a.given >= a.allowed.min => st.pop(),
                        (ArrAt::Comma, b',') if more => {
                            a.given += 1;
                            let items = a.items;
                            st.push(self, Frame::Value(items));
                        }
                        (ArrAt::Open, _) if more => {
                            // The first item starts with this byte.
                            (a.at, a.given) = (ArrAt::Comma, 1);
                            let items = a.items;
                            st.push(self, Frame::Value(items));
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
        let (Some(Frame::Key { s, raw }), Some(object)) = (&mut st.top, &st.below) else { unreachable!("keys are in objects") };
        let Frame::Object(o) = &object.frame else { unreachable!("keys belong to objects") };
        match s.step(b) {
            StrStep::Reject => false,
            StrStep::Continue => {
                raw.push(b);
                self.key_viable(o, raw)
            }
            StrStep::Close => {
                let raw = std::mem::take(raw);
                st.pop();
                let Some(Frame::Object(o)) = &mut st.top else { unreachable!("keys belong to objects") };
                let value = self.key_done(o, raw);
                o.value = value.unwrap_or(o.value);
                value.is_some()
            }
        }
    }

    /// Start the value of `node` that `st` expects with its first byte `b`,
    /// in every way its alternatives allow.
    fn start_value(&self, st: &State, node: NodeId, b: u8, out: &mut Successors<'_>) {
        let with = |frame: Frame| State { top: Some(frame), below: st.below.clone(), ws: 0, size: 0 };
        for &leaf in self.leaves(&node) {
            // (The other alternatives have longer values yet.)
            if !out.takes(size_of(&st.below).saturating_add(self.costs[leaf]).saturating_sub(1)) {
                break;
            }
            match &self.nodes[leaf] {
                Node::Literal(values) | Node::Names { names: values, .. } => {
                    if let Some(pick) = values.iter().position(|v| v.first() == Some(&b)) {
                        self.step(with(Frame::Literal { node: leaf, pick, pos: 0 }), b, out);
                    }
                }
                Node::Spec(spec) => {
                    if let Some(frame) = start_typed(leaf, spec, b) {
                        out.push(with(frame));
                    }
                }
                Node::AnyOf(_) => {}
            }
        }
    }
}

/// The frame of a value of `spec` (the node `node`) starting with `b`, if one may.
fn start_typed(node: NodeId, spec: &Spec, b: u8) -> Option<Frame> {
    let is = |mask: u8| spec.types & mask != 0;
    Some(match b {
        b'{' if is(types::OBJECT) => Frame::Object(Obj::new(node, spec)),
        b'[' if is(types::ARRAY) => Frame::Array(Arr { items: spec.items, at: ArrAt::Open, given: 0, allowed: spec.limits.items }),
        b'"' if is(types::STRING) => Frame::Str(Text::new(spec.limits.chars)),
        b'-' | b'0'..=b'9' if is(types::NUMBER | types::INTEGER) => {
            let mut n = Num::new(!is(types::NUMBER), spec.limits.value);
            match n.step(b, true) {
                NumStep::Continue => Frame::Number(n),
                _ => return None,
            }
        }
        b't' if is(types::BOOLEAN) => Frame::Word { word: b"true", pos: 1 },
        b'f' if is(types::BOOLEAN) => Frame::Word { word: b"false", pos: 1 },
        b'n' if is(types::NULL) => Frame::Word { word: b"null", pos: 1 },
        _ => return None,
    })
}

/// The distinct states a byte leads to, at most [`MAX_STATES`] of them:
/// among more, those that are shortest to complete.
pub(super) struct Successors<'s> {
    schema: &'s Schema,
    pub(super) states: Vec<State>,
    /// Hashes of the states taken.
    seen: HashSet<u64>,
    /// Size of the ending and index of every state, the longest on top.
    sizes: BinaryHeap<(usize, usize)>,
    /// States looked at.
    #[cfg(test)]
    pub(super) looks: usize,
}

impl<'s> Successors<'s> {
    pub(super) fn new(schema: &'s Schema) -> Self {
        Self {
            schema,
            states: Vec::new(),
            seen: HashSet::new(),
            sizes: BinaryHeap::new(),
            #[cfg(test)]
            looks: 0,
        }
    }

    /// Whether there is room for a state whose ending has `size` bytes.
    fn takes(&self, size: usize) -> bool {
        self.states.len() < MAX_STATES || self.sizes.peek().is_some_and(|(most, _)| size < *most)
    }

    fn push(&mut self, mut st: State) {
        #[cfg(test)]
        {
            self.looks += 1;
        }
        st.size = self.schema.ending_size(&st);
        if !self.takes(st.size) {
            return;
        }
        let print = st.top.as_ref().map_or(0, |top| print_of(top, &st.below, st.ws));
        if !self.seen.insert(print) {
            return;
        }
        if self.states.len() < MAX_STATES {
            self.sizes.push((st.size, self.states.len()));
            self.states.push(st);
        } else if let Some(mut longest) = self.sizes.peek_mut() {
            longest.0 = st.size;
            self.states[longest.1] = st;
        }
    }
}
