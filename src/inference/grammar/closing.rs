//! The shortest way to end a value: the size of the shortest value of every
//! node, and the bytes that complete a parse state.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};

use super::lexer::{StrState, Text};
use super::schema::{types, Node, Prop, Schema, Spec};
use super::state::{size_of, Frame, Obj, ObjAt, State};
use super::{NodeId, MAX_COMPLETION, NEVER};

/// Size of the shortest value of a node that has none (of at most [`MAX_COMPLETION`] bytes).
pub(super) const ENDLESS: usize = usize::MAX;

/// Text to write, first part last.
enum Piece<'s> {
    Bytes(&'s [u8]),
    Value(NodeId),
    /// What was written from `from` on, `times` more, each after a comma.
    Again {
        from: usize,
        times: usize,
    },
}

/// How a node uses another one.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Use {
    Alternative,
    /// As a required member.
    Member,
    Items,
}

/// How a key is completed, and the object it is in.
struct KeyEnd<'s> {
    /// What the key lacks before its closing quote.
    rest: Cow<'s, [u8]>,
    /// The value to give it.
    value: NodeId,
    /// The property it names.
    given: Option<usize>,
    /// Bytes of all this and of the rest of the object.
    size: usize,
}

impl Schema {
    /// Compute the shortest values of the nodes from `from` on (which only
    /// refer to each other and to nodes before them), and drop what has
    /// none: a choice that cannot be completed must not be started
    /// (properties keep their names, see [`Schema::allowed`]).
    pub(super) fn settle(&mut self, from: NodeId) {
        self.costs.resize(self.nodes.len(), ENDLESS);
        // No value is shorter than one within it: taking the shortest left
        // each time, the first size found for a node is its smallest, and
        // every use of a node is looked at once.
        let mut uses: Vec<Vec<(NodeId, Use)>> = vec![Vec::new(); self.nodes.len() - from];
        let mut lacking = vec![0usize; uses.len()];
        let mut found = BinaryHeap::new();
        for id in from..self.nodes.len() {
            let mut needs = |on: NodeId, how: Use| {
                if on >= from {
                    uses[on - from].push((id, how));
                    lacking[id - from] += usize::from(how == Use::Member);
                }
            };
            match &self.nodes[id] {
                // (Calls were settled before their names.)
                Node::Literal(_) | Node::Names { .. } => {}
                Node::AnyOf(alternatives) => alternatives.iter().for_each(|&a| needs(a, Use::Alternative)),
                Node::Spec(spec) => {
                    spec.props.iter().filter(|p| p.required).for_each(|p| needs(p.node, Use::Member));
                    needs(spec.items, Use::Items);
                }
            }
            found.push(Reverse((self.shortest(id), id)));
        }
        while let Some(Reverse((cost, id))) = found.pop() {
            if cost > MAX_COMPLETION {
                break;
            }
            if self.costs[id] != ENDLESS {
                continue;
            }
            self.costs[id] = cost;
            for (user, how) in std::mem::take(&mut uses[id - from]) {
                let cost = match how {
                    Use::Alternative => cost,
                    Use::Items => self.shortest(user),
                    Use::Member => {
                        lacking[user - from] -= 1;
                        if lacking[user - from] > 0 {
                            continue;
                        }
                        self.shortest(user)
                    }
                };
                found.push(Reverse((cost, user)));
            }
        }
        for id in from..self.nodes.len() {
            let mut node = std::mem::replace(&mut self.nodes[id], Node::AnyOf(Vec::new()));
            let finite = |n: NodeId| self.costs[n] != ENDLESS;
            match &mut node {
                Node::Literal(_) | Node::Names { .. } => {}
                Node::AnyOf(alternatives) => {
                    alternatives.retain(|&a| finite(a));
                    // (See `Schema::start_value`.)
                    alternatives.sort_by_key(|&a| self.costs[a]);
                }
                Node::Spec(spec) => {
                    for (kind, cost) in self.type_costs(spec) {
                        if cost > MAX_COMPLETION {
                            spec.types &= !kind;
                        }
                    }
                    spec.additional = spec.additional.filter(|&a| finite(a));
                    if !finite(spec.items) {
                        spec.items = NEVER;
                    }
                    spec.owed = self.owed(spec);
                }
            }
            self.nodes[id] = node;
        }
    }

    /// Bytes of the shortest value of node `id`, by the costs known so far.
    fn shortest(&self, id: NodeId) -> usize {
        match &self.nodes[id] {
            Node::Literal(values) => values.iter().map(Vec::len).min().unwrap_or(ENDLESS),
            Node::Names { names, calls } => {
                names.iter().zip(calls).map(|(name, &call)| name.len() + self.spec(call).owed).min().unwrap_or(ENDLESS)
            }
            Node::AnyOf(alternatives) => alternatives.iter().map(|&a| self.costs[a]).min().unwrap_or(ENDLESS),
            Node::Spec(spec) => self.shortest_type(spec).1,
        }
    }

    /// Bytes of the member `p` of an object with its shortest value, and a comma.
    pub(super) fn member_cost(&self, p: &Prop) -> usize {
        self.costs[p.node].saturating_add(p.key.len() + 4)
    }

    /// Bytes of the required members of `spec`, each with a comma.
    fn owed(&self, spec: &Spec) -> usize {
        spec.props.iter().filter(|p| p.required).fold(0, |sum, p| sum.saturating_add(self.member_cost(p)))
    }

    /// Bytes of the shortest value of every type (of those `spec` allows).
    fn type_costs(&self, spec: &Spec) -> [(u8, usize); 6] {
        let items = spec.limits.items.min;
        let values = if items == 0 { 0 } else { self.costs[spec.items].saturating_mul(items) };
        [
            (types::NULL, 4),
            (types::INTEGER | types::NUMBER, shortest_integer(spec).len()),
            (types::BOOLEAN, 4),
            (types::STRING, spec.limits.chars.min.saturating_add(2)),
            (types::ARRAY, values.saturating_add(items.max(1) + 1)),
            (types::OBJECT, self.owed(spec).max(1).saturating_add(1)),
        ]
    }

    /// The type of the shortest value of `spec` and its bytes.
    fn shortest_type(&self, spec: &Spec) -> (u8, usize) {
        let allowed = self.type_costs(spec).into_iter().filter(|(kind, _)| spec.types & kind != 0);
        allowed.min_by_key(|(_, cost)| *cost).unwrap_or((0, ENDLESS))
    }

    /// Write the shortest value of `node`.
    fn write_value(&self, node: NodeId, out: &mut Vec<u8>) {
        self.write(vec![Piece::Value(node)], out);
    }

    /// Write `count` times the shortest value of `node`, commas between.
    fn write_items(&self, node: NodeId, count: usize, out: &mut Vec<u8>) {
        self.write(items(node, count, out.len()), out);
    }

    fn write<'s>(&'s self, mut todo: Vec<Piece<'s>>, out: &mut Vec<u8>) {
        while let Some(piece) = todo.pop() {
            let node = match piece {
                Piece::Bytes(b) => {
                    out.extend_from_slice(b);
                    continue;
                }
                Piece::Again { from, times } => {
                    let end = out.len();
                    for _ in 0..times {
                        out.push(b',');
                        out.extend_from_within(from..end);
                    }
                    continue;
                }
                Piece::Value(node) => node,
            };
            let leaf = self.leaves(&node).iter().min_by_key(|&&l| self.costs[l]).expect("nodes in use have a value");
            match &self.nodes[*leaf] {
                Node::Literal(_) | Node::Names { .. } => {
                    let (literal, call) = self.literal_rest(*leaf, 0, 0);
                    out.extend_from_slice(literal);
                    todo.extend(call.into_iter().flat_map(rest_of_call));
                }
                Node::Spec(spec) => match self.shortest_type(spec).0 {
                    types::NULL => out.extend_from_slice(b"null"),
                    types::BOOLEAN => out.extend_from_slice(b"true"),
                    types::STRING => {
                        out.push(b'"');
                        Text::new(spec.limits.chars).end(self.filler, out);
                    }
                    types::ARRAY => {
                        out.push(b'[');
                        todo.push(Piece::Bytes(b"]"));
                        todo.extend(items(spec.items, spec.limits.items.min, out.len()));
                    }
                    types::OBJECT => {
                        out.push(b'{');
                        todo.push(Piece::Bytes(b"}"));
                        let required: Vec<&Prop> = spec.props.iter().filter(|p| p.required).collect();
                        for (i, p) in required.into_iter().enumerate().rev() {
                            todo.extend(member(p));
                            todo.extend((i > 0).then_some(Piece::Bytes(b",")));
                        }
                    }
                    _ => out.extend(shortest_integer(spec).bytes()),
                },
                Node::AnyOf(_) => unreachable!("alternatives have no alternatives"),
            }
        }
    }

    /// How many bytes [`Schema::ending`] writes, without writing them.
    pub(super) fn ending_size(&self, st: &State) -> usize {
        match (&st.top, &st.below) {
            (None, _) => 0,
            (Some(Frame::Key { s, raw }), Some(open)) => {
                let Frame::Object(o) = &open.frame else { unreachable!("keys belong to objects") };
                self.key_end(o, *s, raw).size + size_of(&open.below)
            }
            (Some(frame), below) => self.frame_size(frame) + size_of(below),
        }
    }

    /// How many bytes end `frame` alone (no key, which ends with its object).
    pub(super) fn frame_size(&self, frame: &Frame) -> usize {
        match frame {
            Frame::Value(node) => self.costs[*node],
            Frame::Number(n) => n.rest().map_or(ENDLESS, |rest| rest.len()),
            Frame::Word { word, pos } => word.len() - pos,
            Frame::Literal { node, pick, pos } => {
                let (rest, call) = self.literal_rest(*node, *pick, *pos);
                rest.len() + call.map_or(0, |call| call.owed)
            }
            Frame::Str(text) => text.ending_size(),
            Frame::Object(o) => match o.at {
                ObjAt::Open => o.owed.max(1),
                ObjAt::Comma => o.owed + 1,
                ObjAt::Colon => 1 + self.costs[o.value] + o.owed + 1,
                ObjAt::Key => 1 + self.key_end(o, StrState::NEW, &[]).size,
            },
            Frame::Array(a) => match a.allowed.min.saturating_sub(a.given) {
                0 => 1,
                // A comma before each but the first one.
                n => n * (self.costs[a.items] + 1) + usize::from(a.given > 0),
            },
            Frame::Key { .. } => unreachable!("keys end with their object"),
        }
    }

    /// The shortest rest of a literal of which `literals[pick][..pos]` was
    /// read. The name of a call also brings the rest of the call.
    fn literal_rest(&self, node: NodeId, pick: usize, pos: usize) -> (&[u8], Option<&Spec>) {
        let values = self.literals(node);
        let call = |i: usize| match &self.nodes[node] {
            Node::Names { calls, .. } => Some(self.spec(calls[i])),
            _ => None,
        };
        let possible = values.iter().enumerate().filter(|(_, v)| v.starts_with(&values[pick][..pos]));
        let rests = possible.map(|(i, v)| (&v[pos..], call(i)));
        rests.min_by_key(|(rest, call)| rest.len() + call.map_or(0, |call| call.owed)).expect("the literal read")
    }

    /// The shortest bytes that complete `st` (none if it is complete).
    pub(super) fn ending(&self, st: &State) -> Vec<u8> {
        let mut out = Vec::new();
        let mut frames = st.frames();
        while let Some(frame) = frames.next() {
            match frame {
                Frame::Value(node) => self.write_value(*node, &mut out),
                Frame::Number(n) => out.extend(n.rest().expect("a number that can end").bytes()),
                Frame::Word { word, pos } => out.extend_from_slice(&word[*pos..]),
                Frame::Literal { node, pick, pos } => {
                    let (rest, call) = self.literal_rest(*node, *pick, *pos);
                    out.extend_from_slice(rest);
                    self.write(call.into_iter().flat_map(rest_of_call).collect(), &mut out);
                }
                Frame::Str(text) => text.end(self.filler, &mut out),
                Frame::Key { s, raw } => {
                    let Some(Frame::Object(o)) = frames.next() else { unreachable!("keys belong to objects") };
                    self.end_key(o, *s, raw, &mut out);
                }
                Frame::Object(o) => match o.at {
                    ObjAt::Open => self.end_object(o, None, true, &mut out),
                    ObjAt::Comma => self.end_object(o, None, false, &mut out),
                    ObjAt::Colon => {
                        out.push(b':');
                        self.write_value(o.value, &mut out);
                        self.end_object(o, None, false, &mut out);
                    }
                    ObjAt::Key => {
                        out.push(b'"');
                        self.end_key(o, StrState::NEW, &[], &mut out);
                    }
                },
                Frame::Array(a) => {
                    let lacking = a.allowed.min.saturating_sub(a.given);
                    out.extend((a.given > 0 && lacking > 0).then_some(b','));
                    self.write_items(a.items, lacking, &mut out);
                    out.push(b']');
                }
            }
        }
        out
    }

    /// Write the required members `o` lacks besides `given`, and its end;
    /// `first`: it has no members yet.
    fn end_object(&self, o: &Obj, given: Option<usize>, mut first: bool, out: &mut Vec<u8>) {
        for (i, p) in self.spec(o.node).props.iter().enumerate() {
            if p.required && !o.used[i] && given != Some(i) {
                out.extend_from_slice(if first { b"\"" } else { b",\"" });
                out.extend_from_slice(&p.key);
                out.extend_from_slice(b"\":");
                self.write_value(p.node, out);
                first = false;
            }
        }
        out.push(b'}');
    }

    /// Write the rest of a key of `o`, of which `raw` was read (as `s`), its
    /// value and the end of the object.
    fn end_key(&self, o: &Obj, s: StrState, raw: &[u8], out: &mut Vec<u8>) {
        let end = self.key_end(o, s, raw);
        out.extend_from_slice(&end.rest);
        out.extend_from_slice(b"\":");
        self.write_value(end.value, out);
        self.end_object(o, end.given, false, out);
    }

    /// The shortest way to end a key of `o`, of which `raw` was read (as `s`),
    /// and the object: with one of the properties it may still name (required
    /// ones are due anyway) or a new free key.
    fn key_end<'s>(&'s self, o: &'s Obj, s: StrState, raw: &[u8]) -> KeyEnd<'s> {
        let size = |rest: usize, value: NodeId, owed: usize| rest + 2 + self.costs[value] + owed + 1;
        let sizes = self.allowed(o).filter(|(_, p)| p.key.starts_with(raw)).map(|(i, p)| {
            let owed = o.owed - if p.required { self.member_cost(p) } else { 0 };
            (size(p.key.len() - raw.len(), p.node, owed), i, p)
        });
        let named = sizes.min_by_key(|(size, ..)| *size).map(|(size, i, p)| {
            let rest = Cow::Borrowed(&p.key[raw.len()..]);
            KeyEnd { rest, value: p.node, given: Some(i), size }
        });
        let free = self.spec(o.node).additional.map(|value| {
            let rest = self.free_ending(o, s, raw);
            KeyEnd { size: size(rest.len(), value, o.owed), rest: Cow::Owned(rest), value, given: None }
        });
        named.into_iter().chain(free).min_by_key(|end| end.size).expect("a key read so far names something")
    }

    /// What completes the key `raw` (read as `s`) to one that `o` does not
    /// have and its schema does not name.
    fn free_ending(&self, o: &Obj, s: StrState, raw: &[u8]) -> Vec<u8> {
        let mut key = raw.to_vec();
        s.end(&mut key);
        // The numbers of fillers that would make it a key in use.
        let used = self.spec(o.node).props.iter().map(|p| &p.key).chain(&o.extra);
        let rests = used.filter_map(|k| k.strip_prefix(key.as_slice()));
        let taken: BTreeSet<usize> = rests.filter(|rest| rest.iter().all(|&b| b == self.filler)).map(<[u8]>::len).collect();
        let free = (0..).find(|n| !taken.contains(n)).expect("numbers do not end");
        key.resize(key.len() + free, self.filler);
        key.split_off(raw.len())
    }
}

/// The pieces of the member `p` of an object with its shortest value.
fn member(p: &Prop) -> [Piece<'_>; 4] {
    [Piece::Value(p.node), Piece::Bytes(b"\":"), Piece::Bytes(&p.key), Piece::Bytes(b"\"")]
}

/// The pieces of the members of a call after its name.
fn rest_of_call(call: &Spec) -> impl Iterator<Item = Piece<'_>> {
    call.props.iter().rev().flat_map(|p| member(p).into_iter().chain([Piece::Bytes(b",")]))
}

/// The pieces of `count` shortest values of `node`, commas between, when
/// written at `from`: the value is worked out once.
fn items<'s>(node: NodeId, count: usize, from: usize) -> Vec<Piece<'s>> {
    match count {
        0 => Vec::new(),
        _ => vec![Piece::Again { from, times: count - 1 }, Piece::Value(node)],
    }
}

/// The shortest integer of `spec`.
fn shortest_integer(spec: &Spec) -> String {
    match spec.limits.value.filter(|_| spec.types & types::NUMBER == 0) {
        Some(range) if range.min > 0 => range.min.to_string(),
        Some(range) if range.max < 0 => range.max.to_string(),
        _ => "0".into(),
    }
}
