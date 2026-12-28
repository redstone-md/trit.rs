//! Constrained decoding: a [`Constraint`] consulted for every sampled token,
//! and an incremental JSON validator guided by a JSON Schema subset.
//!
//! [`JsonMachine`] reads a JSON document byte by byte and rejects any byte
//! that cannot lead to a document valid against its [`Schema`], so text it
//! accepted can always be completed ([`JsonMachine::completion`] finds the
//! shortest completion). It never accepts a prefix without a valid continuation,
//! which is what lets a sampler mask tokens without ever getting stuck.
//!
//! Supported schema keywords: `type` (also arrays of types), `properties`,
//! `required`, `additionalProperties`, `items`, `enum`, `const`, `anyOf` /
//! `oneOf` (as alternatives), `allOf`, `nullable`, local `$ref`s (`#`,
//! `#/$defs/…`, `#/definitions/…`), recursive ones included, the sizes of
//! arrays and strings (`minItems`, `maxLength`, …) and the bounds of
//! integers (`minimum`, `exclusiveMaximum`, …). Those given side by side
//! hold together. Other keywords are ignored.

mod closing;
mod compile;
mod keywords;
mod lexer;
mod limits;
mod literal;
mod schema;
mod state;
#[cfg(test)]
mod tests;

use std::sync::Arc;

pub(in crate::inference) use compile::Work;
pub(in crate::inference) use lexer::is_ws;
pub(in crate::inference) use schema::Parameters;
pub use schema::Schema;
use state::{State, Successors};

/// A rule on the text a model may generate, checked token by token.
pub trait Constraint {
    /// Whether text with these bytes may come next.
    fn allows(&self, bytes: &[u8]) -> bool;

    /// Whether a token with these bytes is better avoided where others may
    /// come next: it leaves a piece of fixed text broken off where models
    /// never do, and the odd spelling throws off what they write next.
    fn breaks_off(&self, bytes: &[u8]) -> bool {
        let _ = bytes;
        false
    }

    /// Accept the bytes of a generated token (which [`Constraint::allows`] approved).
    fn advance(&mut self, bytes: &[u8]);

    /// Whether the text may end here (an end-of-turn token is allowed).
    fn can_end(&self) -> bool;

    /// Bytes that complete the output from here (empty when it may end now),
    /// used to close it before the token budget runs out; `None` if unknown.
    /// They may hold a text that [`Constraint::allows`] refuses, such as a
    /// stop string: others are needed there, but hardly fewer.
    fn completion(&self) -> Option<Vec<u8>> {
        None
    }

    /// [`Constraint::completion`] after `bytes` (`None` if they are not allowed).
    fn completion_after(&self, bytes: &[u8]) -> Option<Vec<u8>> {
        let _ = bytes;
        None
    }

    /// Fill strings that a completion must make longer with `filler`, a
    /// printable ASCII character that needs no escape, instead of `_`
    /// (which the output may not be able to hold).
    fn fill_with(&mut self, filler: u8) {
        let _ = filler;
    }

    /// An independent copy of the current state (speculative decoding checks
    /// draft tokens on it); `None` if the constraint cannot be copied.
    fn fork(&self) -> Option<Box<dyn Constraint>> {
        None
    }
}

/// Index of a schema node.
pub(in crate::inference) type NodeId = usize;

/// Node accepting any JSON value.
pub(in crate::inference) const ANY: NodeId = 0;
/// Node accepting nothing (schema `false`).
const NEVER: NodeId = 1;

/// Consecutive whitespace bytes allowed between JSON tokens, so that a weak
/// model cannot pad forever.
pub(in crate::inference) const MAX_WS: u8 = 24;
/// Longest accepted number, in bytes.
const MAX_NUMBER: u8 = 32;
/// Most exponent digits of a number.
const MAX_EXPONENT: u8 = 2;
/// Parse states kept alive at once (alternatives of `anyOf`).
const MAX_STATES: usize = 128;

/// What completions fill strings with, unless told otherwise.
pub(in crate::inference) const FILLER: u8 = b'_';

/// Longest completion, in bytes. A value that needs more is never started.
const MAX_COMPLETION: usize = 1 << 16;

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
        Self::at(schema, root)
    }

    /// Expect one value of `node`, a part of `schema`.
    pub(in crate::inference) fn at(schema: Arc<Schema>, node: NodeId) -> Self {
        Self { states: vec![State::expecting(&schema, node)], schema }
    }

    /// Have completions fill strings as `schema` says, which is that of this
    /// machine but for that.
    pub(in crate::inference) fn fill_from(&mut self, schema: &Arc<Schema>) {
        self.schema = schema.clone();
    }

    /// Ways of reading the text so far.
    pub(in crate::inference) fn ways(&self) -> usize {
        self.states.len()
    }

    fn successors(&self, bytes: &[u8]) -> Vec<State> {
        let mut states = self.states.clone();
        for &b in bytes {
            let mut next = Successors::new(&self.schema);
            for st in states {
                self.schema.step(st, b, &mut next);
            }
            states = next.states;
            if states.is_empty() {
                return states;
            }
        }
        states.retain(|st| st.size <= MAX_COMPLETION);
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

    /// The shortest bytes that complete the value from here (empty if complete).
    pub fn completion(&self) -> Vec<u8> {
        let shortest = self.states.iter().min_by_key(|st| st.size).expect("a machine has a state");
        let ending = self.schema.ending(shortest);
        debug_assert_eq!(ending.len(), shortest.size);
        ending
    }

    /// How many bytes [`JsonMachine::completion`] writes, without writing them.
    pub(in crate::inference) fn completion_size(&self) -> usize {
        self.states.iter().map(|st| st.size).min().expect("a machine has a state")
    }

    /// Take [`JsonMachine::completion`] as read.
    pub(in crate::inference) fn finish(&mut self) {
        self.states = vec![State::finished()];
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
        Some(JsonMachine::completion(self))
    }

    fn completion_after(&self, bytes: &[u8]) -> Option<Vec<u8>> {
        let mut m = self.clone();
        m.feed(bytes).then(|| JsonMachine::completion(&m))
    }

    fn fill_with(&mut self, filler: u8) {
        Schema::fill_with(&mut self.schema, filler);
    }

    fn fork(&self) -> Option<Box<dyn Constraint>> {
        Some(Box::new(self.clone()))
    }
}
