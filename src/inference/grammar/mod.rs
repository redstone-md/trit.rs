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

mod lexer;
mod schema;
mod state;
#[cfg(test)]
mod tests;

use std::sync::Arc;

pub(in crate::inference) use lexer::is_ws;
pub use schema::Schema;
use state::{Frame, State};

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
