//! [`ReplyConstraint`]: the token constraint that keeps tool calls and JSON
//! replies well-formed while leaving free text free.

use std::sync::Arc;

use super::super::chat::{THINK_CLOSE, TOOL_CALL_CLOSE, TOOL_CALL_OPEN};
use super::super::grammar::{is_ws, Constraint, JsonMachine};
use super::{Body, ReplySpec, MAX_GAP};

/// Where a reply is.
#[derive(Debug, Clone)]
enum Phase {
    /// Reasoning; `matched` bytes of `</think>` and `call` of `<tool_call>` seen.
    Think {
        matched: usize,
        call: usize,
    },
    /// Before a body of calls or JSON (whitespace allowed).
    Start {
        ws: u8,
    },
    /// Free text; `matched` bytes of `<tool_call>` seen.
    Text {
        matched: usize,
    },
    /// Inside the `<tool_call>` tag.
    Open {
        pos: usize,
    },
    /// The JSON of a call.
    Call(JsonMachine),
    /// Whitespace, then `</tool_call>`.
    Close {
        pos: usize,
        ws: u8,
    },
    /// After a call of a calls-only body: another call or the end.
    AfterCall {
        ws: u8,
    },
    Json(JsonMachine),
    /// Only whitespace (then an end-of-turn token); `ws` bytes so far.
    End {
        ws: u8,
    },
}

/// Next match length of `tag` after byte `b` (the tags have `<` only at their start).
fn advance_tag(tag: &str, matched: usize, b: u8) -> usize {
    let tag = tag.as_bytes();
    if tag[matched] == b {
        matched + 1
    } else {
        usize::from(tag[0] == b)
    }
}

/// Longest completion [`ReplyConstraint`] looks for.
const MAX_COMPLETION: usize = 4096;

/// Token constraint of a chat reply (see the [`tools`](super) module documentation).
///
/// Stop strings may only complete where the reply may end, so that e.g. a
/// client stop string never cuts a tool call in half.
#[derive(Debug, Clone)]
pub struct ReplyConstraint {
    spec: Arc<ReplySpec>,
    phase: Phase,
    /// Recent bytes, to spot stop strings across tokens.
    tail: Vec<u8>,
    /// A stop string ended the reply; later bytes do not matter.
    ended: bool,
}

impl ReplyConstraint {
    pub fn new(spec: ReplySpec) -> Self {
        let spec = Arc::new(spec);
        let phase = if spec.reasoning { Phase::Think { matched: 0, call: 0 } } else { Self::body_start(&spec) };
        Self { spec, phase, tail: Vec::new(), ended: false }
    }

    fn body_start(spec: &ReplySpec) -> Phase {
        match spec.body {
            Body::Text => Phase::Text { matched: 0 },
            Body::Calls | Body::Json(_) => Phase::Start { ws: 0 },
        }
    }

    fn call_machine(&self) -> Phase {
        Phase::Call(JsonMachine::new(self.spec.calls.clone().expect("calls are allowed")))
    }

    /// Phase after a complete call.
    fn after_call(&self) -> Phase {
        match (&self.spec.body, self.spec.parallel) {
            (_, false) => Phase::End { ws: 0 },
            (Body::Text, true) => Phase::Text { matched: 0 },
            (_, true) => Phase::AfterCall { ws: 0 },
        }
    }

    /// Read one byte; `false` rejects it (the state may then be garbage).
    fn feed_byte(&mut self, b: u8) -> bool {
        if self.ended {
            return true;
        }
        self.tail.push(b);
        if self.spec.stops.iter().any(|s| self.tail.ends_with(s.as_bytes())) {
            self.ended = self.can_end();
            return self.ended;
        }
        let keep = self.spec.stops.iter().map(String::len).max().unwrap_or(0);
        if self.tail.len() > keep {
            self.tail.drain(..self.tail.len() - keep);
        }
        self.step(b)
    }

    fn step(&mut self, b: u8) -> bool {
        loop {
            match &mut self.phase {
                Phase::Think { matched, call } => {
                    *matched = advance_tag(THINK_CLOSE, *matched, b);
                    *call = advance_tag(TOOL_CALL_OPEN, *call, b);
                    if *matched == THINK_CLOSE.len() {
                        self.phase = Self::body_start(&self.spec);
                    } else if *call == TOOL_CALL_OPEN.len() {
                        // A call ends the reasoning even without `</think>`
                        // (so the parser reads it): it must be valid.
                        if self.spec.calls.is_none() {
                            return false;
                        }
                        self.phase = self.call_machine();
                    }
                    return true;
                }
                Phase::Text { matched } => {
                    *matched = advance_tag(TOOL_CALL_OPEN, *matched, b);
                    if *matched == TOOL_CALL_OPEN.len() {
                        if self.spec.calls.is_none() {
                            return false;
                        }
                        self.phase = self.call_machine();
                    }
                    return true;
                }
                Phase::Start { ws } | Phase::AfterCall { ws } | Phase::End { ws } if is_ws(b) => {
                    *ws += 1;
                    return *ws <= MAX_GAP;
                }
                Phase::Start { .. } => {
                    self.phase = match &self.spec.body {
                        Body::Json(schema) if b != b'<' || self.spec.calls.is_none() => Phase::Json(JsonMachine::new(schema.clone())),
                        _ => Phase::Open { pos: 0 },
                    };
                }
                Phase::AfterCall { .. } => {
                    if b != b'<' {
                        return false;
                    }
                    self.phase = Phase::Open { pos: 0 };
                }
                Phase::Open { pos } => {
                    if TOOL_CALL_OPEN.as_bytes()[*pos] != b {
                        return false;
                    }
                    *pos += 1;
                    if *pos == TOOL_CALL_OPEN.len() {
                        self.phase = self.call_machine();
                    }
                    return true;
                }
                Phase::Call(m) => {
                    if m.feed(&[b]) {
                        return true;
                    }
                    if !m.is_complete() {
                        return false;
                    }
                    self.phase = Phase::Close { pos: 0, ws: 0 };
                }
                Phase::Close { pos, ws } => {
                    if *pos == 0 && is_ws(b) {
                        *ws += 1;
                        return *ws <= MAX_GAP;
                    }
                    if TOOL_CALL_CLOSE.as_bytes()[*pos] != b {
                        return false;
                    }
                    *pos += 1;
                    if *pos == TOOL_CALL_CLOSE.len() {
                        self.phase = self.after_call();
                    }
                    return true;
                }
                Phase::Json(m) => {
                    if m.feed(&[b]) {
                        return true;
                    }
                    if !m.is_complete() {
                        return false;
                    }
                    self.phase = Phase::End { ws: 0 };
                }
                Phase::End { .. } => return false,
            }
        }
    }

    /// A byte that leads towards a point where the reply may end.
    fn suggest(&self) -> Option<u8> {
        match &self.phase {
            Phase::Think { matched, .. } => Some(THINK_CLOSE.as_bytes()[*matched]),
            Phase::Start { .. } => match &self.spec.body {
                Body::Json(schema) => JsonMachine::new(schema.clone()).suggest(),
                _ => Some(b'<'),
            },
            Phase::Open { pos } => Some(TOOL_CALL_OPEN.as_bytes()[*pos]),
            Phase::Call(m) if m.is_complete() => Some(b'\n'),
            Phase::Call(m) | Phase::Json(m) => m.suggest(),
            Phase::Close { pos, .. } => Some(TOOL_CALL_CLOSE.as_bytes()[*pos]),
            Phase::Text { .. } | Phase::AfterCall { .. } | Phase::End { .. } => None,
        }
    }
}

impl Constraint for ReplyConstraint {
    fn allows(&self, bytes: &[u8]) -> bool {
        let mut c = self.clone();
        bytes.iter().all(|&b| c.feed_byte(b))
    }

    fn advance(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.feed_byte(b);
        }
    }

    fn can_end(&self) -> bool {
        match &self.phase {
            _ if self.ended => true,
            // Forcing the reasoning to close makes a model that wrote a call
            // into it without the tag (Ternary-Bonsai with reasoning
            // pre-filled) invent an answer instead of calling again.
            Phase::Think { .. } => matches!(self.spec.body, Body::Text),
            Phase::Text { .. } | Phase::AfterCall { .. } | Phase::End { .. } => true,
            Phase::Json(m) => m.is_complete(),
            Phase::Start { .. } | Phase::Open { .. } | Phase::Call(_) | Phase::Close { .. } => false,
        }
    }

    fn completion(&self) -> Option<Vec<u8>> {
        let mut c = self.clone();
        let mut out = Vec::new();
        while !c.can_end() {
            let b = c.suggest().filter(|_| out.len() < MAX_COMPLETION)?;
            if !c.feed_byte(b) {
                return None;
            }
            out.push(b);
        }
        Some(out)
    }

    fn completion_after(&self, bytes: &[u8]) -> Option<Vec<u8>> {
        let mut c = self.clone();
        bytes.iter().all(|&b| c.feed_byte(b)).then(|| c.completion()).flatten()
    }

    fn fork(&self) -> Option<Box<dyn Constraint>> {
        Some(Box::new(self.clone()))
    }
}
