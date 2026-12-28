//! [`ReplyConstraint`]: the token constraint that keeps tool calls and JSON
//! replies well-formed while leaving free text free.

use std::sync::Arc;

use super::super::chat::{THINK_CLOSE, TOOL_CALL_CLOSE, TOOL_CALL_OPEN};
use super::super::grammar::{is_ws, Constraint, JsonMachine, Schema, FILLER};
use super::calls::{CallGrammar, CallMachine};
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
    /// The text of a call.
    Call(CallMachine),
    /// Whitespace, then `</tool_call>`.
    Close {
        pos: usize,
        ws: u8,
    },
    /// After a call: another call or the end.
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

/// Token constraint of a chat reply (see the [`tools`](super) module documentation).
///
/// Stop strings may only complete where the reply may end, or if they start
/// after a call, so that e.g. a client stop string never cuts a tool call in
/// half: with `</tool_call>` as a stop string, the call is the end of the reply.
#[derive(Debug, Clone)]
pub struct ReplyConstraint {
    spec: Arc<ReplySpec>,
    phase: Phase,
    /// Recent bytes, to spot stop strings across tokens.
    tail: Vec<u8>,
    /// Bytes read since the text of the last call was complete.
    since_call: Option<usize>,
    /// A stop string ended the reply; later bytes do not matter.
    ended: bool,
    /// What the schemas of `spec` fill strings with.
    filler: u8,
}

impl ReplyConstraint {
    pub fn new(spec: ReplySpec) -> Self {
        let spec = Arc::new(spec);
        let phase = if spec.reasoning { Phase::Think { matched: 0, call: 0 } } else { Self::body_start(&spec) };
        Self { spec, phase, tail: Vec::new(), since_call: None, ended: false, filler: FILLER }
    }

    /// Read the start of the reply that the prompt holds
    /// ([`ReplySpec::prefill`]). Stop strings do not count there: they end
    /// the text that is generated.
    pub fn advance_prefill(&mut self, prefill: &str) {
        prefill.bytes().for_each(|b| _ = self.step(b));
    }

    fn body_start(spec: &ReplySpec) -> Phase {
        match spec.body {
            Body::Text => Phase::Text { matched: 0 },
            Body::Calls | Body::Json(_) => Phase::Start { ws: 0 },
        }
    }

    fn call_machine(&self) -> Phase {
        Phase::Call(self.spec.calls.as_ref().expect("calls are allowed").machine())
    }

    /// Phase after a complete call.
    fn after_call(&self) -> Phase {
        match (&self.spec.body, self.spec.parallel) {
            (_, false) => Phase::End { ws: 0 },
            // Models that write XML are told to add nothing after a call. Left
            // free, they go on with reasoning and an answer of their own making.
            (Body::Text, true) if !matches!(self.spec.calls, Some(CallGrammar::Xml(_))) => Phase::Text { matched: 0 },
            (_, true) => Phase::AfterCall { ws: 0 },
        }
    }

    /// Read one byte; `false` rejects it (the state may then be garbage).
    fn feed_byte(&mut self, b: u8) -> bool {
        if self.ended {
            return true;
        }
        self.tail.push(b);
        let mut stops = self.spec.stops.iter().filter(|s| self.tail.ends_with(s.as_bytes())).peekable();
        if stops.peek().is_some() {
            // The text ends before the stop string, which must not start in a call.
            self.ended = match self.since_call {
                Some(since) => stops.all(|s| s.len() <= since + 1) && (self.can_end() || self.step(b)),
                None => self.can_end(),
            };
            return self.ended;
        }
        let keep = self.spec.stops.iter().map(String::len).max().unwrap_or(0);
        self.tail.drain(..self.tail.len().saturating_sub(keep));
        let read = self.step(b);
        self.since_call = match &self.phase {
            Phase::Call(m) => m.is_complete().then_some(0),
            _ => self.since_call.map(|since| since + 1),
        };
        read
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

    /// Bytes that complete the current phase, leading towards a point where
    /// the reply may end; `None` where it may end already.
    fn closing(&self) -> Option<Vec<u8>> {
        match &self.phase {
            Phase::Think { matched, .. } => Some(THINK_CLOSE.as_bytes()[*matched..].to_vec()),
            Phase::Start { .. } => Some(TOOL_CALL_OPEN.into()),
            Phase::Open { pos } => Some(TOOL_CALL_OPEN.as_bytes()[*pos..].to_vec()),
            Phase::Call(m) if m.is_complete() => Some(m.close().into()),
            Phase::Call(m) => Some(m.completion()),
            Phase::Json(m) => Some(m.completion()),
            Phase::Close { pos, .. } => Some(TOOL_CALL_CLOSE.as_bytes()[*pos..].to_vec()),
            Phase::Text { .. } | Phase::AfterCall { .. } | Phase::End { .. } => None,
        }
    }
}

impl Constraint for ReplyConstraint {
    fn allows(&self, bytes: &[u8]) -> bool {
        let mut c = self.clone();
        bytes.iter().all(|&b| c.feed_byte(b))
    }

    fn breaks_off(&self, bytes: &[u8]) -> bool {
        // Tags of the XML format that close something start with a token `</`.
        if bytes.last() != Some(&b'<') || !matches!(self.spec.calls, Some(CallGrammar::Xml(_))) {
            return false;
        }
        let mut c = self.clone();
        c.advance(bytes);
        match &c.phase {
            Phase::Call(m) => m.must_close(),
            Phase::Close { pos, .. } => *pos == 1,
            _ => false,
        }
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
            if let (Phase::Start { .. }, Body::Json(schema)) = (&c.phase, &c.spec.body) {
                c.phase = Phase::Json(JsonMachine::new(schema.clone()));
            }
            // Every phase leads to a later one, up to the end of the reply.
            let bytes = c.closing()?;
            // The JSON may be long and have many parse states, and this is
            // asked for every token: its completion is not parsed again.
            let read = match &mut c.phase {
                Phase::Call(m) if !m.is_complete() => {
                    m.finish();
                    true
                }
                Phase::Json(m) if !m.is_complete() => {
                    m.finish();
                    true
                }
                _ => bytes.iter().all(|&b| c.step(b)),
            };
            if !read {
                return None;
            }
            out.extend(bytes);
        }
        Some(out)
    }

    fn completion_after(&self, bytes: &[u8]) -> Option<Vec<u8>> {
        let mut c = self.clone();
        bytes.iter().all(|&b| c.feed_byte(b)).then(|| c.completion()).flatten()
    }

    fn fill_with(&mut self, filler: u8) {
        if std::mem::replace(&mut self.filler, filler) == filler {
            return;
        }
        let spec = Arc::make_mut(&mut self.spec);
        if let Some(calls) = &mut spec.calls {
            calls.fill_with(filler);
            if let Phase::Call(m) = &mut self.phase {
                m.fill_from(calls);
            }
        }
        if let Body::Json(schema) = &mut spec.body {
            Schema::fill_with(schema, filler);
        }
        if let Phase::Json(m) = &mut self.phase {
            m.fill_with(filler);
        }
    }

    fn fork(&self) -> Option<Box<dyn Constraint>> {
        Some(Box::new(self.clone()))
    }
}
