//! OpenAI tool calling in the Hermes format that Qwen-family models are
//! trained on, and the constraint that keeps their tool calls and JSON
//! replies well-formed.
//!
//! A model calls a tool by writing
//!
//! ```text
//! <tool_call>
//! {"name": "get_weather", "arguments": {"city": "Paris"}}
//! </tool_call>
//! ```
//!
//! [`ReplyConstraint`] lets the model write freely but, once a `<tool_call>`
//! starts, only allows a JSON object naming one of the request's tools with
//! arguments valid against its parameter schema ([`crate::inference::grammar`]).
//! [`ReplyParser`] takes a reply apart (streamed or whole) into reasoning,
//! visible text and tool calls.

use std::sync::Arc;

use rand::distributions::Alphanumeric;
use rand::Rng;
use serde_json::Value;

use super::chat::{THINK_CLOSE, TOOL_CALL_CLOSE, TOOL_CALL_OPEN};
use super::grammar::{Constraint, JsonMachine, Schema};
use super::json::Json;
use super::{ReasoningSplitter, ReplyParts};
use crate::Result;

/// A function the model may call.
#[derive(Debug, Clone, PartialEq)]
pub struct Tool {
    pub name: String,
    /// JSON Schema of the arguments object.
    pub parameters: Value,
    /// The whole definition as the chat template's `tojson` writes it.
    pub rendered: String,
}

/// OpenAI `tool_choice`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    /// The model decides (the default).
    Auto,
    /// The model may not call tools.
    None,
    /// The model must call at least one tool.
    Required,
    /// The model must call this function.
    Function(String),
}

/// OpenAI `response_format`.
#[derive(Debug, Clone, PartialEq)]
pub enum ResponseFormat {
    Text,
    /// A JSON object (`json_object`), valid against `schema` if given (`json_schema`).
    Json {
        schema: Option<Value>,
    },
}

/// Whitespace bytes allowed between the parts of a reply that are
/// constrained (around tool calls and JSON replies).
const MAX_GAP: u8 = 8;

/// The shape a reply must have.
#[derive(Debug, Clone)]
pub struct ReplySpec {
    /// The reply starts inside a `<think>` block (pre-filled by the template).
    pub reasoning: bool,
    pub body: Body,
    /// Grammar of the JSON inside `<tool_call>`; `None` forbids tool calls.
    pub calls: Option<Arc<Schema>>,
    /// More than one tool call may be made.
    pub parallel: bool,
    /// The function `tool_choice` names.
    pub named: Option<String>,
    /// Texts that end the reply (template and client stop strings).
    pub stops: Vec<String>,
}

/// What follows the reasoning of a reply.
#[derive(Debug, Clone)]
pub enum Body {
    /// Free text, with tool calls anywhere (if allowed).
    Text,
    /// Tool calls only, at least one.
    Calls,
    /// A JSON value (or tool calls, if allowed).
    Json(Arc<Schema>),
}

impl ReplySpec {
    /// The constraint of a chat request, or `None` when replies are free
    /// text without tools. Fails for invalid tool parameter or response schemas.
    pub fn new(
        tools: &[Tool],
        choice: &ToolChoice,
        parallel: bool,
        format: &ResponseFormat,
        reasoning: bool,
        stops: Vec<String>,
    ) -> Result<Option<Self>> {
        let named = match choice {
            ToolChoice::Function(name) => Some(name.clone()),
            _ => None,
        };
        let callable: Vec<&Tool> = match choice {
            ToolChoice::None => Vec::new(),
            ToolChoice::Function(name) => tools.iter().filter(|t| &t.name == name).collect(),
            ToolChoice::Auto | ToolChoice::Required => tools.iter().collect(),
        };
        let calls = if callable.is_empty() {
            None
        } else {
            Some(Arc::new(Schema::tool_calls(callable.iter().map(|t| (t.name.as_str(), &t.parameters)))?))
        };
        let body = match (choice, format) {
            (ToolChoice::Required | ToolChoice::Function(_), _) if calls.is_some() => Body::Calls,
            (_, ResponseFormat::Json { schema: Some(s) }) => Body::Json(Arc::new(Schema::compile(s)?)),
            (_, ResponseFormat::Json { schema: None }) => Body::Json(Arc::new(Schema::any_object())),
            (_, ResponseFormat::Text) if tools.is_empty() => return Ok(None),
            (_, ResponseFormat::Text) => Body::Text,
        };
        Ok(Some(Self { reasoning, body, calls, parallel, named, stops }))
    }

    /// Text that starts the reply in the prompt itself, when it is fixed:
    /// the opening of a required call (and the name of a named function).
    pub fn prefill(&self) -> String {
        if self.reasoning || !matches!(self.body, Body::Calls) {
            return String::new();
        }
        let mut text = format!("{TOOL_CALL_OPEN}\n");
        if let Some(name) = &self.named {
            text.push_str(&format!("{{\"name\": {}, \"arguments\": ", Json::String(name.clone()).python()));
        }
        text
    }
}

/// Where a reply is.
#[derive(Debug, Clone)]
enum Phase {
    /// Reasoning; `matched` bytes of `</think>` seen.
    Think {
        matched: usize,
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

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

/// Longest completion [`ReplyConstraint`] looks for.
const MAX_COMPLETION: usize = 4096;

/// Token constraint of a chat reply (see the module documentation).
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
        let phase = if spec.reasoning { Phase::Think { matched: 0 } } else { Self::body_start(&spec) };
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
                Phase::Think { matched } => {
                    *matched = advance_tag(THINK_CLOSE, *matched, b);
                    if *matched == THINK_CLOSE.len() {
                        self.phase = Self::body_start(&self.spec);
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
            Phase::Think { matched } => Some(THINK_CLOSE.as_bytes()[*matched]),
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

/// A piece of the visible part of a reply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReplyEvent {
    Reasoning(String),
    /// Text outside tool calls.
    Text(String),
    /// Call `index` of the reply starts.
    CallStart {
        index: usize,
        id: String,
        name: String,
    },
    /// A piece of the arguments (JSON text) of call `index`.
    CallArguments {
        index: usize,
        text: String,
    },
}

/// A fresh OpenAI-style tool call id.
fn call_id() -> String {
    let suffix: String = rand::thread_rng().sample_iter(&Alphanumeric).take(24).map(char::from).collect();
    format!("call_{suffix}")
}

/// Length of the longest suffix of `text` that is a proper prefix of `tag`.
fn partial_suffix(text: &str, tag: &str) -> usize {
    (1..tag.len().min(text.len() + 1)).rev().find(|&n| text.ends_with(&tag[..n])).unwrap_or(0)
}

/// End of the head `{"name": "<name>", "arguments": ` of a call's JSON in
/// `body` and the name, once the arguments object started (arguments given
/// as a JSON string are decoded when the call is complete instead).
fn call_head(body: &str) -> Option<(String, usize)> {
    let mut rest = body.trim_start().strip_prefix('{')?.trim_start().strip_prefix("\"name\"")?.trim_start().strip_prefix(':')?;
    rest = rest.trim_start().strip_prefix('"')?;
    let end = rest.find(['"', '\\'])?;
    if rest.as_bytes()[end] != b'"' {
        return None;
    }
    let name = rest[..end].to_string();
    rest = rest[end + 1..].trim_start().strip_prefix(',')?.trim_start().strip_prefix("\"arguments\"")?.trim_start().strip_prefix(':')?;
    let args = rest.trim_start();
    args.starts_with('{').then(|| (name, body.len() - args.len()))
}

/// End of the arguments in a call's JSON text `body` whose arguments start
/// at `start`: before the object's closing brace, if it may have arrived.
fn arguments_end(body: &str, start: usize) -> usize {
    let mut end = body.trim_end().len();
    if body[..end].ends_with('}') {
        end = body[..end - 1].trim_end().len();
    }
    end.max(start)
}

/// A call being read: its index and, once the head was read, where its
/// arguments start and how much of them was passed on.
#[derive(Debug, Clone)]
struct OpenCall {
    index: usize,
    args: Option<(usize, usize)>,
}

/// Streaming split of a reply's answer into text and `<tool_call>` blocks
/// (see [`ReplyParser`]).
#[derive(Debug, Clone, Default)]
struct ToolCallSplitter {
    /// Text not yet passed on (a possible partial tag, trailing whitespace, a call).
    pending: String,
    call: Option<OpenCall>,
    calls: usize,
    /// Drop leading whitespace (after a call).
    trim_start: bool,
}

impl ToolCallSplitter {
    fn push(&mut self, piece: &str, out: &mut Vec<ReplyEvent>) {
        self.pending.push_str(piece);
        loop {
            let Some(call) = &mut self.call else {
                if self.trim_start {
                    let trimmed = self.pending.trim_start();
                    if trimmed.is_empty() {
                        self.pending.clear();
                        return;
                    }
                    self.pending = trimmed.to_string();
                    self.trim_start = false;
                }
                if let Some(pos) = self.pending.find(TOOL_CALL_OPEN) {
                    push_text(out, self.pending[..pos].trim_end());
                    self.pending.drain(..pos + TOOL_CALL_OPEN.len());
                    self.call = Some(OpenCall { index: self.calls, args: None });
                    self.calls += 1;
                    continue;
                }
                // Hold back a possible partial tag and trailing whitespace.
                let cut = self.pending.len() - partial_suffix(&self.pending, TOOL_CALL_OPEN);
                let cut = self.pending[..cut].trim_end().len();
                push_text(out, &self.pending[..cut]);
                self.pending.drain(..cut);
                return;
            };
            if let Some(end) = self.pending.find(TOOL_CALL_CLOSE) {
                let call = call.clone();
                self.finish_call(&call, end, out);
                self.pending.drain(..end + TOOL_CALL_CLOSE.len());
                self.call = None;
                self.trim_start = true;
                continue;
            }
            if call.args.is_none() {
                if let Some((name, start)) = call_head(&self.pending) {
                    out.push(ReplyEvent::CallStart { index: call.index, id: call_id(), name });
                    call.args = Some((start, start));
                }
            }
            if let Some((start, sent)) = &mut call.args {
                let safe = self.pending.len() - partial_suffix(&self.pending, TOOL_CALL_CLOSE);
                let end = arguments_end(&self.pending[..safe], *start);
                if end > *sent {
                    out.push(ReplyEvent::CallArguments { index: call.index, text: self.pending[*sent..end].to_string() });
                    *sent = end;
                }
            }
            return;
        }
    }

    /// Pass on the rest of `call`, whose JSON text is `pending[..end]`.
    fn finish_call(&mut self, call: &OpenCall, end: usize, out: &mut Vec<ReplyEvent>) {
        let body = &self.pending[..end];
        let args = call.args.or_else(|| {
            let (name, start) = call_head(body)?;
            out.push(ReplyEvent::CallStart { index: call.index, id: call_id(), name });
            Some((start, start))
        });
        if let Some((start, sent)) = args {
            let end = arguments_end(body, start).max(sent);
            if end > sent {
                out.push(ReplyEvent::CallArguments { index: call.index, text: body[sent..end].to_string() });
            }
            return;
        }
        let parsed = Json::parse(body).ok().and_then(|v| {
            let name = v.get("name")?.as_str()?.to_string();
            let args = match v.get("arguments") {
                Some(Json::String(s)) => s.clone(),
                Some(a) => a.python(),
                None => "{}".into(),
            };
            Some((name, args))
        });
        match parsed {
            Some((name, args)) => {
                out.push(ReplyEvent::CallStart { index: call.index, id: call_id(), name });
                out.push(ReplyEvent::CallArguments { index: call.index, text: args });
            }
            None => {
                // Not a call after all: show it as text.
                self.calls -= 1;
                push_text(out, &format!("{TOOL_CALL_OPEN}{body}{TOOL_CALL_CLOSE}"));
            }
        }
    }

    fn finish(&mut self, out: &mut Vec<ReplyEvent>) {
        if let Some(call) = self.call.take() {
            // A call cut off before its closing tag (or the model omitted it).
            let end = self.pending.len();
            self.finish_call(&call, end, out);
        } else if self.calls > 0 {
            push_text(out, self.pending.trim_end());
        } else if !self.trim_start {
            push_text(out, &self.pending);
        }
        self.pending.clear();
    }
}

fn push_text(out: &mut Vec<ReplyEvent>, text: &str) {
    if !text.is_empty() {
        out.push(ReplyEvent::Text(text.to_string()));
    }
}

/// Streaming split of a reply into reasoning, text and tool calls.
///
/// Text is consumed in arbitrary pieces; tags split across pieces are
/// recognised and never shown. Tool calls are reported as soon as their
/// name is known, and their arguments as they arrive (the arguments of
/// a call are the JSON text the model wrote). Whitespace around calls is
/// dropped. Parsing a whole reply at once or piece by piece gives the same
/// events (but for how text and arguments are cut into pieces).
#[derive(Debug, Clone)]
pub struct ReplyParser {
    reasoning: ReasoningSplitter,
    /// `None`: no tools, all text is content.
    tools: Option<ToolCallSplitter>,
}

impl ReplyParser {
    /// `tools`: take out tool calls.
    pub fn new(reasoning: ReasoningSplitter, tools: bool) -> Self {
        Self { reasoning, tools: tools.then(ToolCallSplitter::default) }
    }

    /// Route a new piece; returns what can be shown now.
    pub fn push(&mut self, piece: &str) -> Vec<ReplyEvent> {
        let parts = self.reasoning.push(piece);
        self.route(parts, false)
    }

    /// Flush what was held back at the end of the reply.
    pub fn finish(&mut self) -> Vec<ReplyEvent> {
        let parts = self.reasoning.finish();
        self.route(parts, true)
    }

    /// Calls reported so far.
    pub fn calls(&self) -> usize {
        self.tools.as_ref().map_or(0, |t| t.calls)
    }

    fn route(&mut self, parts: ReplyParts, last: bool) -> Vec<ReplyEvent> {
        let mut out = Vec::new();
        if !parts.reasoning.is_empty() {
            out.push(ReplyEvent::Reasoning(parts.reasoning));
        }
        match &mut self.tools {
            None => push_text(&mut out, &parts.content),
            Some(t) => {
                t.push(&parts.content, &mut out);
                if last {
                    t.finish(&mut out);
                }
            }
        }
        out
    }
}

/// A whole reply taken apart.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedReply {
    pub reasoning: String,
    pub content: String,
    /// `(id, name, arguments)` of each call.
    pub calls: Vec<(String, String, String)>,
}

impl ParsedReply {
    /// Parse a complete reply with `parser`.
    pub fn parse(mut parser: ReplyParser, text: &str) -> Self {
        let mut events = parser.push(text);
        events.extend(parser.finish());
        let mut reply = Self::default();
        for e in events {
            match e {
                ReplyEvent::Reasoning(r) => reply.reasoning.push_str(&r),
                ReplyEvent::Text(t) => reply.content.push_str(&t),
                ReplyEvent::CallStart { id, name, .. } => reply.calls.push((id, name, String::new())),
                ReplyEvent::CallArguments { index, text } => reply.calls[index].2.push_str(&text),
            }
        }
        reply
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tool(name: &str, parameters: Value) -> Tool {
        Tool { name: name.into(), parameters, rendered: String::new() }
    }

    fn tools() -> Vec<Tool> {
        vec![
            tool("get_weather", json!({ "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] })),
            tool("now", json!({ "type": "object", "properties": {} })),
        ]
    }

    fn constraint(choice: ToolChoice, parallel: bool, format: ResponseFormat, reasoning: bool) -> ReplyConstraint {
        let stops = vec!["<|im_end|>".to_string()];
        ReplyConstraint::new(ReplySpec::new(&tools(), &choice, parallel, &format, reasoning, stops).unwrap().unwrap())
    }

    /// Whether `text` is accepted and may end there.
    fn accepts(c: &ReplyConstraint, text: &str) -> bool {
        let mut c = c.clone();
        let ok = c.allows(text.as_bytes());
        c.advance(text.as_bytes());
        ok && c.can_end()
    }

    const CALL: &str = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

    #[test]
    fn auto_tools_allow_text_and_valid_calls() {
        let c = constraint(ToolChoice::Auto, true, ResponseFormat::Text, false);
        assert!(accepts(&c, "Just text < and <tool and <tool_ca."));
        assert!(accepts(&c, &format!("Let me check.\n{CALL}\n{CALL}")));
        assert!(!c.allows(b"<tool_call>\n{\"name\": \"rm_rf\""));
        assert!(!c.allows(b"<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {}}"));
        assert!(!accepts(&c, "<tool_call>\n{\"name\": \"now\", \"arguments\": {}}"), "the call must be closed");
        // A stop string cannot end the reply inside a call.
        assert!(!c.allows(b"<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"<|im_end|>"));
        assert!(c.allows(b"Done.<|im_end|>"));
        let single = constraint(ToolChoice::Auto, false, ResponseFormat::Text, false);
        assert!(accepts(&single, CALL) && !single.allows(format!("{CALL}\n<tool_call>").as_bytes()));
        assert!(accepts(&single, &format!("{CALL}\n")) && !single.allows(format!("{CALL}\nMore.").as_bytes()));
        let none =
            ReplyConstraint::new(ReplySpec::new(&tools(), &ToolChoice::None, true, &ResponseFormat::Text, false, vec![]).unwrap().unwrap());
        assert!(accepts(&none, "<tool_ca") && !none.allows(b"<tool_call>"));
    }

    #[test]
    fn required_and_named_calls() {
        let c = constraint(ToolChoice::Required, true, ResponseFormat::Text, false);
        assert!(!c.can_end() && !c.allows(b"Sure") && c.allows(b"\n<tool"));
        assert!(accepts(&c, &format!("{CALL}\n{CALL}")));
        assert!(!c.allows(format!("{CALL}\nDone").as_bytes()));
        let spec =
            ReplySpec::new(&tools(), &ToolChoice::Function("now".into()), true, &ResponseFormat::Text, false, vec![]).unwrap().unwrap();
        assert_eq!(spec.prefill(), "<tool_call>\n{\"name\": \"now\", \"arguments\": ");
        let mut named = ReplyConstraint::new(spec);
        named.advance(b"<tool_call>\n{\"name\": \"now\", \"arguments\": ");
        assert!(named.allows(b"{}}\n</tool_call>") && !named.allows(b"[]"));
        assert_eq!(named.completion().unwrap(), b"{}}\n</tool_call>");
        // With reasoning the tag is not pre-filled but forced after it.
        let think = constraint(ToolChoice::Required, true, ResponseFormat::Text, true);
        assert!(think.allows(b"I should call it.</think>\n\n<tool_call>") && !think.allows(b"x</think>\n\nNo."));
        assert_eq!(
            String::from_utf8(think.completion().unwrap()).unwrap(),
            "</think><tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"\"}}\n</tool_call>"
        );
    }

    #[test]
    fn json_replies() {
        let c = constraint(ToolChoice::None, true, ResponseFormat::Json { schema: None }, false);
        assert!(accepts(&c, " {\"a\": [1, 2]}\n") && !c.allows(b"Here") && !c.allows(b"[1]"));
        assert!(accepts(&c, "{} \n") && !c.allows(b"{} x"));
        let mut open = c.clone();
        open.advance(b"{\"a\": \"x");
        assert_eq!(open.completion().unwrap(), b"\"}");
        let schema = json!({ "type": "object", "properties": { "n": { "type": "integer" } }, "required": ["n"] });
        let typed = constraint(ToolChoice::None, true, ResponseFormat::Json { schema: Some(schema) }, true);
        assert!(accepts(&typed, "Thinking.</think>\n{\"n\": 3}") && !typed.allows(b"</think>{\"n\": \"3\""));
        // JSON or a tool call.
        let either = constraint(ToolChoice::Auto, true, ResponseFormat::Json { schema: None }, false);
        assert!(accepts(&either, CALL) && accepts(&either, "{}"));
    }

    fn parse(text: &str, reasoning: bool) -> ParsedReply {
        let splitter = if reasoning { ReasoningSplitter::opened() } else { ReasoningSplitter::new(false) };
        ParsedReply::parse(ReplyParser::new(splitter, true), text)
    }

    fn calls(reply: &ParsedReply) -> Vec<(&str, &str)> {
        reply.calls.iter().map(|(_, n, a)| (n.as_str(), a.as_str())).collect()
    }

    #[test]
    fn parses_calls_out_of_replies() {
        let r = parse(&format!("Let me check.\n{CALL}\n<tool_call>\n{{\"name\": \"now\", \"arguments\": {{}}}}\n</tool_call>"), false);
        assert_eq!(r.content, "Let me check.");
        assert_eq!(calls(&r), [("get_weather", r#"{"city": "Paris"}"#), ("now", "{}")]);
        assert!(r.calls.iter().all(|(id, _, _)| id.starts_with("call_") && id.len() == 29));
        assert_ne!(r.calls[0].0, r.calls[1].0);

        // Reasoning first; no closing tag at the end; compact JSON without whitespace.
        let r = parse("Weather needed.\n</think>\n\n<tool_call>{\"name\":\"now\",\"arguments\":{\"a\":{\"b\":1}}}", true);
        assert_eq!((r.reasoning.as_str(), r.content.as_str()), ("Weather needed.", ""));
        assert_eq!(calls(&r), [("now", r#"{"a":{"b":1}}"#)]);

        // Other key orders and string arguments are parsed as a whole.
        let r = parse("<tool_call>{\"arguments\": {\"x\": 1.0}, \"name\": \"f\"}</tool_call> after", false);
        assert_eq!((calls(&r), r.content.as_str()), (vec![("f", r#"{"x": 1.0}"#)], "after"));
        let r = parse("<tool_call>{\"name\": \"f\", \"arguments\": \"{\\\"x\\\":1}\"}</tool_call>", false);
        assert_eq!(calls(&r), [("f", r#"{"x":1}"#)]);
        // What is not a call stays text.
        let r = parse("a <tool_call>oops</tool_call> b", false);
        assert_eq!((r.content.as_str(), r.calls.len()), ("a<tool_call>oops</tool_call>b", 0));
        let r = parse("  plain text\n", false);
        assert_eq!((r.content.as_str(), r.calls.len()), ("  plain text\n", 0));
    }

    #[test]
    fn streaming_matches_whole_parse() {
        let texts = [
            format!("Checking now.\n\n{CALL}\n{CALL}\n"),
            "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": {\"b\": [1, 2]} , \"c\": \"}\"} }\n</tool_call>".to_string(),
            "Ok </tool <tool_call x".to_string(),
            "<tool_call>{\"name\": \"é\", \"arguments\": {\"t\": \"ü\"}}".to_string(),
        ];
        for text in &texts {
            let whole = parse(text, false);
            for step in 1..=7 {
                let mut parser = ReplyParser::new(ReasoningSplitter::new(false), true);
                let chars: Vec<char> = text.chars().collect();
                let mut events: Vec<ReplyEvent> = chars.chunks(step).flat_map(|c| parser.push(&c.iter().collect::<String>())).collect();
                events.extend(parser.finish());
                assert!(!events.iter().any(|e| matches!(e, ReplyEvent::Text(t) if t.contains('<') && t.contains("tool_call>"))));
                let mut streamed = ParsedReply::default();
                for e in events {
                    match e {
                        ReplyEvent::Reasoning(r) => streamed.reasoning.push_str(&r),
                        ReplyEvent::Text(t) => streamed.content.push_str(&t),
                        ReplyEvent::CallStart { id, name, index } => {
                            assert_eq!(index, streamed.calls.len());
                            streamed.calls.push((id, name, String::new()));
                        }
                        ReplyEvent::CallArguments { index, text } => streamed.calls[index].2.push_str(&text),
                    }
                }
                assert_eq!((&streamed.content, calls(&streamed)), (&whole.content, calls(&whole)), "{text:?} in pieces of {step}");
            }
        }
    }
}
