//! [`ReplyParser`]: streaming split of a reply into reasoning, visible text
//! and tool calls, and [`ParsedReply`] for whole replies.

use rand::distributions::Alphanumeric;
use rand::Rng;

use super::super::chat::{partial_suffix, TOOL_CALL_CLOSE, TOOL_CALL_OPEN};
use super::super::json::Json;
use super::super::{ReasoningSplitter, ReplyParts};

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
                self.finish_call(&call, end, true, out);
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

    /// Pass on the rest of `call`, whose JSON text is `pending[..end]`, and
    /// which ended with its closing tag if `closed`.
    fn finish_call(&mut self, call: &OpenCall, end: usize, closed: bool, out: &mut Vec<ReplyEvent>) {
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
                // Not a call after all: show a complete block as the text it
                // is, but drop the start of a call that was cut off (by the
                // token limit) rather than show markup the model never closed.
                self.calls -= 1;
                if closed {
                    push_text(out, &format!("{TOOL_CALL_OPEN}{body}{TOOL_CALL_CLOSE}"));
                }
            }
        }
    }

    fn finish(&mut self, out: &mut Vec<ReplyEvent>) {
        if let Some(call) = self.call.take() {
            // A call cut off before its closing tag (or the model omitted it).
            let end = self.pending.len();
            self.finish_call(&call, end, false, out);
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
    /// `tools`: take out tool calls (also a call that ends the reasoning
    /// without `</think>`).
    pub fn new(reasoning: ReasoningSplitter, tools: bool) -> Self {
        let reasoning = if tools { reasoning.ending_at_calls() } else { reasoning };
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
