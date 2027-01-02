//! [`ReplyParser`]: streaming split of a reply into reasoning, visible text
//! and tool calls, and [`ParsedReply`] for whole replies.

use std::ops::Range;
use std::sync::Arc;

use rand::distributions::Alphanumeric;
use rand::Rng;
use serde::de::IgnoredAny;

use super::super::chat::{partial_suffix, THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN};
use super::super::json::Json;
use super::super::{ReasoningSplitter, ReplyParts};
use super::calls::CallGrammar;
use super::xml::{Read, XmlCalls, XmlReader};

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
pub(super) fn call_id() -> String {
    random_id("call")
}

/// A fresh OpenAI-style id of a thing whose ids start with `prefix`.
pub(crate) fn random_id(prefix: &str) -> String {
    let suffix: String = rand::thread_rng().sample_iter(&Alphanumeric).take(24).map(char::from).collect();
    format!("{prefix}_{suffix}")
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

/// Where a call ends.
enum CallEnd {
    /// At its closing tag, which starts here.
    Closed(usize),
    /// Not yet. Its text goes up to here at least.
    Open(usize),
    /// At the closing tag that starts here, unless that turns out to be in a
    /// string of its JSON.
    Unsure(usize),
}

/// Whether the JSON text `body` may only lack its end. A number at its end
/// is left out: serde_json takes one cut off (`-`, `1.`, `1e`) for an error.
fn is_cut_off(body: &str) -> bool {
    let body = body.trim_end_matches(|c: char| c.is_ascii_digit() || "+-.eE".contains(c));
    serde_json::from_str::<IgnoredAny>(body).is_err_and(|e| e.is_eof())
}

/// Where the call ends whose text after the opening tag is `body`: at the
/// first closing tag after its JSON object, or at the first one of all if it
/// is not an object.
fn call_end(body: &str) -> CallEnd {
    let Some(first) = body.find(TOOL_CALL_CLOSE) else {
        return CallEnd::Open(body.len() - partial_suffix(body, TOOL_CALL_CLOSE));
    };
    if !body.trim_start().starts_with('{') {
        return CallEnd::Closed(first);
    }
    let mut values = serde_json::Deserializer::from_str(body).into_iter::<IgnoredAny>();
    match values.next() {
        Some(Ok(_)) => {
            let end = values.byte_offset();
            match body[end..].find(TOOL_CALL_CLOSE) {
                Some(tag) => CallEnd::Closed(end + tag),
                None => CallEnd::Open(body.len() - partial_suffix(&body[end..], TOOL_CALL_CLOSE)),
            }
        }
        Some(Err(_)) if is_cut_off(body) => CallEnd::Unsure(first),
        _ => CallEnd::Closed(first),
    }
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
    /// Calls are written as XML; the one being read.
    xml: Option<Arc<XmlCalls>>,
    xml_call: Option<XmlReader>,
    calls: usize,
    /// Drop leading whitespace (after a call).
    trim_start: bool,
}

impl ToolCallSplitter {
    fn push(&mut self, piece: &str, out: &mut Vec<ReplyEvent>) {
        self.pending.push_str(piece);
        loop {
            if let Some(call) = &mut self.xml_call {
                self.pending = match call.read(&std::mem::take(&mut self.pending), out) {
                    Read::More => return,
                    Read::Closed(rest) => rest,
                    Read::NoCall { body, rest } => {
                        self.calls -= 1;
                        push_text(out, &format!("{TOOL_CALL_OPEN}{body}{TOOL_CALL_CLOSE}"));
                        rest
                    }
                };
                self.xml_call = None;
                self.trim_start = true;
            }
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
                    match &self.xml {
                        Some(xml) => self.xml_call = Some(XmlReader::new(xml.clone(), self.calls)),
                        None => self.call = Some(OpenCall { index: self.calls, args: None }),
                    }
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
            let safe = match call_end(&self.pending) {
                CallEnd::Closed(end) => {
                    self.close_call(end, out);
                    continue;
                }
                CallEnd::Open(safe) | CallEnd::Unsure(safe) => safe,
            };
            if call.args.is_none() {
                if let Some((name, start)) = call_head(&self.pending) {
                    out.push(ReplyEvent::CallStart { index: call.index, id: call_id(), name });
                    call.args = Some((start, start));
                }
            }
            if let Some((start, sent)) = &mut call.args {
                let end = arguments_end(&self.pending[..safe], *start);
                if end > *sent {
                    out.push(ReplyEvent::CallArguments { index: call.index, text: self.pending[*sent..end].to_string() });
                    *sent = end;
                }
            }
            return;
        }
    }

    /// End the open call at its closing tag, which starts at `end`.
    fn close_call(&mut self, end: usize, out: &mut Vec<ReplyEvent>) {
        if let Some(call) = self.call.take() {
            self.finish_call(&call, end, true, out);
        }
        self.pending.drain(..end + TOOL_CALL_CLOSE.len());
        self.trim_start = true;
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
        if let Some(call) = self.xml_call.take() {
            // Cut off before its name, it is dropped.
            self.calls -= usize::from(!call.named());
        }
        while self.call.is_some() {
            match call_end(&self.pending) {
                // Its JSON never ended: what follows the tag is another part of the reply.
                CallEnd::Closed(end) | CallEnd::Unsure(end) => {
                    self.close_call(end, out);
                    self.push("", out);
                }
                // A call that ended before its closing tag or within it.
                CallEnd::Open(end) => {
                    if let Some(call) = self.call.take() {
                        self.finish_call(&call, end, false, out);
                    }
                    self.pending.clear();
                    return;
                }
            }
        }
        // The start of a tag that the model did not (or could not) finish is markup too.
        let tag = partial_suffix(&self.pending, TOOL_CALL_OPEN);
        if tag > "<tool".len() {
            self.pending.truncate(self.pending.len() - tag);
            push_text(out, self.pending.trim_end());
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

    /// This parser for calls written as `calls` says (Hermes unless set).
    pub fn reading(mut self, calls: Option<&CallGrammar>) -> Self {
        if let (Some(tools), Some(CallGrammar::Xml(xml))) = (&mut self.tools, calls) {
            tools.xml = Some(xml.clone());
        }
        self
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

    /// A cursor finding the pieces of this parser's events in the reply,
    /// from its start (the parser was given no text yet).
    pub fn cursor(&self) -> ReplyCursor {
        let inside = match &self.reasoning {
            r if r.in_reasoning() => Block::Reasoning,
            r if r.enabled() => Block::Start,
            _ => Block::Text,
        };
        ReplyCursor { at: 0, inside, xml: self.tools.as_ref().and_then(|t| t.xml.clone()) }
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

/// The part of a reply that events of a [`ReplyParser`] come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Block {
    /// The start, which may open a reasoning block.
    Start,
    Reasoning,
    /// Text outside the reasoning and the calls.
    Text,
    Call,
}

/// Where the pieces of reasoning and text that a [`ReplyParser`] passes on
/// lie in the reply it parses, found one after another
/// ([`ReplyParser::cursor`]). The parser drops the tags around the
/// reasoning and the calls, and the cursor steps over them in turn, so
/// that a piece is never found inside a tag or a call that came before it.
#[derive(Debug, Clone)]
pub struct ReplyCursor {
    /// End of the text gone through.
    at: usize,
    inside: Block,
    /// Calls are written as XML.
    xml: Option<Arc<XmlCalls>>,
}

impl ReplyCursor {
    /// The byte range in `text`, the reply so far, of the piece of `event`
    /// (the event the parser passed on next): `None` for the events of a
    /// call, which may come from anywhere in it.
    pub fn locate(&mut self, text: &str, event: &ReplyEvent) -> Option<Range<usize>> {
        let (piece, block) = match event {
            ReplyEvent::Reasoning(piece) => (Some(piece), Block::Reasoning),
            ReplyEvent::Text(piece) => (Some(piece), Block::Text),
            ReplyEvent::CallStart { .. } => (None, Block::Call),
            ReplyEvent::CallArguments { .. } => return None,
        };
        self.enter(text, block);
        let piece = piece?;
        let found = self.at + text[self.at..].find(piece.as_str())?;
        self.at = found + piece.len();
        Some(found..self.at)
    }

    /// Step over the tags between the block gone through and the `next` one.
    fn enter(&mut self, text: &str, next: Block) {
        if self.inside == Block::Start {
            // Reasoning, even an empty one that passed on no event, opens with its tag.
            let opened = self.skip(text, |rest| rest.trim_start().strip_prefix(THINK_OPEN));
            self.inside = if opened { Block::Reasoning } else { Block::Text };
        }
        match (self.inside, next) {
            // The reasoning ends with its closing tag, unless a call ended it.
            (Block::Reasoning, Block::Text | Block::Call) => {
                self.skip(text, |rest| rest.trim_start().strip_prefix(THINK_CLOSE));
            }
            // A call ends with its closing tag.
            (Block::Call, _) => {
                let xml = self.xml.clone();
                self.skip(text, |rest| {
                    let (_, call) = rest.split_once(TOOL_CALL_OPEN)?;
                    // An argument may hold the closing tag.
                    if let Some(xml) = xml {
                        return xml.end_of_call(call).map(|end| &call[end..]);
                    }
                    match call_end(call) {
                        CallEnd::Closed(end) | CallEnd::Unsure(end) => Some(&call[end + TOOL_CALL_CLOSE.len()..]),
                        CallEnd::Open(_) => None,
                    }
                });
            }
            _ => {}
        }
        self.inside = next;
    }

    /// Move past the text that `after` finds a tag in the rest of `text`
    /// ends, returning whether it found one.
    fn skip(&mut self, text: &str, after: impl FnOnce(&str) -> Option<&str>) -> bool {
        let rest = after(&text[self.at..]);
        if let Some(rest) = rest {
            self.at = text.len() - rest.len();
        }
        rest.is_some()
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
        events.into_iter().for_each(|e| reply.add(e));
        reply
    }

    /// Add the next event of the reply.
    pub fn add(&mut self, event: ReplyEvent) {
        match event {
            ReplyEvent::Reasoning(r) => self.reasoning.push_str(&r),
            ReplyEvent::Text(t) => self.content.push_str(&t),
            ReplyEvent::CallStart { id, name, .. } => self.calls.push((id, name, String::new())),
            ReplyEvent::CallArguments { index, text } => self.calls[index].2.push_str(&text),
        }
    }
}
