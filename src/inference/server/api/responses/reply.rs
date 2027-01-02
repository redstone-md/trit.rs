//! The reply to a `/v1/responses` request: output items, and the events
//! that stream them.

use std::sync::{Arc, Mutex, PoisonError};

use serde_json::{json, Value};

use super::super::logprobs::SpelledToken;
use super::super::response::{Dialect, Finished};
use super::{Item, KeptResponses, ResponsesRequest};
use crate::inference::json::Json;
use crate::inference::tools::{random_id, CallGrammar, ReplyEvent, ReplyParser};
use crate::inference::ReasoningSplitter;

/// What an output item holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Message,
    Reasoning,
    /// Reasoning reported as its summary.
    Summary,
    Call,
}

/// How an item's only part of text is reported.
struct PartStyle {
    /// Type of the part, and the item's field that lists it.
    part: &'static str,
    list: &'static str,
    /// The field of events that says which part it is.
    index: &'static str,
    /// Names of the events of the part and of its text.
    part_event: &'static str,
    text_event: &'static str,
}

impl Kind {
    /// The style of its text (`None`: a call, which has arguments instead).
    fn style(self) -> Option<PartStyle> {
        let style = |part, list, index, part_event, text_event| Some(PartStyle { part, list, index, part_event, text_event });
        match self {
            Self::Message => style("output_text", "content", "content_index", "content_part", "output_text"),
            Self::Reasoning => style("reasoning_text", "content", "content_index", "content_part", "reasoning_text"),
            Self::Summary => style("summary_text", "summary", "summary_index", "reasoning_summary_part", "reasoning_summary_text"),
            Self::Call => None,
        }
    }

    /// A part of this kind with `text`.
    fn part(self, style: &PartStyle, text: &str) -> Value {
        let mut part = json!({ "type": style.part, "text": text });
        if self == Self::Message {
            (part["annotations"], part["logprobs"]) = (json!([]), json!([]));
        }
        part
    }
}

/// `/v1/responses`: `response` objects and the events that lead to them.
pub struct ResponsesDialect {
    /// The response so far.
    response: Value,
    output: Vec<Value>,
    /// The last item of `output` while it is written: its kind and text.
    open: Option<(Kind, String)>,
    /// White space that is part of a message only if text follows it.
    held: String,
    parser: ReplyParser,
    summary: bool,
    /// Number of the next event.
    sequence: u64,
    /// Where the response is kept, with the conversation before it.
    keep: Option<(Arc<Mutex<KeptResponses>>, Vec<Item>)>,
}

impl ResponsesDialect {
    /// The reply of `model`, `created` then, to `request`, whose reasoning
    /// `splitter` separates, with calls written as `calls` says if there are
    /// `tools`; `kept` gets it if the request says so.
    pub fn new(
        request: ResponsesRequest,
        (model, created): (&str, u64),
        splitter: ReasoningSplitter,
        tools: bool,
        calls: Option<&CallGrammar>,
        kept: &Arc<Mutex<KeptResponses>>,
    ) -> Self {
        let mut response = request.echo;
        let own = json!({
            "id": random_id("resp"), "object": "response", "created_at": created, "model": model, "status": "in_progress",
            "error": null, "incomplete_details": null, "output": [], "usage": null,
        });
        own.as_object().into_iter().flatten().for_each(|(key, value)| response[key] = value.clone());
        Self {
            response,
            output: Vec::new(),
            open: None,
            held: String::new(),
            parser: ReplyParser::new(splitter, tools).reading(calls),
            summary: request.summary,
            sequence: 0,
            keep: request.store.then(|| (Arc::clone(kept), request.items)),
        }
    }

    /// The next event, `response.<name>` with `fields`.
    fn event(&mut self, name: &str, mut fields: Value) -> Value {
        fields["type"] = format!("response.{name}").into();
        fields["sequence_number"] = self.sequence.into();
        self.sequence += 1;
        fields
    }

    /// An event about the last output item.
    fn item_event(&mut self, name: &str, mut fields: Value) -> Value {
        let last = self.output.len() - 1;
        (fields["item_id"], fields["output_index"]) = (self.output[last]["id"].clone(), last.into());
        self.event(name, fields)
    }

    /// The event that the last output item was `added` or is `done`.
    fn whole_item(&mut self, what: &str) -> Value {
        let last = self.output.len() - 1;
        let fields = json!({ "output_index": last, "item": self.output[last] });
        self.event(&format!("output_item.{what}"), fields)
    }

    /// Start an item of `kind`, ending the one before.
    fn start(&mut self, kind: Kind, item: Value, out: &mut Vec<Value>) {
        self.end("completed", out);
        self.output.push(item);
        self.open = Some((kind, String::new()));
        out.push(self.whole_item("added"));
        if let Some(style) = kind.style() {
            let fields = json!({ style.index: 0, "part": kind.part(&style, "") });
            out.push(self.item_event(&format!("{}.added", style.part_event), fields));
        }
    }

    /// End the item being written, if any, with `status`.
    fn end(&mut self, status: &str, out: &mut Vec<Value>) {
        self.held.clear();
        let Some((kind, text)) = self.open.take() else { return };
        let Some(item) = self.output.last_mut() else { return };
        item["status"] = status.into();
        if let Some(style) = kind.style() {
            let part = kind.part(&style, &text);
            item[style.list] = json!([part]);
            let mut done = json!({ style.index: 0, "text": text });
            if kind == Kind::Message {
                done["logprobs"] = json!([]);
            }
            out.push(self.item_event(&format!("{}.done", style.text_event), done));
            out.push(self.item_event(&format!("{}.done", style.part_event), json!({ style.index: 0, "part": part })));
        } else {
            item["arguments"] = text.as_str().into();
            let name = item["name"].clone();
            out.push(self.item_event("function_call_arguments.done", json!({ "name": name, "arguments": text })));
        }
        out.push(self.whole_item("done"));
    }

    /// Add `piece` to the item being written.
    fn grow(&mut self, piece: &str, out: &mut Vec<Value>) {
        let Some((kind, text)) = &mut self.open else { return };
        text.push_str(piece);
        let (name, mut fields) = match kind.style() {
            Some(style) => (format!("{}.delta", style.text_event), json!({ style.index: 0 })),
            None => ("function_call_arguments.delta".to_string(), json!({})),
        };
        if *kind == Kind::Message {
            fields["logprobs"] = json!([]);
        }
        fields["delta"] = piece.into();
        out.push(self.item_event(&name, fields));
    }

    fn is_open(&self, kind: Kind) -> bool {
        self.open.as_ref().is_some_and(|(open, _)| *open == kind)
    }

    /// The events for those of the parser.
    fn report(&mut self, events: Vec<ReplyEvent>) -> Vec<Value> {
        let mut out = Vec::new();
        for event in events {
            match event {
                ReplyEvent::Reasoning(piece) => {
                    let kind = if self.summary { Kind::Summary } else { Kind::Reasoning };
                    if !self.is_open(kind) {
                        let item = json!({ "id": random_id("rs"), "type": "reasoning", "status": "in_progress", "summary": [] });
                        self.start(kind, item, &mut out);
                    }
                    self.grow(&piece, &mut out);
                }
                ReplyEvent::Text(piece) if self.is_open(Kind::Message) => self.grow(&piece, &mut out),
                ReplyEvent::Text(piece) => {
                    self.held.push_str(&piece);
                    if !self.held.trim().is_empty() {
                        let text = std::mem::take(&mut self.held);
                        let item = json!({
                            "id": random_id("msg"), "type": "message", "status": "in_progress", "role": "assistant", "content": [],
                        });
                        self.start(Kind::Message, item, &mut out);
                        self.grow(&text, &mut out);
                    }
                }
                ReplyEvent::CallStart { id, name, .. } => {
                    let item = json!({
                        "id": random_id("fc"), "type": "function_call", "status": "in_progress",
                        "call_id": id, "name": name, "arguments": "",
                    });
                    self.start(Kind::Call, item, &mut out);
                }
                ReplyEvent::CallArguments { text, .. } => self.grow(&text, &mut out),
            }
        }
        out
    }

    /// End the response, and keep it if asked to; returns its status.
    fn complete(&mut self, done: &Finished, out: &mut Vec<Value>) -> &'static str {
        let cut = done.finish == "length";
        let status = if cut { "incomplete" } else { "completed" };
        self.end(status, out);
        if cut {
            self.response["incomplete_details"] = json!({ "reason": "max_output_tokens" });
        }
        self.response["status"] = status.into();
        self.response["usage"] = json!({
            "input_tokens": done.prompt_tokens,
            "input_tokens_details": { "cached_tokens": done.cached_tokens },
            "output_tokens": done.completion_tokens,
            "output_tokens_details": { "reasoning_tokens": 0 },
            "total_tokens": done.prompt_tokens + done.completion_tokens,
        });
        self.response["timings"] = done.timings();
        if let Some((kept, mut items)) = self.keep.take() {
            items.extend(self.output.iter().map(|item| Arc::new(Json::from_value(item))));
            let id = self.response["id"].as_str().unwrap_or_default().to_string();
            kept.lock().unwrap_or_else(PoisonError::into_inner).keep(id, items);
        }
        self.response["output"] = std::mem::take(&mut self.output).into();
        status
    }
}

impl Dialect for ResponsesDialect {
    fn head(&mut self) -> Vec<Value> {
        ["created", "in_progress"].map(|name| self.event(name, json!({ "response": self.response }))).into()
    }

    fn delta(&mut self, piece: &str, _tokens: Option<&[SpelledToken]>) -> Vec<Value> {
        let events = self.parser.push(piece);
        self.report(events)
    }

    fn finish(&mut self, done: &Finished) -> Vec<Value> {
        let events = self.parser.finish();
        let mut out = self.report(events);
        let status = self.complete(done, &mut out);
        out.push(self.event(status, json!({ "response": self.response })));
        out
    }

    fn choice(&mut self, done: &Finished) -> Value {
        self.delta(&done.text, None);
        self.finish(done);
        self.response.clone()
    }

    /// The response has no choices: it is that of the only one.
    fn respond(&self, choices: Vec<Value>, _total: &Finished) -> Value {
        choices.into_iter().next().unwrap_or(Value::Null)
    }

    fn done_marker(&self) -> bool {
        false
    }

    fn named_events(&self) -> bool {
        true
    }

    fn failed(&mut self, body: Value) -> Value {
        let error = &body["error"];
        let mut event = self.event("failed", json!({ "code": error["code"], "message": error["message"], "param": null }));
        event["type"] = "error".into();
        event
    }
}
