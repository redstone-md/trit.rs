//! [`XmlReader`]: streaming conversion of a call to its name and JSON arguments.

use std::sync::Arc;

use super::super::super::chat::TOOL_CALL_CLOSE;
use super::super::parser::{call_id, ReplyEvent};
use super::machine::{End, Step, XmlMachine};
use super::XmlCalls;

/// The value being read.
#[derive(Debug, Clone)]
struct Value {
    /// The text after the tag, with the line break before the value.
    text: String,
    /// How much of it was passed on.
    sent: usize,
    /// The quote that opens a string was.
    quoted: bool,
}

impl Value {
    fn new() -> Self {
        Self { text: String::new(), sent: 1, quoted: false }
    }
}

/// Reads a call from the text after `<tool_call>`, passing its arguments on
/// as the members of a JSON object as they arrive. A value whose text could
/// still be JSON or a string is passed on once it ended.
#[derive(Debug, Clone)]
pub(in crate::inference::tools) struct XmlReader {
    index: usize,
    machine: XmlMachine,
    /// All text of the call.
    body: String,
    /// The part of it that is the call, once that ended (or went wrong).
    call: Option<usize>,
    named: bool,
    /// Arguments given.
    args: usize,
    value: Value,
}

/// What a piece of text did.
pub(in crate::inference::tools) enum Read {
    /// The call goes on.
    More,
    /// Its closing tag was read; the text after it.
    Closed(String),
    /// It was closed, but is no call (this text).
    NoCall { body: String, rest: String },
}

impl XmlReader {
    /// Reader of the call `index` of the reply.
    pub(in crate::inference::tools) fn new(calls: Arc<XmlCalls>, index: usize) -> Self {
        Self { index, machine: XmlMachine::new(calls), body: String::new(), call: None, named: false, args: 0, value: Value::new() }
    }

    /// Whether the call was reported.
    pub(in crate::inference::tools) fn named(&self) -> bool {
        self.named
    }

    pub(in crate::inference::tools) fn read(&mut self, piece: &str, out: &mut Vec<ReplyEvent>) -> Read {
        let start = self.body.len();
        self.body.push_str(piece);
        let mut arguments = String::new();
        for (at, c) in piece.char_indices() {
            if self.call.is_some() {
                break;
            }
            if !self.read_char(c, &mut arguments, out) || self.machine.is_complete() {
                // A text that is no valid call (only without the
                // constraint) goes up to the closing tag all the same.
                self.call = Some(if self.machine.is_complete() { start + at + c.len_utf8() } else { 0 });
            }
        }
        arguments.push_str(&self.certain());
        if !arguments.is_empty() {
            out.push(ReplyEvent::CallArguments { index: self.index, text: arguments });
        }
        let close = self.call.and_then(|from| self.body[from..].find(TOOL_CALL_CLOSE).map(|at| from + at));
        let Some(close) = close else { return Read::More };
        let rest = self.body.split_off(close + TOOL_CALL_CLOSE.len());
        self.body.truncate(close);
        if self.named {
            Read::Closed(rest)
        } else {
            Read::NoCall { body: std::mem::take(&mut self.body), rest }
        }
    }

    /// Read a character, adding what it completes to `arguments`; whether it fits.
    fn read_char(&mut self, c: char, arguments: &mut String, out: &mut Vec<ReplyEvent>) -> bool {
        self.value.text.push(c);
        for &b in c.encode_utf8(&mut [0; 4]).as_bytes() {
            let Some(step) = self.machine.step(b) else { return false };
            if let Step::Tagged(_, Some(end)) | Step::Done(Some(end)) = step {
                arguments.push_str(&self.pass(end));
                if !end.json {
                    arguments.push('"');
                }
            }
            match step {
                Step::Inside => {}
                Step::Named => {
                    self.named = true;
                    out.push(ReplyEvent::CallStart { index: self.index, id: call_id(), name: self.machine.function_name().into() });
                    arguments.push('{');
                }
                Step::Tagged(param, _) => {
                    let separator = if self.args > 0 { ", " } else { "" };
                    arguments.push_str(&format!("{separator}{}: ", serde_json::json!(self.machine.param_name(param))));
                    self.args += 1;
                    self.value = Value::new();
                }
                Step::Done(_) => arguments.push('}'),
            }
        }
        true
    }

    /// What may be passed on of a value that goes on.
    fn certain(&mut self) -> String {
        let so_far = self.machine.value_so_far().filter(|_| self.call.is_none());
        so_far.map(|end| self.pass(end)).unwrap_or_default()
    }

    /// The value from where it was passed on up to `end`, as JSON.
    fn pass(&mut self, end: End) -> String {
        let Value { text, sent, quoted } = &mut self.value;
        // (An empty value may end with the line break before it.)
        let to = text.len().saturating_sub(end.since).max(*sent);
        let piece = text.get(std::mem::replace(sent, to)..to).unwrap_or_default();
        if end.json {
            return piece.to_string();
        }
        let string = serde_json::json!(piece).to_string();
        let open = if std::mem::replace(quoted, true) { "" } else { "\"" };
        format!("{open}{}", &string[1..string.len() - 1])
    }
}

impl XmlCalls {
    /// Where the call that `body` starts with ends, its closing tag included.
    pub(in crate::inference::tools) fn end_of_call(self: &Arc<Self>, body: &str) -> Option<usize> {
        match XmlReader::new(self.clone(), 0).read(body, &mut Vec::new()) {
            Read::More => None,
            Read::Closed(rest) | Read::NoCall { rest, .. } => Some(body.len() - rest.len()),
        }
    }
}
