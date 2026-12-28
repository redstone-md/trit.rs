//! The value of a parameter, read as JSON and as the text of a string, and
//! the tags of parameters inside it.

use std::sync::Arc;

use super::super::super::grammar::{is_ws, JsonMachine, NodeId, Schema, Work};
use crate::Result;

/// The first bytes of JSON values other than strings.
const STARTS: &[u8] = b"{[-0123456789tfn";

/// What a value is by one schema: JSON that is not a string, or the string
/// that its text spells, for as long as each is possible.
#[derive(Debug, Clone)]
pub(super) struct Reading {
    pub(super) json: Option<JsonMachine>,
    /// Fed the string as JSON writes it, after the opening quote.
    pub(super) text: Option<JsonMachine>,
    /// No byte but whitespace was read.
    blank: bool,
    /// The string is one that the schema names, not one with any text (or, for
    /// one with alternatives, may be).
    named: bool,
}

impl Reading {
    pub(super) fn new(schema: &Arc<Schema>, node: NodeId) -> Self {
        let json = JsonMachine::at(schema.clone(), node);
        let mut text = json.clone();
        let text = text.feed(b"\"").then_some(text);
        let json = STARTS.iter().any(|&b| json.accepts(&[b])).then_some(json);
        Self { json, text, blank: true, named: schema.leaves(&node).iter().any(|&leaf| schema.named(leaf).is_some()) }
    }

    /// Have completions fill strings as `schema` says, the one read by.
    pub(super) fn fill_from(&mut self, schema: &Arc<Schema>) {
        self.json.iter_mut().chain(&mut self.text).for_each(|m| m.fill_from(schema));
    }

    /// Without the reading as a string.
    pub(super) fn json_only(&self) -> Self {
        Self { json: self.json.clone(), text: None, ..*self }
    }

    /// Rule out a string with any text; whether something is left.
    pub(super) fn end_text(&mut self) -> bool {
        self.text = self.text.take().filter(|_| self.named);
        self.json.is_some() || self.text.is_some()
    }

    /// Whether the value with the rest `bytes` is JSON (`Some(true)`), or else
    /// a string, if that is not too much work.
    pub(super) fn whole_within(&self, work: &mut Work, bytes: &[u8]) -> Result<Option<bool>> {
        let mut value = self.clone();
        work.spend(1)?;
        for (at, &b) in bytes.iter().enumerate() {
            work.spend(value.cost(at))?;
            if !value.feed(b) {
                return Ok(None);
            }
        }
        Ok(value.read())
    }

    /// What was read, if it is a value.
    fn read(&self) -> Option<bool> {
        self.is_json().then_some(true).or_else(|| self.is_text().then_some(false))
    }

    /// Steps that reading the byte `at` takes: those of every way of reading
    /// the value. They look at what was read, most of all at the keys of objects.
    pub(super) fn cost(&self, at: usize) -> usize {
        let steps = |machine: &Option<JsonMachine>, free: usize| machine.as_ref().map_or(0, JsonMachine::ways) * (1 + at / free);
        steps(&self.json, 64) + steps(&self.text, 1024)
    }

    /// Read a byte of the value; whether it may still be one.
    pub(super) fn feed(&mut self, b: u8) -> bool {
        // A quoted string is the text with its quotes.
        let quoted = self.blank && b == b'"';
        self.json = self.json.take().filter(|_| !quoted).and_then(|mut m| m.feed(&[b]).then_some(m));
        self.text = self.text.take().and_then(|mut m| m.feed(&escaped(b)).then_some(m));
        self.blank &= is_ws(b);
        self.json.is_some() || self.text.is_some()
    }

    pub(super) fn is_json(&self) -> bool {
        self.json.as_ref().is_some_and(JsonMachine::is_complete)
    }

    pub(super) fn is_text(&self) -> bool {
        self.text.as_ref().is_some_and(|m| m.accepts(b"\""))
    }

    /// The shortest text that completes the value, and whether that makes the
    /// value JSON.
    pub(super) fn shortest(&self) -> Option<(Vec<u8>, bool)> {
        let sizes = [true, false].into_iter().filter_map(|json| Some((self.size(json)?, json)));
        let (_, json) = sizes.min_by_key(|(size, _)| *size)?;
        Some((self.rest(json), json))
    }

    /// Bytes of the shortest text that completes the value as `json`, or else
    /// as a string, if one does. It is asked for at every token, of every
    /// reading: only the texts of an `enum` are looked at.
    pub(super) fn size(&self, json: bool) -> Option<usize> {
        match json {
            true => self.json_start().map(|(size, _)| size),
            false if self.named => self.text.as_ref().map(|m| unescaped(&m.completion()).len()),
            // (But for the quote. What it is filled with needs no escape.)
            false => self.text.as_ref().map(|m| m.completion_size() - 1),
        }
    }

    /// The text of [`Reading::size`] bytes.
    pub(super) fn rest(&self, json: bool) -> Vec<u8> {
        let Some(mut machine) = (if json { &self.json } else { &self.text }).clone() else { return Vec::new() };
        if !json {
            return unescaped(&machine.completion());
        }
        let start = self.json_start().and_then(|(_, start)| start);
        start.iter().for_each(|&b| _ = machine.feed(&[b]));
        start.into_iter().chain(machine.completion()).collect()
    }

    /// Bytes of the shortest rest of the JSON, and the first of them before
    /// the value: the shortest one of all may be a string, which would be text.
    fn json_start(&self) -> Option<(usize, Option<u8>)> {
        let json = self.json.as_ref()?;
        if !self.blank {
            return Some((json.completion_size(), None));
        }
        let after = |&b: &u8| {
            let mut json = json.clone();
            json.feed(&[b]).then(|| (1 + json.completion_size(), Some(b)))
        };
        STARTS.iter().filter_map(after).min_by_key(|(size, _)| *size)
    }
}

/// Tells the closing tags of the parameters that a value itself opens, as an
/// XML file or an example of a call does (`<parameter=a>`, `<parameter
/// name="a">`), from others.
#[derive(Debug, Clone, Default)]
pub(super) struct Nesting {
    /// Tags open.
    depth: usize,
    /// The first bytes of the tag being read, if it may be one of these...
    read: Vec<u8>,
    /// ...and the last one.
    last: u8,
}

impl Nesting {
    /// Whether the next closing tag of a parameter is that of one opened.
    pub(super) fn is_open(&self) -> bool {
        self.depth > 0
    }

    const OPEN: &'static [u8] = b"<parameter";
    const CLOSE: &'static [u8] = b"</parameter";

    /// Read a byte of the value; whether it ends the closing tag of a
    /// parameter that the value opened.
    pub(super) fn feed(&mut self, b: u8) -> bool {
        let last = std::mem::replace(&mut self.last, b);
        if b == b'<' {
            self.read = vec![b];
        } else if b == b'>' {
            let read = std::mem::take(&mut self.read);
            if read == Self::CLOSE {
                let nested = self.is_open();
                self.depth -= usize::from(nested);
                return nested;
            }
            self.depth += usize::from(read.starts_with(Self::OPEN) && last != b'/');
        } else if (1..=Self::CLOSE.len()).contains(&self.read.len()) {
            self.read.push(b);
            let opens = match self.read.strip_prefix(Self::OPEN) {
                Some(rest) => rest.first().is_none_or(|&b| b == b'=' || is_ws(b)),
                None => Self::OPEN.starts_with(&self.read),
            };
            if !opens && !Self::CLOSE.starts_with(&self.read) {
                self.read.clear();
            }
        }
        false
    }
}

/// A byte of a string as JSON writes it.
fn escaped(b: u8) -> Vec<u8> {
    match b {
        b'"' | b'\\' | 0..=0x1F => {
            let quoted = serde_json::to_vec(&char::from(b).to_string()).unwrap_or_default();
            quoted[1..quoted.len() - 1].to_vec()
        }
        _ => vec![b],
    }
}

/// The bytes that `rest` stands for: the end of a JSON string, with its
/// closing quote, from between two of its characters or inside one.
fn unescaped(rest: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rest.len());
    // All but the closing quote.
    let mut rest = &rest[..rest.len().saturating_sub(1)];
    while let Some(at) = rest.iter().position(|&b| b == b'\\') {
        out.extend(&rest[..at]);
        // An escape stands for one ASCII character.
        let size = if rest.get(at + 1) == Some(&b'u') { 6 } else { 2 };
        let (escape, after) = rest[at..].split_at(size.min(rest.len() - at));
        match serde_json::from_slice::<String>(&[b"\"", escape, b"\""].concat()) {
            Ok(text) => out.extend(text.bytes()),
            _ => out.extend(escape),
        }
        rest = after;
    }
    out.extend(rest);
    out
}
