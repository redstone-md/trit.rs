//! The text inside `<tool_call>` in each [`CallFormat`].

use std::sync::Arc;

use super::super::chat::{CallFormat, TOOL_CALL_CLOSE, TOOL_CALL_OPEN};
use super::super::grammar::{JsonMachine, Schema};
use super::super::json::Json;
use super::xml::{XmlCalls, XmlMachine};
use super::Tool;
use crate::Result;

/// The calls a reply may make, as the model writes them.
#[derive(Debug, Clone)]
pub enum CallGrammar {
    /// The JSON object of a Hermes call.
    Hermes(Arc<Schema>),
    Xml(Arc<XmlCalls>),
}

impl CallGrammar {
    /// Calls of `tools` in a reply that ends at any of `stops`; fails for
    /// invalid parameter schemas and what the format cannot spell.
    pub fn new(format: CallFormat, tools: &[&Tool], stops: &[String]) -> Result<Self> {
        let tools = tools.iter().map(|t| (t.name.as_str(), &t.parameters));
        Ok(match format {
            CallFormat::Hermes => Self::Hermes(Arc::new(Schema::tool_calls(tools)?)),
            CallFormat::QwenXml => Self::Xml(Arc::new(XmlCalls::new(tools, stops)?)),
        })
    }

    /// The start of a call, of the function `name` if only that is allowed.
    pub(super) fn opening(&self, name: Option<&str>) -> String {
        let head = match (self, name) {
            (_, None) => String::new(),
            (Self::Hermes(_), Some(name)) => format!("{{\"name\": {}, \"arguments\": ", Json::String(name.into()).python()),
            (Self::Xml(_), Some(name)) => format!("<function={name}>\n"),
        };
        format!("{TOOL_CALL_OPEN}\n{head}")
    }

    /// Have completions fill strings with `filler`.
    pub(super) fn fill_with(&mut self, filler: u8) {
        match self {
            Self::Hermes(schema) => Schema::fill_with(schema, filler),
            Self::Xml(calls) => XmlCalls::fill_with(calls, filler),
        }
    }

    /// The validator of what follows `<tool_call>`.
    pub(super) fn machine(&self) -> CallMachine {
        match self {
            Self::Hermes(schema) => CallMachine::Json(JsonMachine::new(schema.clone())),
            Self::Xml(calls) => CallMachine::Xml(XmlMachine::new(calls.clone())),
        }
    }
}

/// Validator of the text of one call.
#[derive(Debug, Clone)]
pub(super) enum CallMachine {
    Json(JsonMachine),
    Xml(XmlMachine),
}

impl CallMachine {
    /// Have completions fill strings as `calls` says, the grammar of this call.
    pub(super) fn fill_from(&mut self, calls: &CallGrammar) {
        match (self, calls) {
            (Self::Json(m), CallGrammar::Hermes(schema)) => m.fill_from(schema),
            (Self::Xml(m), CallGrammar::Xml(calls)) => m.fill_from(calls),
            _ => unreachable!("the machine of another grammar"),
        }
    }

    /// Read `bytes` if they may come next; a complete call stays as it is if not.
    pub(super) fn feed(&mut self, bytes: &[u8]) -> bool {
        match self {
            Self::Json(m) => m.feed(bytes),
            Self::Xml(m) => bytes.iter().all(|&b| m.step(b).is_some()),
        }
    }

    pub(super) fn is_complete(&self) -> bool {
        match self {
            Self::Json(m) => m.is_complete(),
            Self::Xml(m) => m.is_complete(),
        }
    }

    /// What closes the complete call. XML is closed the way models are
    /// trained to: left on one line, they tend to repeat the call.
    pub(super) fn close(&self) -> String {
        let gap = if matches!(self, Self::Xml(_)) { "\n" } else { "" };
        format!("{gap}{TOOL_CALL_CLOSE}")
    }

    /// Whether a tag was begun that can only be the one that ends an XML call.
    pub(super) fn must_close(&self) -> bool {
        matches!(self, Self::Xml(m) if m.must_close())
    }

    /// Short bytes that complete the call.
    pub(super) fn completion(&self) -> Vec<u8> {
        match self {
            Self::Json(m) => m.completion(),
            Self::Xml(m) => m.completion(),
        }
    }

    /// Take [`CallMachine::completion`] as read.
    pub(super) fn finish(&mut self) {
        match self {
            Self::Json(m) => m.finish(),
            Self::Xml(m) => m.finish(),
        }
    }
}
