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

mod constraint;
mod parser;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use serde_json::Value;

use super::chat::TOOL_CALL_OPEN;
use super::grammar::Schema;
use super::json::Json;
use crate::Result;

pub use constraint::ReplyConstraint;
pub use parser::{ParsedReply, ReplyCursor, ReplyEvent, ReplyParser};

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
    /// A JSON object (`json_object`), valid against `schema` if given
    /// (`json_schema`), whose key order the reply follows.
    Json {
        schema: Option<Json>,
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
            (_, ResponseFormat::Json { schema: Some(s) }) => Body::Json(Arc::new(Schema::compile_ordered(s)?)),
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
