//! OpenAI tool calling in the formats that Qwen-family models are trained
//! on, and the constraint that keeps their tool calls and JSON replies
//! well-formed.
//!
//! A model calls a tool by writing, in the Hermes format,
//!
//! ```text
//! <tool_call>
//! {"name": "get_weather", "arguments": {"city": "Paris"}}
//! </tool_call>
//! ```
//!
//! or, in the XML format of the newer ones ([`xml`]),
//!
//! ```text
//! <tool_call>
//! <function=get_weather>
//! <parameter=city>
//! Paris
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! [`ReplyConstraint`] lets the model write freely but, once a `<tool_call>`
//! starts, only allows a call of one of the request's tools with arguments
//! valid against its parameter schema ([`crate::inference::grammar`]).
//! [`ReplyParser`] takes a reply apart (streamed or whole) into reasoning,
//! visible text and tool calls.

mod calls;
mod constraint;
mod parser;
#[cfg(test)]
mod tests;
pub mod xml;

use std::sync::Arc;

use serde_json::Value;

use super::chat::{CallFormat, THINK_CLOSE, TOOL_CALL_OPEN};
use super::grammar::Schema;
use super::json::Json;
use crate::{bail, Result};

pub use calls::CallGrammar;
pub use constraint::ReplyConstraint;
pub(crate) use parser::random_id;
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
    /// The model may call these functions only, and must call one if
    /// `required`. The prompt shows it all tools, so that it stays cached.
    Allowed { names: Vec<String>, required: bool },
}

impl ToolChoice {
    /// Whether the reply must be a call.
    pub fn requires_call(&self) -> bool {
        matches!(self, Self::Required | Self::Function(_) | Self::Allowed { required: true, .. })
    }

    /// The functions named, if any are.
    pub fn names(&self) -> &[String] {
        match self {
            Self::Function(name) => std::slice::from_ref(name),
            Self::Allowed { names, .. } => names,
            Self::Auto | Self::None | Self::Required => &[],
        }
    }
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
    /// Grammar of the text inside `<tool_call>`; `None` forbids tool calls.
    pub calls: Option<CallGrammar>,
    /// More than one tool call may be made.
    pub parallel: bool,
    /// The only function a required call may name.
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
    /// text without tools; calls are written as `call_format` says. Fails
    /// for invalid tool parameter or response schemas, and for tools whose
    /// calls the format cannot spell without one of `stops`.
    pub fn new(
        tools: &[Tool],
        choice: &ToolChoice,
        parallel: bool,
        format: &ResponseFormat,
        call_format: CallFormat,
        reasoning: bool,
        stops: Vec<String>,
    ) -> Result<Option<Self>> {
        let named = match choice.names() {
            [name] if choice.requires_call() => Some(name.clone()),
            _ => None,
        };
        let callable: Vec<&Tool> = match choice {
            ToolChoice::None => Vec::new(),
            ToolChoice::Auto | ToolChoice::Required => tools.iter().collect(),
            ToolChoice::Function(_) | ToolChoice::Allowed { .. } => tools.iter().filter(|t| choice.names().contains(&t.name)).collect(),
        };
        let calls = if callable.is_empty() { None } else { Some(CallGrammar::new(call_format, &callable, &stops)?) };
        let body = match format {
            _ if choice.requires_call() && calls.is_some() => Body::Calls,
            ResponseFormat::Json { schema: Some(s) } => Body::Json(Arc::new(Schema::compile_ordered(s)?)),
            ResponseFormat::Json { schema: None } => Body::Json(Arc::new(Schema::any_object())),
            ResponseFormat::Text if tools.is_empty() => return Ok(None),
            ResponseFormat::Text => Body::Text,
        };
        // (Without reasoning, the prompt holds both tags.)
        for tag in [TOOL_CALL_OPEN, THINK_CLOSE].iter().filter(|_| reasoning && matches!(body, Body::Calls)) {
            if let Some(stop) = stops.iter().find(|s| !s.is_empty() && tag.contains(s.as_str())) {
                bail!(Config, "the stop string {stop:?} is part of '{tag}', which the reply must hold");
            }
        }
        Ok(Some(Self { reasoning, body, calls, parallel, named, stops }))
    }

    /// Text that starts the reply in the prompt itself, when it is fixed:
    /// the opening of a required call (and the name of a named function).
    pub fn prefill(&self) -> String {
        match &self.calls {
            Some(calls) if !self.reasoning && matches!(self.body, Body::Calls) => calls.opening(self.named.as_deref()),
            _ => String::new(),
        }
    }
}
