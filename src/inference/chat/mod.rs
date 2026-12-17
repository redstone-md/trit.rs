//! Chat prompt templates, tool calls and reasoning (`<think>`) extraction.

mod layout;
mod reasoning;
mod session;
mod template;
#[cfg(test)]
mod tests;

pub use layout::{Layout, TemplateKind};
pub use reasoning::{ReasoningSplitter, ReplyParts};
pub use session::ChatSession;
pub(crate) use template::tools_system;
pub use template::{ChatTemplate, Thinking};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
pub(crate) const THINK_OPEN: &str = "<think>";
pub(crate) const THINK_CLOSE: &str = "</think>";
/// Pre-filled reasoning block that makes Qwen3 answer directly.
const EMPTY_THINK: &str = "<think>\n\n</think>\n\n";
/// Tags around a Hermes-style tool call.
pub(crate) const TOOL_CALL_OPEN: &str = "<tool_call>";
pub(crate) const TOOL_CALL_CLOSE: &str = "</tool_call>";

/// Author of a chat message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    /// Result of a tool call, shown to the model as user input.
    Tool,
}

impl Role {
    /// Parse an OpenAI role name (`developer` is a newer spelling of `system`,
    /// `function` an older one of `tool`).
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "system" | "developer" => Some(Self::System),
            "user" => Some(Self::User),
            "assistant" => Some(Self::Assistant),
            "tool" | "function" => Some(Self::Tool),
            _ => None,
        }
    }

    /// The OpenAI name of the role ([`Role::parse`] reads it back).
    pub fn name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

/// A function call made by an assistant message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    /// The arguments as JSON text, rendered verbatim.
    pub arguments: String,
}

/// One message of a conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
    /// Reasoning of an assistant message (`reasoning_content`), if given apart from the content.
    pub reasoning: Option<String>,
    /// Calls made by an assistant message.
    pub tool_calls: Vec<ToolCall>,
}

impl ChatMessage {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into(), reasoning: None, tool_calls: Vec::new() }
    }
}

/// Length of the longest suffix of `text` that is a proper prefix of `tag`.
pub(in crate::inference) fn partial_suffix(text: &str, tag: &str) -> usize {
    (1..tag.len().min(text.len() + 1)).rev().find(|&n| text.ends_with(&tag[..n])).unwrap_or(0)
}
