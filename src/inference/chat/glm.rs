//! Prompt layout of GLM-5.3: turns are opened by a role token and closed by
//! the next one, and the prompt starts with how much to reason. Tools are
//! listed and called in the Hermes format rather than in GLM's own.

use super::template::{push_tool_calls, split_reasoning};
use super::{ChatMessage, Effort, ReplyStart, Role, Thinking, THINK_CLOSE, THINK_OPEN};
use crate::tokenizer::{Tokenizer, EOS_TOKEN};

const SYSTEM: &str = "<|system|>";
pub(super) const USER: &str = "<|user|>";
const ASSISTANT: &str = "<|assistant|>";
/// Opens the results of tool calls.
const OBSERVATION: &str = "<|observation|>";
/// What the model's own (Jinja) chat template contains.
const SOURCE: [&str; 2] = ["[gMASK]<sop>", "<|system|>Reasoning Effort: "];

/// Whether the model's own chat template is this one.
pub(super) fn detect(tokenizer: &dyn Tokenizer) -> bool {
    let known = tokenizer.chat_template().is_some_and(|t| SOURCE.iter().all(|s| t.contains(s)));
    known && [USER, ASSISTANT].iter().all(|t| tokenizer.token_id(t).is_some())
}

/// The start of every prompt. The template knows two levels of effort, and
/// takes the highest for any other.
pub(super) fn opening(start: ReplyStart) -> String {
    let effort = match start.effort {
        Some(Effort::Low) => "Low",
        Some(Effort::High) => "High",
        Some(Effort::Medium) | None => "Max",
    };
    format!("{}{SYSTEM}Reasoning Effort: {effort}", SOURCE[0])
}

/// Append a whole system or user turn.
pub(super) fn push_turn(out: &mut String, role: Role, content: &str) {
    out.push_str(if role == Role::System { SYSTEM } else { USER });
    out.push_str(content);
}

/// Append a tool result; `first`: it follows no other.
pub(super) fn push_tool_response(out: &mut String, content: &str, first: bool) {
    if first {
        out.push_str(OBSERVATION);
    }
    out.push_str(&format!("<tool_response>{content}</tool_response>"));
}

/// Append an assistant message, with its reasoning if it has any.
pub(super) fn push_assistant(out: &mut String, m: &ChatMessage) {
    let (reasoning, content) = split_reasoning(m);
    let content = content.trim();
    out.push_str(&format!("{ASSISTANT}{THINK_OPEN}{reasoning}{THINK_CLOSE}{content}"));
    push_tool_calls(out, content, &m.tool_calls);
}

/// The text that starts a reply.
pub(super) fn reply_prefix(start: ReplyStart) -> String {
    let close = if start.think == Thinking::Open { "" } else { THINK_CLOSE };
    format!("{ASSISTANT}{THINK_OPEN}{close}")
}

/// Token ids that end a reply.
pub(super) fn stop_tokens(tokenizer: &dyn Tokenizer) -> Vec<u32> {
    [USER, OBSERVATION, EOS_TOKEN].iter().filter_map(|t| tokenizer.token_id(t)).collect()
}
