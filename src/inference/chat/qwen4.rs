//! Prompt layout of Qwen4: ChatML whose system turn always tells how much to
//! reason, with results of tool calls in turns of their own and reasoning
//! blocks without line breaks around them. Calls are written as in
//! [`super::xml`].

use super::xml::{push_turn, XmlVariant};
use super::{ChatMessage, Effort, ReplyStart, Role, Thinking, IM_END, IM_START, THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN};

/// What the model's own (Jinja) chat template contains: the turn of a tool result.
const SOURCE: &str = "<|im_start|>tool\\n";

/// Whether the model's own chat template is this one.
pub(super) fn detect(template: &str) -> bool {
    template.contains(SOURCE) && template.contains("Reasoning effort is set to ")
}

/// The first system turn, and that of the conversation's own `system` message.
pub(super) fn system_turn(system: Option<&str>, tools: &[String], start: ReplyStart) -> String {
    let effort = match (start.think, start.effort) {
        (Thinking::Open, Some(Effort::Low)) => "low",
        (Thinking::Open, _) => "high",
        _ => "off",
    };
    let mut content = format!("Reasoning effort is set to {effort}.");
    if !tools.is_empty() {
        let list: String = tools.iter().map(|t| format!("{t}\n")).collect();
        content.push_str(&format!(
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{list}</tools>\n\n\
             If you choose to call a function, use exactly this format:\n\
             {TOOL_CALL_OPEN}\n<function={{function-name}}>\n<parameter={{parameter-name}}>\n{{parameter-value}}\n</parameter>\n\
             </function>\n{TOOL_CALL_CLOSE}"
        ));
    }
    let mut out = String::new();
    push_turn(&mut out, "system", &content);
    if let Some(system) = system {
        push_turn(&mut out, "system", system);
    }
    out
}

/// Append a message that is not the first system one.
pub(super) fn push_message(out: &mut String, m: &ChatMessage) {
    match m.role {
        Role::System => push_turn(out, "system", &m.content),
        Role::User => push_turn(out, "user", &m.content),
        Role::Tool => push_tool_response(out, &m.content),
        Role::Assistant => {
            let reasoning = m.reasoning.as_deref().unwrap_or_default().trim();
            out.push_str(&format!("{IM_START}assistant\n{THINK_OPEN}{reasoning}{THINK_CLOSE}{}", m.content.trim()));
            m.tool_calls.iter().for_each(|call| XmlVariant::Qwen4.push_call(out, call));
            out.push_str(&format!("{IM_END}\n"));
        }
    }
}

/// Append a tool result.
pub(super) fn push_tool_response(out: &mut String, content: &str) {
    push_turn(out, "tool", &format!("{content}\n"));
}

/// The text that starts a reply.
pub(super) fn reply_prefix(start: ReplyStart) -> String {
    let close = if start.think == Thinking::Open { "" } else { THINK_CLOSE };
    format!("{IM_START}assistant\n{THINK_OPEN}{close}")
}
