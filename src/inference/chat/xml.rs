//! Prompt layout of the ChatML models that write tool calls as XML: Qwen3.5
//! and Ternary-Bonsai 27B, 2 and 2.5 ([`qwen4`] lays out what Qwen4 does otherwise).

use super::qwen4;
use super::template::{last_query_index, split_think};
use super::{
    ChatMessage, Effort, ReplyStart, Role, Thinking, ToolCall, IM_END, IM_START, THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN,
};
use crate::inference::json::Json;

/// What a Jinja chat template with the XML format contains.
const MARKER: &str = "<function=";

/// The chat templates with XML tool calls, which differ in a few places.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XmlVariant {
    /// Qwen3.5 and Ternary-Bonsai-2-2B: scalar arguments are written as
    /// Python does (`True`).
    PythonScalars,
    /// Ternary-Bonsai-27B: they are written as JSON (`true`).
    JsonScalars,
    /// Ternary-Bonsai-2.5-27B: JSON scalars too; the system turn tells how
    /// much to reason, and earlier replies keep their reasoning.
    Efforts,
    /// Qwen4: JSON scalars and a level of effort too, in a layout of its own.
    Qwen4,
}

/// The text after the tools of the system turn.
const FORMAT: &str = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n\
</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n\
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within \
<tool_call></tool_call> XML tags\n\
- Required parameters MUST be specified\n\
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user \
about function calls\n</IMPORTANT>";

impl XmlVariant {
    /// The variant of a model's own chat template, `None` if it does not
    /// write tool calls as XML.
    pub(super) fn detect(template: &str) -> Option<Self> {
        if !template.contains(MARKER) {
            None
        } else if qwen4::detect(template) {
            Some(Self::Qwen4)
        } else if template.contains("Reasoning effort is set to ") {
            Some(Self::Efforts)
        } else if template.contains("else args_value | string") {
            Some(Self::PythonScalars)
        } else {
            Some(Self::JsonScalars)
        }
    }

    /// Whether `template`, which writes calls as XML, shows the tools as the
    /// known ones do (Qwen3-Coder's lists them as XML).
    pub(super) fn is_known(template: &str) -> bool {
        template.contains("tool | tojson")
    }

    /// A whole conversation and the start of the reply, byte for byte as the
    /// model's own chat template lays them out. What it refuses is laid out
    /// too: system messages in the middle of a conversation, and one without
    /// a user message.
    pub(super) fn render(self, messages: &[ChatMessage], tools: &[String], start: ReplyStart) -> String {
        let (system, first) = match messages.first() {
            Some(m) if m.role == Role::System => (Some(m.content.as_str()), 1),
            _ => (None, 0),
        };
        let mut out = self.system_turn(system, tools, start);
        if self == Self::Qwen4 {
            messages[first..].iter().for_each(|m| qwen4::push_message(&mut out, m));
            return out + &qwen4::reply_prefix(start);
        }
        let last_query = last_query_index(messages, str::trim);
        for (i, m) in messages.iter().enumerate().skip(first) {
            match m.role {
                Role::System => push_turn(&mut out, "system", m.content.trim()),
                Role::User => push_turn(&mut out, "user", m.content.trim()),
                Role::Tool => {
                    let first = i == 0 || messages[i - 1].role != Role::Tool;
                    let last = messages.get(i + 1).is_none_or(|n| n.role != Role::Tool);
                    self.push_tool_response(&mut out, &m.content, first, last);
                }
                Role::Assistant => self.push_assistant(&mut out, m, i > last_query),
            }
        }
        out + &start.chatml()
    }

    /// Append a tool result; consecutive results share one user turn, or
    /// have one each (Qwen4).
    pub(super) fn push_tool_response(self, out: &mut String, content: &str, first: bool, last: bool) {
        if self == Self::Qwen4 {
            return qwen4::push_tool_response(out, content);
        }
        if first {
            out.push_str(&format!("{IM_START}user"));
        }
        out.push_str(&format!("\n<tool_response>\n{}\n</tool_response>", content.trim()));
        if last {
            out.push_str(&format!("{IM_END}\n"));
        }
    }

    /// The system turn, empty if there is none.
    pub(super) fn system_turn(self, system: Option<&str>, tools: &[String], start: ReplyStart) -> String {
        if self == Self::Qwen4 {
            return qwen4::system_turn(system, tools, start);
        }
        let mut parts: Vec<String> = self.effort_line(start).map(String::from).into_iter().collect();
        if !tools.is_empty() {
            let list: String = tools.iter().map(|t| format!("\n{t}")).collect();
            parts.push(format!("# Tools\n\nYou have access to the following functions:\n\n<tools>{list}{FORMAT}"));
        }
        // Without tools, two of the templates show an empty system message.
        let shows_empty = tools.is_empty() && self != Self::Efforts;
        parts.extend(system.map(|s| s.trim().to_string()).filter(|s| shows_empty || !s.is_empty()));
        let mut out = String::new();
        if !parts.is_empty() {
            push_turn(&mut out, "system", &parts.join("\n\n"));
        }
        out
    }

    /// What the system turn says about the reasoning wanted.
    fn effort_line(self, start: ReplyStart) -> Option<&'static str> {
        if self != Self::Efforts || start.think != Thinking::Open {
            return None;
        }
        match start.effort {
            None | Some(Effort::High) => Some(
                "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible \
                 alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
            ),
            Some(Effort::Medium) => None,
            Some(Effort::Low) => Some(
                "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without \
                 unnecessary elaboration.",
            ),
        }
    }

    /// Append an assistant message; `after_query`: it follows the last user query.
    fn push_assistant(self, out: &mut String, m: &ChatMessage, after_query: bool) {
        let content = m.content.trim();
        let (reasoning, content) = match &m.reasoning {
            Some(r) => (r.as_str(), content),
            None if self == Self::Efforts => ("", content),
            None => split_think(content),
        };
        out.push_str(&format!("{IM_START}assistant\n"));
        if after_query || self == Self::Efforts {
            out.push_str(&format!("{THINK_OPEN}\n{}\n{THINK_CLOSE}\n\n", reasoning.trim()));
        }
        out.push_str(content);
        for (i, call) in m.tool_calls.iter().enumerate() {
            out.push_str(match i {
                0 if content.trim().is_empty() => "",
                0 => "\n\n",
                _ => "\n",
            });
            self.push_call(out, call);
        }
        out.push_str(&format!("{IM_END}\n"));
    }

    /// The text that starts a reply.
    pub(super) fn reply_prefix(self, start: ReplyStart) -> String {
        if self == Self::Qwen4 {
            qwen4::reply_prefix(start)
        } else {
            start.chatml()
        }
    }

    pub(super) fn push_call(self, out: &mut String, call: &ToolCall) {
        out.push_str(&format!("{TOOL_CALL_OPEN}\n<function={}>\n", call.name));
        match Json::parse(&call.arguments) {
            Ok(arguments @ Json::Object(_)) => {
                for (name, value) in arguments.members() {
                    out.push_str(&format!("<parameter={name}>\n{}\n</parameter>\n", self.argument(value)));
                }
            }
            // Not what the templates take: shown as it is rather than dropped.
            _ if !call.arguments.trim().is_empty() => out.push_str(&format!("{}\n", call.arguments.trim())),
            _ => {}
        }
        out.push_str(&format!("</function>\n{TOOL_CALL_CLOSE}"));
    }

    fn argument(self, value: &Json) -> String {
        match (value, self) {
            (Json::String(s), _) => s.clone(),
            (Json::Bool(true), Self::PythonScalars) => "True".into(),
            (Json::Bool(false), Self::PythonScalars) => "False".into(),
            (Json::Null, Self::PythonScalars) => "None".into(),
            _ => value.python(),
        }
    }
}

/// Append a system or user turn.
pub(super) fn push_turn(out: &mut String, role: &str, content: &str) {
    out.push_str(&format!("{IM_START}{role}\n{content}{IM_END}\n"));
}
