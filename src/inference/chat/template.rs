//! Prompt layout: ChatML turns, Hermes tool lists and calls, and Qwen3-style
//! reasoning blocks ([`XmlVariant`] lays out the XML ones).

use super::glm;
use super::marks::Marks;
use super::reasoning::ReasoningSplitter;
use super::xml::{push_turn, XmlVariant};
use super::{
    ChatMessage, ReplyStart, Role, Thinking, ThinkingChoice, ToolCall, IM_END, IM_START, THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
};
use crate::tokenizer::{Tokenizer, EOS_TOKEN};
use crate::{bail, Result};

/// How a model writes its tool calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallFormat {
    /// `<tool_call>` around a JSON object with the name and the arguments
    /// (Hermes; Qwen3, Ternary-Bonsai, Maple).
    Hermes,
    /// `<tool_call>` around `<function=NAME>` and `<parameter=NAME>` blocks
    /// (Qwen3.5, Qwen4, Ternary-Bonsai 27B, 2 and 2.5).
    QwenXml,
}

/// How a conversation is laid out as text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatTemplate {
    /// `{user}{message}\n{assistant}` turns; replies end at the next user prefix.
    Plain { user: String, assistant: String },
    /// ChatML (Qwen, many others): `<|im_start|>role\n…<|im_end|>`.
    ChatMl { think: Thinking },
    /// ChatML with tool calls as XML ([`CallFormat::QwenXml`]).
    QwenXml { think: Thinking, variant: XmlVariant },
    /// GLM-5.3's role tokens.
    Glm { think: Thinking },
    /// Marks around the messages (Falcon3, BitNet).
    Marked(&'static Marks),
}

impl ChatTemplate {
    /// ChatML when the tokenizer knows its markers, GLM's layout when the
    /// model came with it, else `fallback`.
    pub fn detect(tokenizer: &dyn Tokenizer, think: bool, fallback: Self) -> Self {
        if tokenizer.token_id(IM_START).is_some() && tokenizer.token_id(IM_END).is_some() {
            Self::chatml(tokenizer, think)
        } else if glm::detect(tokenizer) {
            Self::Glm { think: Thinking::detect(tokenizer, think) }
        } else {
            fallback
        }
    }

    /// ChatML with the reasoning and the tool calls of the model's own chat
    /// template (Hermes calls if that is unknown).
    pub fn chatml(tokenizer: &dyn Tokenizer, think: bool) -> Self {
        let think = Thinking::detect(tokenizer, think);
        match tokenizer.chat_template().and_then(XmlVariant::detect) {
            Some(variant) => Self::QwenXml { think, variant },
            None => Self::ChatMl { think },
        }
    }

    /// Whether this is not the layout of the model's own chat template,
    /// which is there but not one of those known.
    pub fn is_foreign(&self, tokenizer: &dyn Tokenizer) -> bool {
        tokenizer.chat_template().is_some_and(|own| match self {
            Self::Plain { .. } => true,
            Self::ChatMl { .. } => !own.contains(IM_START),
            Self::QwenXml { .. } => !XmlVariant::is_known(own),
            Self::Glm { .. } | Self::Marked(_) => false,
        })
    }

    /// How the model writes tool calls.
    pub fn call_format(&self) -> CallFormat {
        match self {
            Self::QwenXml { .. } => CallFormat::QwenXml,
            _ => CallFormat::Hermes,
        }
    }

    /// How replies start unless a request says otherwise.
    pub fn default_start(&self) -> ReplyStart {
        let think = match self {
            Self::ChatMl { think } | Self::QwenXml { think, .. } | Self::Glm { think } => *think,
            Self::Plain { .. } | Self::Marked(_) => Thinking::Unsupported,
        };
        ReplyStart { think, effort: None }
    }

    /// How the reply to a request with `choice` starts.
    pub fn start(&self, tokenizer: &dyn Tokenizer, choice: ThinkingChoice) -> ReplyStart {
        ReplyStart::chosen(self.default_start().think, tokenizer, choice)
    }

    /// Whether replies start inside a `<think>` reasoning block.
    pub fn reasoning(&self) -> bool {
        self.default_start().reasoning()
    }

    /// Whether replies start inside a reasoning block only by default, as
    /// the model's own chat template, which would tell, is unknown (`.trit`
    /// files converted by earlier versions keep none).
    pub fn reasoning_is_guessed(&self, tokenizer: &dyn Tokenizer) -> bool {
        self.reasoning() && tokenizer.chat_template().is_none()
    }

    /// Splitter of the reasoning and the answer of a reply.
    pub fn splitter(&self) -> ReasoningSplitter {
        self.default_start().splitter()
    }

    /// Text of one user turn and the start of the reply. `system` is only
    /// used on the first turn; `after_reply` closes the previous reply (its
    /// end-of-turn token, if generated, is not fed back), which the context
    /// must hold as it was shown, without the stop string that ended it.
    pub fn turn(&self, system: &str, first: bool, after_reply: bool, message: &str) -> String {
        let user = ChatMessage::new(Role::User, message);
        if !first {
            return self.continuation(after_reply, &[user], self.default_start());
        }
        let system = (!system.is_empty()).then(|| ChatMessage::new(Role::System, system));
        self.render(&system.into_iter().chain([user]).collect::<Vec<_>>())
    }

    /// Text that goes on from a context after user messages or the results
    /// of the last reply's tool calls, and the start of the next reply.
    /// `after_reply` closes the last reply as [`Self::turn`] does.
    pub fn continuation(&self, after_reply: bool, messages: &[ChatMessage], start: ReplyStart) -> String {
        let mut out = if after_reply { self.reply_end() } else { String::new() };
        for (i, m) in messages.iter().enumerate() {
            match m.role {
                Role::Tool => self.push_tool_response(&mut out, &m.content, i == 0, i + 1 == messages.len()),
                role => self.push_turn(&mut out, role, &m.content),
            }
        }
        self.push_reply_prefix(&mut out, start);
        out
    }

    /// Text of a whole conversation followed by the start of the next reply.
    ///
    /// Earlier assistant messages are laid out exactly as a reply generated
    /// after [`Self::turn`] (for ChatML: `turn` + reply + the next `turn`
    /// with `after_reply` give the same text), so a server can reuse the KV
    /// cache of the previous request. Empty system messages are skipped.
    /// [`Self::QwenXml`] follows the models' own templates instead, which
    /// drop the reasoning block of earlier replies.
    pub fn render(&self, messages: &[ChatMessage]) -> String {
        self.render_with_tools(messages, &[])
    }

    /// [`Self::render`] with tool definitions, each as the chat template's
    /// `tojson` writes it ([`crate::inference::json::Json::python`]).
    ///
    /// With tools, the text is that of the models' own (Jinja) chat template
    /// byte for byte: Ternary-Bonsai's (Qwen3's) for [`Thinking::Skip`],
    /// Maple's for [`Thinking::Open`]. The tools go into the system turn in
    /// the Hermes format, tool calls are `<tool_call>` blocks and tool
    /// results are `<tool_response>` blocks of a user turn. The tools text
    /// only depends on the tools, so it stays in the prompt cache.
    pub fn render_with_tools(&self, messages: &[ChatMessage], tools: &[String]) -> String {
        self.render_from(messages, tools, self.default_start())
    }

    /// [`Self::render_with_tools`] with the reply starting as `start` says.
    /// That changes nothing before the reply, so conversations that switch
    /// the reasoning on and off keep their KV cache (but for the system turn
    /// of [`XmlVariant::Efforts`], which tells how much to reason).
    pub fn render_from(&self, messages: &[ChatMessage], tools: &[String], start: ReplyStart) -> String {
        if let Self::QwenXml { variant, .. } = self {
            return variant.render(messages, tools, start);
        }
        let exact = !tools.is_empty();
        let mut out = self.opening(start);
        let mut first = 0;
        if exact {
            let system = match messages.first() {
                Some(m) if m.role == Role::System => {
                    first = 1;
                    Some(m.content.as_str())
                }
                _ => None,
            };
            self.push_turn(&mut out, Role::System, &tools_system(system, tools));
        }
        let last_query = last_query_index(messages, |content| content);
        for (i, m) in messages.iter().enumerate().skip(first) {
            match m.role {
                Role::Tool => {
                    let first = i == 0 || messages[i - 1].role != Role::Tool;
                    let last = messages.get(i + 1).is_none_or(|n| n.role != Role::Tool);
                    self.push_tool_response(&mut out, &m.content, first, last);
                }
                Role::Assistant => {
                    let think_block = match self {
                        Self::ChatMl { think: Thinking::Skip } => !exact || (i > last_query && i + 1 == messages.len()),
                        _ => false,
                    };
                    self.push_assistant(&mut out, m, think_block, exact && i > last_query);
                }
                Role::System if m.content.is_empty() && !exact => {}
                role => self.push_turn(&mut out, role, &m.content),
            }
        }
        self.push_reply_prefix(&mut out, start);
        out
    }

    /// The prompt and the reply of a conversation that ends with an
    /// assistant message, for supervised fine-tuning: the prompt is the
    /// text [`Self::render_with_tools`] lays out for the messages before the
    /// reply (ending with the start of a reply), the reply is the text the
    /// model is to generate after it, up to and including the stop string
    /// that ends generation ([`Self::stop_strings`]: ChatML's `<|im_end|>`;
    /// for the plain template, the newline after the reply followed by the
    /// user prefix that opens the next turn), so the model learns to end
    /// its turn.
    ///
    /// Fails when the reply does not continue the prompt, e.g. when a
    /// template that pre-fills `<think>` meets a reply without reasoning,
    /// or when it holds a stop string before its end (generation would
    /// stop there).
    pub fn split_reply(&self, messages: &[ChatMessage], tools: &[String]) -> Result<(String, String)> {
        let Some((last, context)) = messages.split_last() else { bail!(Config, "the conversation has no messages") };
        if last.role != Role::Assistant {
            bail!(Config, "the conversation must end with an assistant message (the reply to learn)");
        }
        let prompt = self.render_with_tools(context, tools);
        let full = self.render_with_tools(messages, tools);
        let mut next = String::new();
        self.push_reply_prefix(&mut next, self.default_start());
        let Some(reply) = full.strip_prefix(prompt.as_str()).and_then(|r| r.strip_suffix(next.as_str())) else {
            let hint = if self.reasoning() { " (the template pre-fills <think>, so the reply needs its reasoning)" } else { "" };
            bail!(Config, "the reply does not continue the prompt as the chat template lays it out{hint}")
        };
        Ok((prompt, self.through_stop(reply)?))
    }

    /// A reply as the template lays it out after its prompt, cut after the
    /// one stop string that ends it. The plain template's stop string spans
    /// the newline that ends the reply and the user prefix of the next turn.
    fn through_stop(&self, reply: &str) -> Result<String> {
        let text = match self {
            Self::Plain { user, .. } => format!("{reply}{}", user.trim_end()),
            Self::Glm { .. } => format!("{reply}{}", glm::USER),
            _ => reply.to_string(),
        };
        let stops = self.stop_strings();
        let ends: Vec<usize> = stops.iter().flat_map(|s| text.match_indices(s.as_str()).map(|(at, _)| at + s.len())).collect();
        match ends[..] {
            [end] => Ok(text[..end].to_string()),
            _ => bail!(Config, "the reply must hold the stop string {stops:?} exactly once, at its end (generation stops there)"),
        }
    }

    /// Text before the first message.
    fn opening(&self, start: ReplyStart) -> String {
        match self {
            Self::Glm { .. } => glm::opening(start),
            _ => String::new(),
        }
    }

    /// Append a whole system or user turn.
    fn push_turn(&self, out: &mut String, role: Role, content: &str) {
        match self {
            Self::Plain { user, assistant } => {
                let prefix = match role {
                    Role::System => "",
                    Role::User | Role::Tool => user,
                    Role::Assistant => assistant,
                };
                out.push_str(&format!("{prefix}{content}\n"));
            }
            Self::Glm { .. } => glm::push_turn(out, role, content),
            Self::Marked(marks) => {
                let [before, after] = marks.around(role);
                out.push_str(&format!("{before}{}{after}", marks.text(content)));
            }
            Self::ChatMl { .. } | Self::QwenXml { .. } => {
                let trims = matches!(self, Self::QwenXml { variant, .. } if *variant != XmlVariant::Qwen4);
                let content = if trims { content.trim() } else { content };
                push_turn(out, if role == Role::System { "system" } else { "user" }, content);
            }
        }
    }

    /// Append a tool result; consecutive results share one user turn.
    fn push_tool_response(&self, out: &mut String, content: &str, first: bool, last: bool) {
        let (open, close) = match self {
            Self::Glm { .. } => return glm::push_tool_response(out, content, first),
            Self::Plain { user, .. } => (user.trim_end().to_string(), "\n".to_string()),
            Self::Marked(marks) => {
                let [before, after] = marks.around(Role::Tool);
                (before.trim_end().to_string(), after.to_string())
            }
            Self::QwenXml { variant, .. } => return variant.push_tool_response(out, content, first, last),
            Self::ChatMl { .. } => (format!("{IM_START}user"), format!("{IM_END}\n")),
        };
        if first {
            out.push_str(&open);
        }
        out.push_str(&format!("\n<tool_response>\n{content}\n</tool_response>"));
        if last {
            out.push_str(&close);
        }
    }

    /// Append an assistant message. `skip_block`: with [`Thinking::Skip`],
    /// lay out an empty reasoning block as the reply prefix does (Qwen3's
    /// template does so only for the last message); `after_query`: the
    /// message follows the last user query (Qwen3 keeps reasoning only there).
    fn push_assistant(&self, out: &mut String, m: &ChatMessage, skip_block: bool, after_query: bool) {
        let think = match self {
            Self::ChatMl { think } | Self::QwenXml { think, .. } => *think,
            Self::Glm { .. } => return glm::push_assistant(out, m),
            Self::Plain { .. } | Self::Marked(_) => {
                self.push_reply_prefix(out, self.default_start());
                let content = if let Self::Marked(marks) = self { marks.text(&m.content) } else { &m.content };
                out.push_str(content);
                push_tool_calls(out, content, &m.tool_calls);
                out.push_str(&self.reply_end());
                return;
            }
        };
        out.push_str(&format!("{IM_START}assistant\n"));
        let (reasoning, content) = match think {
            Thinking::Unsupported => (String::new(), m.content.clone()),
            _ => split_reasoning(m),
        };
        let block = match think {
            Thinking::Unsupported => false,
            Thinking::Skip => skip_block || (after_query && !reasoning.is_empty()),
            Thinking::Open => !reasoning.is_empty(),
        };
        if block {
            out.push_str(&format!("{THINK_OPEN}\n{}\n{THINK_CLOSE}\n\n{}", reasoning.trim_matches('\n'), content.trim_start_matches('\n')));
        } else {
            out.push_str(&content);
        }
        push_tool_calls(out, &content, &m.tool_calls);
        out.push_str(&self.reply_end());
    }

    /// Text that closes an assistant reply.
    fn reply_end(&self) -> String {
        match self {
            Self::Plain { .. } => "\n".to_string(),
            Self::Glm { .. } => String::new(),
            Self::Marked(marks) => marks.assistant[1].to_string(),
            Self::ChatMl { .. } | Self::QwenXml { .. } => format!("{IM_END}\n"),
        }
    }

    /// Append the text that starts an assistant reply.
    fn push_reply_prefix(&self, out: &mut String, start: ReplyStart) {
        match self {
            Self::Plain { assistant, .. } => out.push_str(assistant),
            Self::Glm { .. } => out.push_str(&glm::reply_prefix(start)),
            Self::Marked(marks) => out.push_str(marks.assistant[0]),
            Self::ChatMl { .. } => out.push_str(&start.chatml()),
            Self::QwenXml { variant, .. } => out.push_str(&variant.reply_prefix(start)),
        }
    }

    /// Text that ends a reply (never shown).
    pub fn stop_strings(&self) -> Vec<String> {
        match self {
            Self::Plain { user, .. } => vec![format!("\n{}", user.trim_end())],
            Self::Glm { .. } => vec![glm::USER.to_string()],
            Self::Marked(marks) => vec![marks.stop.to_string()],
            Self::ChatMl { .. } | Self::QwenXml { .. } => vec![IM_END.to_string()],
        }
    }

    /// Token opening a turn (see [`crate::inference::GenerationConfig::checkpoint_before`]).
    pub fn turn_start(&self, tokenizer: &dyn Tokenizer) -> Option<u32> {
        match self {
            Self::Plain { .. } | Self::Marked(_) => None,
            Self::Glm { .. } => tokenizer.token_id(glm::USER),
            Self::ChatMl { .. } | Self::QwenXml { .. } => tokenizer.token_id(IM_START),
        }
    }

    /// Token ids that end a reply, and that no tool call or JSON value holds.
    /// A model that goes on after its turn may end the text or open another
    /// turn instead.
    pub fn stop_tokens(&self, tokenizer: &dyn Tokenizer) -> Vec<u32> {
        match self {
            Self::Plain { .. } => Vec::new(),
            Self::Glm { .. } => glm::stop_tokens(tokenizer),
            Self::Marked(marks) => tokenizer.token_id(marks.stop).into_iter().collect(),
            Self::ChatMl { .. } | Self::QwenXml { .. } => {
                [IM_END, IM_START, EOS_TOKEN].iter().filter_map(|t| tokenizer.token_id(t)).collect()
            }
        }
    }
}

/// Content of the system turn that lists `tools` (Hermes format), after
/// the conversation's own `system` message if it has one: a conversation
/// whose system message holds it renders as [`ChatTemplate::render_with_tools`]
/// renders the conversation without it.
pub(crate) fn tools_system(system: Option<&str>, tools: &[String]) -> String {
    let mut out = system.map_or_else(String::new, |s| format!("{s}\n\n"));
    out.push_str(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
    );
    for tool in tools {
        out.push('\n');
        out.push_str(tool);
    }
    out.push_str(
        "\n</tools>\n\nFor each function call, return a json object with function name and arguments \
         within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
    );
    out
}

/// Append the `<tool_call>` blocks of an assistant message whose (visible) content is `content`.
pub(super) fn push_tool_calls(out: &mut String, content: &str, calls: &[ToolCall]) {
    for (i, call) in calls.iter().enumerate() {
        if i > 0 || !content.is_empty() {
            out.push('\n');
        }
        out.push_str(&format!("{TOOL_CALL_OPEN}\n{{\"name\": \"{}\", \"arguments\": {}}}\n{TOOL_CALL_CLOSE}", call.name, call.arguments));
    }
}

/// Reasoning and visible content of an assistant message, as Qwen3's
/// template takes them apart: `reasoning_content`, else a `<think>` block
/// in the content.
pub(super) fn split_reasoning(m: &ChatMessage) -> (String, String) {
    if let Some(r) = &m.reasoning {
        return (r.clone(), m.content.clone());
    }
    let (reasoning, content) = split_think(&m.content);
    (reasoning.to_string(), content.to_string())
}

/// The reasoning of a `<think>` block in `content`, and what follows it.
pub(super) fn split_think(content: &str) -> (&str, &str) {
    if !content.contains(THINK_CLOSE) {
        return ("", content);
    }
    let before = content.split(THINK_CLOSE).next().unwrap_or_default().trim_end_matches('\n');
    let reasoning = before.rsplit(THINK_OPEN).next().unwrap_or_default().trim_start_matches('\n');
    (reasoning, content.rsplit(THINK_CLOSE).next().unwrap_or_default().trim_start_matches('\n'))
}

/// Index of the last user message that is a query rather than relayed tool
/// output (Qwen3's `last_query_index`), else of the last message; `shown` is
/// the content as the template looks at it.
pub(super) fn last_query_index(messages: &[ChatMessage], shown: fn(&str) -> &str) -> usize {
    let query = |m: &ChatMessage| {
        let content = shown(&m.content);
        m.role == Role::User && !(content.starts_with("<tool_response>") && content.ends_with("</tool_response>"))
    };
    messages.iter().rposition(query).unwrap_or(messages.len().saturating_sub(1))
}
