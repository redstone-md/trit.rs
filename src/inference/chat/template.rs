//! Prompt layout: ChatML turns, Hermes tool lists and calls, and Qwen3-style
//! reasoning blocks.

use super::reasoning::ReasoningSplitter;
use super::{ChatMessage, Role, ToolCall, EMPTY_THINK, IM_END, IM_START, THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN};
use crate::tokenizer::Tokenizer;
use crate::{bail, Result};

/// How a ChatML model handles Qwen3-style `<think>` reasoning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Thinking {
    /// The model has no reasoning markers (plain ChatML).
    Unsupported,
    /// An empty reasoning block is pre-filled, so the model answers directly
    /// (Qwen3's non-thinking mode; the chat template of Ternary-Bonsai).
    Skip,
    /// `<think>\n` is pre-filled, so every reply starts with reasoning (the
    /// chat template of Maple).
    Open,
}

impl Thinking {
    /// When the tokenizer knows `<think>`: `Open`, or `Skip` unless `think`
    /// or when the model's own chat template always pre-fills an empty
    /// reasoning block (Ternary-Bonsai's: the model was trained to answer
    /// straight away, and an open block makes it write even its tool calls
    /// into the reasoning).
    pub fn detect(tokenizer: &dyn Tokenizer, think: bool) -> Self {
        let skips = tokenizer.chat_template().is_some_and(prefills_empty_think);
        match (tokenizer.token_id(THINK_OPEN).is_some(), think && !skips) {
            (false, _) => Self::Unsupported,
            (true, true) => Self::Open,
            (true, false) => Self::Skip,
        }
    }
}

/// Whether a chat template starts every reply with an empty reasoning block
/// (`<|im_start|>assistant\n<think>\n\n</think>`, in one piece rather than
/// behind a condition such as Qwen3's `enable_thinking`).
fn prefills_empty_think(template: &str) -> bool {
    // Jinja string literals spell newlines as `\n`.
    let template = template.replace("\\n", "\n");
    template.contains(&format!("{IM_START}assistant\n{}", EMPTY_THINK.trim_end()))
}

/// How a conversation is laid out as text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatTemplate {
    /// `{user}{message}\n{assistant}` turns; replies end at the next user prefix.
    Plain { user: String, assistant: String },
    /// ChatML (Qwen, many others): `<|im_start|>role\n…<|im_end|>`.
    ChatMl { think: Thinking },
}

impl ChatTemplate {
    /// ChatML when the tokenizer knows its markers, else `fallback`.
    pub fn detect(tokenizer: &dyn Tokenizer, think: bool, fallback: Self) -> Self {
        if tokenizer.token_id(IM_START).is_some() && tokenizer.token_id(IM_END).is_some() {
            Self::ChatMl { think: Thinking::detect(tokenizer, think) }
        } else {
            fallback
        }
    }

    /// Whether replies start inside a `<think>` reasoning block.
    pub fn reasoning(&self) -> bool {
        matches!(self, Self::ChatMl { think: Thinking::Open })
    }

    /// Whether replies start inside a reasoning block only by default, as
    /// the model's own chat template, which would tell, is unknown (`.trit`
    /// files converted by earlier versions keep none).
    pub fn reasoning_is_guessed(&self, tokenizer: &dyn Tokenizer) -> bool {
        self.reasoning() && tokenizer.chat_template().is_none()
    }

    /// Splitter of the reasoning and the answer of a reply.
    pub fn splitter(&self) -> ReasoningSplitter {
        if self.reasoning() {
            ReasoningSplitter::opened()
        } else {
            ReasoningSplitter::new(false)
        }
    }

    /// Text of one user turn and the start of the reply. `system` is only
    /// used on the first turn; `after_reply` closes the previous reply (its
    /// end-of-turn token, if generated, is not fed back), which the context
    /// must hold as it was shown, without the stop string that ended it.
    pub fn turn(&self, system: &str, first: bool, after_reply: bool, message: &str) -> String {
        let mut out = String::new();
        if after_reply {
            out.push_str(&self.reply_end());
        }
        if first && !system.is_empty() {
            self.push_turn(&mut out, Role::System, system);
        }
        self.push_turn(&mut out, Role::User, message);
        self.push_reply_prefix(&mut out);
        out
    }

    /// Text of a whole conversation followed by the start of the next reply.
    ///
    /// Earlier assistant messages are laid out exactly as a reply generated
    /// after [`Self::turn`] (for ChatML: `turn` + reply + the next `turn`
    /// with `after_reply` give the same text), so a server can reuse the KV
    /// cache of the previous request. Empty system messages are skipped.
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
        let exact = !tools.is_empty();
        let mut out = String::new();
        let mut start = 0;
        if exact {
            let system = match messages.first() {
                Some(m) if m.role == Role::System => {
                    start = 1;
                    Some(m.content.as_str())
                }
                _ => None,
            };
            self.push_turn(&mut out, Role::System, &tools_system(system, tools));
        }
        let last_query = last_query_index(messages);
        for (i, m) in messages.iter().enumerate().skip(start) {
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
        self.push_reply_prefix(&mut out);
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
        let Some(reply) = full.strip_prefix(prompt.as_str()).and_then(|r| r.strip_suffix(self.render(&[]).as_str())) else {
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
            Self::ChatMl { .. } => reply.to_string(),
        };
        let stops = self.stop_strings();
        let ends: Vec<usize> = stops.iter().flat_map(|s| text.match_indices(s.as_str()).map(|(at, _)| at + s.len())).collect();
        match ends[..] {
            [end] => Ok(text[..end].to_string()),
            _ => bail!(Config, "the reply must hold the stop string {stops:?} exactly once, at its end (generation stops there)"),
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
            Self::ChatMl { .. } => {
                let name = if role == Role::System { "system" } else { "user" };
                out.push_str(&format!("{IM_START}{name}\n{content}{IM_END}\n"));
            }
        }
    }

    /// Append a tool result; consecutive results share one user turn.
    fn push_tool_response(&self, out: &mut String, content: &str, first: bool, last: bool) {
        let (open, close) = match self {
            Self::Plain { user, .. } => (user.trim_end().to_string(), "\n".to_string()),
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
            Self::Plain { assistant, .. } => {
                out.push_str(&format!("{assistant}{}", m.content));
                push_tool_calls(out, &m.content, &m.tool_calls);
                out.push_str(&self.reply_end());
                return;
            }
            Self::ChatMl { think } => *think,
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
            Self::ChatMl { .. } => format!("{IM_END}\n"),
        }
    }

    /// Append the text that starts an assistant reply.
    fn push_reply_prefix(&self, out: &mut String) {
        match self {
            Self::Plain { assistant, .. } => out.push_str(assistant),
            Self::ChatMl { think } => {
                out.push_str(&format!("{IM_START}assistant\n"));
                match think {
                    Thinking::Unsupported => {}
                    Thinking::Skip => out.push_str(EMPTY_THINK),
                    Thinking::Open => out.push_str(&format!("{THINK_OPEN}\n")),
                }
            }
        }
    }

    /// Text that ends a reply (never shown).
    pub fn stop_strings(&self) -> Vec<String> {
        match self {
            Self::Plain { user, .. } => vec![format!("\n{}", user.trim_end())],
            Self::ChatMl { .. } => vec![IM_END.to_string()],
        }
    }

    /// Token opening a turn (see [`crate::inference::GenerationConfig::checkpoint_before`]).
    pub fn turn_start(&self, tokenizer: &dyn Tokenizer) -> Option<u32> {
        match self {
            Self::Plain { .. } => None,
            Self::ChatMl { .. } => tokenizer.token_id(IM_START),
        }
    }

    /// Token ids that end a reply.
    pub fn stop_tokens(&self, tokenizer: &dyn Tokenizer) -> Vec<u32> {
        match self {
            Self::Plain { .. } => Vec::new(),
            Self::ChatMl { .. } => tokenizer.token_id(IM_END).into_iter().collect(),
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
fn push_tool_calls(out: &mut String, content: &str, calls: &[ToolCall]) {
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
    let c = &m.content;
    if !c.contains(THINK_CLOSE) {
        return (String::new(), c.clone());
    }
    let before = c.split(THINK_CLOSE).next().unwrap_or_default().trim_end_matches('\n');
    let reasoning = before.rsplit(THINK_OPEN).next().unwrap_or_default().trim_start_matches('\n');
    let content = c.rsplit(THINK_CLOSE).next().unwrap_or_default().trim_start_matches('\n');
    (reasoning.to_string(), content.to_string())
}

/// Index of the last user message that is a query rather than relayed tool
/// output (Qwen3's `last_query_index`), else of the last message.
fn last_query_index(messages: &[ChatMessage]) -> usize {
    let query =
        |m: &ChatMessage| m.role == Role::User && !(m.content.starts_with("<tool_response>") && m.content.ends_with("</tool_response>"));
    messages.iter().rposition(query).unwrap_or(messages.len().saturating_sub(1))
}
