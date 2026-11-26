//! Chat prompt templates, tool calls and reasoning (`<think>`) extraction.

use crate::tokenizer::Tokenizer;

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
    /// `Open` (or `Skip` unless `think`) when the tokenizer knows `<think>`.
    pub fn detect(tokenizer: &dyn Tokenizer, think: bool) -> Self {
        match (tokenizer.token_id(THINK_OPEN).is_some(), think) {
            (false, _) => Self::Unsupported,
            (true, true) => Self::Open,
            (true, false) => Self::Skip,
        }
    }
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
    /// end-of-turn token, if generated, is not fed back).
    pub fn turn(&self, system: &str, first: bool, after_reply: bool, message: &str) -> String {
        let mut out = String::new();
        if after_reply && matches!(self, Self::ChatMl { .. }) {
            out.push_str(&format!("{IM_END}\n"));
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
                out.push('\n');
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
        out.push_str(&format!("{IM_END}\n"));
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

    /// Token opening a turn (see [`super::GenerationConfig::checkpoint_before`]).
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

/// Content of the system turn that lists `tools` (Hermes format).
fn tools_system(system: Option<&str>, tools: &[String]) -> String {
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
fn split_reasoning(m: &ChatMessage) -> (String, String) {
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

/// Pieces of a reply routed to the reasoning or to the visible answer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReplyParts {
    pub reasoning: String,
    pub content: String,
}

impl ReplyParts {
    /// Append the parts of a later piece.
    pub fn extend(&mut self, other: ReplyParts) {
        self.reasoning.push_str(&other.reasoning);
        self.content.push_str(&other.content);
    }

    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Not yet known whether the reply opens with `<think>`.
    Start,
    Reasoning,
    Content,
}

/// Streaming split of a reply into a leading `<think>…</think>` block and the
/// answer, as DeepSeek/vLLM report `reasoning_content` and `content`.
///
/// Text is consumed in arbitrary pieces; tags split across pieces are
/// recognised, and whitespace around the reasoning (and before the answer
/// that follows it) is dropped. Splitting the whole text at once or piece by
/// piece gives the same result. A disabled splitter passes everything
/// through as content.
#[derive(Debug, Clone)]
pub struct ReasoningSplitter {
    phase: Phase,
    /// Text not yet routed (a possible partial tag or trailing whitespace).
    pending: String,
    /// Drop leading whitespace of the current phase.
    trim_start: bool,
}

impl ReasoningSplitter {
    /// A splitter for replies that may open with `<think>` (`enabled`), or
    /// that pass everything through as content.
    pub fn new(enabled: bool) -> Self {
        Self { phase: if enabled { Phase::Start } else { Phase::Content }, pending: String::new(), trim_start: false }
    }

    /// Whether reasoning is split off at all.
    pub fn enabled(&self) -> bool {
        self.phase != Phase::Content || !self.pending.is_empty()
    }

    /// A splitter for replies whose prompt already opened the reasoning block.
    pub fn opened() -> Self {
        Self { phase: Phase::Reasoning, pending: String::new(), trim_start: true }
    }

    /// Route a new piece; returns what can be shown now.
    pub fn push(&mut self, piece: &str) -> ReplyParts {
        self.pending.push_str(piece);
        let mut out = ReplyParts::default();
        loop {
            if self.trim_start {
                let trimmed = self.pending.trim_start();
                if trimmed.is_empty() {
                    self.pending.clear();
                    return out;
                }
                self.pending = trimmed.to_string();
                self.trim_start = false;
            }
            match self.phase {
                Phase::Start => {
                    let head = self.pending.trim_start();
                    if let Some(rest) = head.strip_prefix(THINK_OPEN) {
                        self.pending = rest.to_string();
                        self.enter(Phase::Reasoning);
                    } else if THINK_OPEN.starts_with(head) {
                        return out;
                    } else {
                        self.phase = Phase::Content;
                    }
                }
                Phase::Reasoning => {
                    if let Some(end) = self.pending.find(THINK_CLOSE) {
                        out.reasoning.push_str(self.pending[..end].trim_end());
                        self.pending.drain(..end + THINK_CLOSE.len());
                        self.enter(Phase::Content);
                        continue;
                    }
                    // Hold back a possible partial closing tag and trailing whitespace.
                    let cut = self.pending.len() - partial_suffix(&self.pending, THINK_CLOSE);
                    let cut = self.pending[..cut].trim_end().len();
                    out.reasoning.extend(self.pending.drain(..cut));
                    return out;
                }
                Phase::Content => {
                    out.content.push_str(&std::mem::take(&mut self.pending));
                    return out;
                }
            }
        }
    }

    /// Flush text held back at the end of the reply.
    pub fn finish(&mut self) -> ReplyParts {
        let rest = std::mem::take(&mut self.pending);
        let mut out = ReplyParts::default();
        match self.phase {
            Phase::Reasoning => out.reasoning.push_str(rest.trim_end()),
            Phase::Content if self.trim_start => out.content.push_str(rest.trim_start()),
            Phase::Start | Phase::Content => out.content.push_str(&rest),
        }
        self.trim_start = false;
        out
    }

    /// Split a complete reply.
    pub fn split(enabled: bool, text: &str) -> ReplyParts {
        let mut s = Self::new(enabled);
        let mut parts = s.push(text);
        parts.extend(s.finish());
        parts
    }

    fn enter(&mut self, phase: Phase) {
        self.phase = phase;
        self.trim_start = true;
    }
}

/// Length of the longest suffix of `text` that is a proper prefix of `tag`.
fn partial_suffix(text: &str, tag: &str) -> usize {
    (1..tag.len().min(text.len() + 1)).rev().find(|&n| text.ends_with(&tag[..n])).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conversation() -> Vec<ChatMessage> {
        vec![
            ChatMessage::new(Role::System, "Be brief."),
            ChatMessage::new(Role::User, "hi"),
            ChatMessage::new(Role::Assistant, "Hello!"),
            ChatMessage::new(Role::User, "next"),
        ]
    }

    #[test]
    fn chatml_turns() {
        let t = ChatTemplate::ChatMl { think: Thinking::Skip };
        let first = t.turn("Be brief.", true, false, "hi");
        assert_eq!(
            first,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert!(t.turn("Be brief.", false, true, "next").starts_with("<|im_end|>\n<|im_start|>user\nnext"));
        let plain = ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() };
        assert_eq!(plain.turn("", true, false, "hi"), "User: hi\nAssistant:");
        assert_eq!(plain.stop_strings(), ["\nUser:"]);
    }

    #[test]
    fn render_matches_turns() {
        let mut msgs = conversation();
        for think in [Thinking::Unsupported, Thinking::Skip, Thinking::Open] {
            let t = ChatTemplate::ChatMl { think };
            assert_eq!(t.render(&msgs[..2]), t.turn("Be brief.", true, false, "hi"));
            // With reasoning, the generated reply continues the opened `<think>` block.
            let reply = if think == Thinking::Open { "Hmm.\n</think>\n\nHello!" } else { "Hello!" };
            msgs[2].reasoning = (think == Thinking::Open).then(|| "Hmm.".to_string());
            let replayed = t.turn("Be brief.", true, false, "hi") + reply + &t.turn("Be brief.", false, true, "next");
            assert_eq!(t.render(&msgs), replayed, "{think:?}");
        }
        msgs[2].reasoning = None;
        let plain = ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() };
        assert_eq!(plain.render(&msgs[..2]), plain.turn("Be brief.", true, false, "hi"));
        assert_eq!(plain.render(&msgs), "Be brief.\nUser: hi\nAssistant:Hello!\nUser: next\nAssistant:");
    }

    #[test]
    fn render_tool_results_and_empty_system() {
        let t = ChatTemplate::ChatMl { think: Thinking::Unsupported };
        let msgs = [ChatMessage::new(Role::System, ""), ChatMessage::new(Role::Tool, "42"), ChatMessage::new(Role::Tool, "7")];
        assert_eq!(
            t.render(&msgs),
            "<|im_start|>user\n<tool_response>\n42\n</tool_response>\n<tool_response>\n7\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(Role::parse("developer"), Some(Role::System));
        assert_eq!(Role::parse("robot"), None);
    }

    #[test]
    fn render_tools_and_calls() {
        let tools = [r#"{"type": "function", "function": {"name": "f"}}"#.to_string()];
        let mut call = ChatMessage::new(Role::Assistant, "");
        call.tool_calls =
            vec![ToolCall { name: "f".into(), arguments: "{}".into() }, ToolCall { name: "f".into(), arguments: r#"{"a": 1}"#.into() }];
        let msgs = [ChatMessage::new(Role::User, "go"), call, ChatMessage::new(Role::Tool, "ok")];
        let t = ChatTemplate::ChatMl { think: Thinking::Skip };
        let text = t.render_with_tools(&msgs, &tools);
        let expected = concat!(
            "<|im_start|>system\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n",
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            r#"{"type": "function", "function": {"name": "f"}}"#,
            "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n",
            "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n",
            "<|im_start|>user\ngo<|im_end|>\n",
            // Qwen3 lays out no reasoning block for an earlier assistant turn.
            "<|im_start|>assistant\n<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>\n",
            "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}}\n</tool_call><|im_end|>\n",
            "<|im_start|>user\n<tool_response>\nok\n</tool_response><|im_end|>\n",
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        );
        assert_eq!(text, expected);
        // A reasoning block in the content is taken apart.
        let mut m = ChatMessage::new(Role::Assistant, "<think>\nwhy\n</think>\n\nanswer");
        let open = ChatTemplate::ChatMl { think: Thinking::Open };
        assert_eq!(split_reasoning(&m), ("why".to_string(), "answer".to_string()));
        m.tool_calls = vec![ToolCall { name: "f".into(), arguments: "{}".into() }];
        let text = open.render_with_tools(&[m], &tools);
        assert!(text.ends_with("<|im_start|>assistant\n<think>\nwhy\n</think>\n\nanswer\n<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call><|im_end|>\n<|im_start|>assistant\n<think>\n"), "{text}");
    }

    #[test]
    fn reasoning_split_whole_and_streamed() {
        let text = "<think>\nLet me see.\n</think>\n\nThe answer is 4.";
        let expected = ReplyParts { reasoning: "Let me see.".into(), content: "The answer is 4.".into() };
        assert_eq!(ReasoningSplitter::split(true, text), expected);
        // Any split into pieces, including inside tags, gives the same result.
        for step in 1..=4 {
            let mut s = ReasoningSplitter::new(true);
            let mut parts = ReplyParts::default();
            let chars: Vec<char> = text.chars().collect();
            for piece in chars.chunks(step) {
                parts.extend(s.push(&piece.iter().collect::<String>()));
            }
            parts.extend(s.finish());
            assert_eq!(parts, expected, "pieces of {step}");
        }
    }

    #[test]
    fn reasoning_split_edge_cases() {
        assert_eq!(ReasoningSplitter::split(true, "Plain answer"), ReplyParts { reasoning: "".into(), content: "Plain answer".into() });
        assert_eq!(ReasoningSplitter::split(true, "<think>cut off"), ReplyParts { reasoning: "cut off".into(), content: "".into() });
        assert_eq!(ReasoningSplitter::split(true, "<thi"), ReplyParts { reasoning: "".into(), content: "<thi".into() });
        assert_eq!(ReasoningSplitter::split(false, "<think>x</think>y").content, "<think>x</think>y");
        let mut s = ReasoningSplitter::new(true);
        assert!(s.push("<think>ab</thi").reasoning == "ab");
        assert_eq!(s.push("nk>c").content, "c");
        assert_eq!(partial_suffix("ab</th", THINK_CLOSE), 4);
        assert_eq!(partial_suffix("x", THINK_CLOSE), 0);
    }
}
