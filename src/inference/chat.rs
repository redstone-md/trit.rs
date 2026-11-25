//! Chat prompt templates and reasoning (`<think>`) extraction.

use crate::tokenizer::Tokenizer;

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
/// Pre-filled reasoning block that makes Qwen3 answer directly.
const EMPTY_THINK: &str = "<think>\n\n</think>\n\n";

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

/// One message of a conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into() }
    }
}

/// How a conversation is laid out as text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatTemplate {
    /// `{user}{message}\n{assistant}` turns; replies end at the next user prefix.
    Plain { user: String, assistant: String },
    /// ChatML (Qwen, many others): `<|im_start|>role\n…<|im_end|>`. Without
    /// `think`, Qwen3's reasoning block is pre-filled empty.
    ChatMl { think: bool },
}

impl ChatTemplate {
    /// ChatML when the tokenizer knows its markers, else `fallback`.
    pub fn detect(tokenizer: &dyn Tokenizer, think: bool, fallback: Self) -> Self {
        if tokenizer.token_id(IM_START).is_some() && tokenizer.token_id(IM_END).is_some() {
            Self::ChatMl { think }
        } else {
            fallback
        }
    }

    /// Whether replies may open with a `<think>…</think>` reasoning block
    /// (see [`ReasoningSplitter`]).
    pub fn reasoning(&self) -> bool {
        matches!(self, Self::ChatMl { think: true })
    }

    /// Text of one user turn and the start of the reply. `system` is only
    /// used on the first turn; `after_reply` closes the previous reply (its
    /// end-of-turn token, if generated, is not fed back).
    pub fn turn(&self, system: &str, first: bool, after_reply: bool, message: &str) -> String {
        let mut out = String::new();
        if after_reply && matches!(self, Self::ChatMl { .. }) {
            out.push_str(&format!("{IM_END}\n"));
        }
        if first {
            self.push_message(&mut out, &ChatMessage::new(Role::System, system));
        }
        self.push_message(&mut out, &ChatMessage::new(Role::User, message));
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
        let mut out = String::new();
        for m in messages {
            self.push_message(&mut out, m);
        }
        self.push_reply_prefix(&mut out);
        out
    }

    /// Append one complete message.
    fn push_message(&self, out: &mut String, m: &ChatMessage) {
        if m.role == Role::System && m.content.is_empty() {
            return;
        }
        match self {
            Self::Plain { user, assistant } => {
                let prefix = match m.role {
                    Role::System => "",
                    Role::User | Role::Tool => user,
                    Role::Assistant => assistant,
                };
                out.push_str(&format!("{prefix}{}\n", m.content));
            }
            Self::ChatMl { .. } => match m.role {
                Role::System => out.push_str(&format!("{IM_START}system\n{}{IM_END}\n", m.content)),
                Role::User => out.push_str(&format!("{IM_START}user\n{}{IM_END}\n", m.content)),
                Role::Tool => out.push_str(&format!("{IM_START}user\n<tool_response>\n{}\n</tool_response>{IM_END}\n", m.content)),
                Role::Assistant => {
                    self.push_reply_prefix(out);
                    out.push_str(&format!("{}{IM_END}\n", m.content));
                }
            },
        }
    }

    /// Append the text that starts an assistant reply.
    fn push_reply_prefix(&self, out: &mut String) {
        match self {
            Self::Plain { assistant, .. } => out.push_str(assistant),
            Self::ChatMl { think } => {
                out.push_str(&format!("{IM_START}assistant\n"));
                if !think {
                    out.push_str(EMPTY_THINK);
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

    /// Token ids that end a reply.
    pub fn stop_tokens(&self, tokenizer: &dyn Tokenizer) -> Vec<u32> {
        match self {
            Self::Plain { .. } => Vec::new(),
            Self::ChatMl { .. } => tokenizer.token_id(IM_END).into_iter().collect(),
        }
    }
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
    pub fn new(enabled: bool) -> Self {
        Self { phase: if enabled { Phase::Start } else { Phase::Content }, pending: String::new(), trim_start: false }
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
        let t = ChatTemplate::ChatMl { think: false };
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
        let msgs = conversation();
        for think in [false, true] {
            let t = ChatTemplate::ChatMl { think };
            assert_eq!(t.render(&msgs[..2]), t.turn("Be brief.", true, false, "hi"));
            let replayed = t.turn("Be brief.", true, false, "hi") + "Hello!" + &t.turn("Be brief.", false, true, "next");
            assert_eq!(t.render(&msgs), replayed);
        }
        let plain = ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() };
        assert_eq!(plain.render(&msgs[..2]), plain.turn("Be brief.", true, false, "hi"));
        assert_eq!(plain.render(&msgs), "Be brief.\nUser: hi\nAssistant:Hello!\nUser: next\nAssistant:");
    }

    #[test]
    fn render_tools_and_empty_system() {
        let t = ChatTemplate::ChatMl { think: true };
        let msgs = [ChatMessage::new(Role::System, ""), ChatMessage::new(Role::Tool, "42")];
        assert_eq!(t.render(&msgs), "<|im_start|>user\n<tool_response>\n42\n</tool_response><|im_end|>\n<|im_start|>assistant\n");
        assert_eq!(Role::parse("developer"), Some(Role::System));
        assert_eq!(Role::parse("robot"), None);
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
