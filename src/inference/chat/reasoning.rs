//! Streaming extraction of a reply's leading `<think>` reasoning block.

use super::{partial_suffix, THINK_CLOSE, THINK_OPEN};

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
