//! Whether and how a model reasons (`<think>`) before it answers: what its
//! chat template does, and what a request asks for.

use super::{ReasoningSplitter, EMPTY_THINK, IM_START, THINK_OPEN};
use crate::tokenizer::Tokenizer;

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
    /// or when the model's own chat template pre-fills an empty reasoning
    /// block, be it always (Ternary-Bonsai's: the model was trained to
    /// answer straight away, and an open block makes it write even its tool
    /// calls into the reasoning) or unless asked to think (Ternary-Bonsai-2-2B's).
    pub fn detect(tokenizer: &dyn Tokenizer, think: bool) -> Self {
        let skips = tokenizer.chat_template().is_some_and(|t| prefills_empty_think(t) || thinks_on_demand(t));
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

/// Whether the start of the reply in a chat template opens a reasoning block
/// only when `enable_thinking` is set (Ternary-Bonsai-2-2B's).
fn thinks_on_demand(template: &str) -> bool {
    let start = template.rfind("add_generation_prompt").map_or("", |at| &template[at..]);
    start.contains("enable_thinking is defined and enable_thinking is true")
}

/// How much a model that knows levels of reasoning is asked to do of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    Low,
    Medium,
    High,
}

/// What a request says about reasoning.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ThinkingChoice {
    /// Reason or not (`None`: as the server does by default).
    pub enabled: Option<bool>,
    pub effort: Option<Effort>,
}

/// How a reply starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplyStart {
    pub think: Thinking,
    /// `None`: the default of the model.
    pub effort: Option<Effort>,
}

impl ReplyStart {
    /// What `choice` makes of the default `think`. Models without reasoning,
    /// and those whose own chat template never opens it, stay as they are.
    pub fn chosen(think: Thinking, tokenizer: &dyn Tokenizer, choice: ThinkingChoice) -> Self {
        let think = match (think, choice.enabled) {
            (Thinking::Unsupported, _) | (_, None) => think,
            (_, Some(true)) if !tokenizer.chat_template().is_some_and(prefills_empty_think) => Thinking::Open,
            _ => Thinking::Skip,
        };
        Self { think, effort: choice.effort }
    }

    /// Whether the reply starts inside a `<think>` reasoning block.
    pub fn reasoning(&self) -> bool {
        self.think == Thinking::Open
    }

    /// Splitter of the reasoning and the answer of the reply.
    pub fn splitter(&self) -> ReasoningSplitter {
        if self.reasoning() {
            ReasoningSplitter::opened()
        } else {
            ReasoningSplitter::new(false)
        }
    }

    /// The text that starts the reply in ChatML.
    pub(super) fn chatml(&self) -> String {
        let block = match self.think {
            Thinking::Unsupported => String::new(),
            Thinking::Skip => EMPTY_THINK.to_string(),
            Thinking::Open => format!("{THINK_OPEN}\n"),
        };
        format!("{IM_START}assistant\n{block}")
    }
}
