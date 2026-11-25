//! Chat prompt templates.

use crate::tokenizer::Tokenizer;

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";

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

    /// Text of one user turn and the start of the reply. `system` is only
    /// used on the first turn; `after_reply` closes the previous reply when
    /// generation stopped at its end-of-turn token (which is not fed back).
    pub fn turn(&self, system: &str, first: bool, after_reply: bool, message: &str) -> String {
        let mut out = String::new();
        match self {
            Self::Plain { user, assistant } => {
                if first && !system.is_empty() {
                    out.push_str(system);
                    out.push('\n');
                }
                out.push_str(&format!("{user}{message}\n{assistant}"));
            }
            Self::ChatMl { think } => {
                if after_reply {
                    out.push_str(&format!("{IM_END}\n"));
                }
                if first && !system.is_empty() {
                    out.push_str(&format!("{IM_START}system\n{system}{IM_END}\n"));
                }
                out.push_str(&format!("{IM_START}user\n{message}{IM_END}\n{IM_START}assistant\n"));
                if !think {
                    out.push_str("<think>\n\n</think>\n\n");
                }
            }
        }
        out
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
