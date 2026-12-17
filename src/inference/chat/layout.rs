//! The prompt layout a user picks: a template, or detection from the
//! tokenizer, and the prefixes of the plain one.

use serde::{Deserialize, Serialize};

use super::{ChatTemplate, Thinking};
use crate::tokenizer::Tokenizer;

/// A prompt template, or detection from the tokenizer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TemplateKind {
    /// ChatML when the tokenizer has its markers, else plain.
    #[default]
    Auto,
    /// ChatML.
    Chatml,
    /// The plain user/assistant prefixes.
    Plain,
}

/// How conversations are laid out as prompts, before the tokenizer is known.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Layout {
    pub template: TemplateKind,
    /// User prefix of the plain template.
    pub user_prefix: String,
    /// Assistant prefix of the plain template.
    pub assistant_prefix: String,
    /// Let models that reason (`<think>`) do so; else an empty reasoning
    /// block is pre-filled.
    pub think: bool,
}

impl Default for Layout {
    fn default() -> Self {
        let (user_prefix, assistant_prefix) = (Self::USER_PREFIX.into(), Self::ASSISTANT_PREFIX.into());
        Self { template: TemplateKind::Auto, user_prefix, assistant_prefix, think: false }
    }
}

impl Layout {
    /// Default user prefix of the plain template.
    pub const USER_PREFIX: &'static str = "User: ";
    /// Default assistant prefix of the plain template.
    pub const ASSISTANT_PREFIX: &'static str = "Assistant:";

    /// The template for `tokenizer`.
    pub fn resolve(&self, tokenizer: &dyn Tokenizer) -> ChatTemplate {
        let plain = ChatTemplate::Plain { user: self.user_prefix.clone(), assistant: self.assistant_prefix.clone() };
        match self.template {
            TemplateKind::Auto => ChatTemplate::detect(tokenizer, self.think, plain),
            TemplateKind::Plain => plain,
            TemplateKind::Chatml => ChatTemplate::ChatMl { think: Thinking::detect(tokenizer, self.think) },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::qwen_like_tokenizer_json;
    use crate::tokenizer::{CharTokenizer, HfBpeTokenizer};

    #[test]
    fn layouts_resolve_against_the_tokenizer() {
        let chatml = HfBpeTokenizer::from_tokenizer_json(&qwen_like_tokenizer_json()).unwrap();
        let chars = CharTokenizer::from_text("abc");
        let plain = ChatTemplate::Plain { user: Layout::USER_PREFIX.into(), assistant: Layout::ASSISTANT_PREFIX.into() };
        let auto = Layout::default();
        assert_eq!(auto.resolve(&chars), plain);
        assert!(matches!(auto.resolve(&chatml), ChatTemplate::ChatMl { .. }));
        let forced = Layout { template: TemplateKind::Plain, user_prefix: "Q: ".into(), ..Layout::default() };
        assert_eq!(forced.resolve(&chatml), ChatTemplate::Plain { user: "Q: ".into(), assistant: Layout::ASSISTANT_PREFIX.into() });
        let chatml_kind = Layout { template: TemplateKind::Chatml, ..Layout::default() };
        assert_eq!(chatml_kind.resolve(&chars), ChatTemplate::ChatMl { think: Thinking::Unsupported });
        assert_eq!(serde_json::to_value(TemplateKind::Chatml).unwrap(), "chatml");
    }
}
