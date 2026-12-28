//! Chat template flags: the prompt layout and the reasoning choice.

use clap::Args;

use trit::inference::{ChatTemplate, Layout, TemplateKind};
use trit::tokenizer::Tokenizer;

/// Chat template choice.
#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum TemplateArg {
    Auto,
    Plain,
    Chatml,
}

/// Prompt layout flags: the template, and the prefixes of the plain one.
#[derive(Args, Clone)]
pub struct LayoutArgs {
    /// User prefix of the plain template.
    #[arg(long, default_value = Layout::USER_PREFIX)]
    pub user_prefix: String,
    /// Assistant prefix of the plain template.
    #[arg(long, default_value = Layout::ASSISTANT_PREFIX)]
    pub assistant_prefix: String,
    /// Prompt layout: ChatML when the tokenizer has its markers, else that of
    /// Falcon3 or BitNet when the model carries their chat template, else the
    /// plain user/assistant prefixes (these too when a prefix is given).
    #[arg(long, value_enum, default_value_t = TemplateArg::Auto)]
    pub template: TemplateArg,
}

impl LayoutArgs {
    /// The selected layout; in ChatML, models whose tokenizer knows
    /// `<think>` reason first if `think`, else an empty reasoning block is
    /// pre-filled.
    pub fn layout(&self, think: bool) -> Layout {
        let template = match self.template {
            TemplateArg::Auto => TemplateKind::Auto,
            TemplateArg::Plain => TemplateKind::Plain,
            TemplateArg::Chatml => TemplateKind::Chatml,
        };
        Layout { template, user_prefix: self.user_prefix.clone(), assistant_prefix: self.assistant_prefix.clone(), think }
    }

    /// The selected template (`auto` inspects `tokenizer`; see [`LayoutArgs::layout`]).
    pub fn resolve(&self, tokenizer: &dyn Tokenizer, think: bool) -> ChatTemplate {
        self.layout(think).resolve(tokenizer)
    }
}

/// Chat prompt layout flags.
#[derive(Args, Clone)]
pub struct TemplateArgs {
    #[command(flatten)]
    pub layout: LayoutArgs,
    /// Skip Qwen3-style reasoning: pre-fill an empty `<think>` block (the
    /// layout of Ternary-Bonsai's chat template, also chosen by default when
    /// the model's own template, kept from its GGUF or HuggingFace source,
    /// does so; `.trit` files converted by earlier versions keep no template,
    /// so pass this flag for Bonsai ones or convert them again). Otherwise
    /// models whose tokenizer knows `<think>` reason first (`<think>\n` is
    /// pre-filled, the layout of Maple's chat template).
    #[arg(long)]
    pub no_think: bool,
}

impl TemplateArgs {
    /// Whether every flag keeps its default value.
    pub fn is_default(&self) -> bool {
        let l = &self.layout;
        let given = (l.user_prefix.as_str(), l.assistant_prefix.as_str(), l.template, self.no_think);
        given == (Layout::USER_PREFIX, Layout::ASSISTANT_PREFIX, TemplateArg::Auto, false)
    }

    /// The selected template (`auto` inspects `tokenizer`), with a note on
    /// stderr when it pre-fills reasoning without knowing that the model does.
    pub fn resolve(&self, tokenizer: &dyn Tokenizer) -> ChatTemplate {
        let layout = self.layout.layout(!self.no_think);
        let template = layout.resolve(tokenizer);
        if layout.picks_foreign(&template, tokenizer) {
            let used = match &template {
                ChatTemplate::Plain { .. } => format!("`{}` and `{}` lines", layout.user_prefix.trim(), layout.assistant_prefix.trim()),
                ChatTemplate::QwenXml { .. } => "ChatML with the tool prompt of Qwen3.5".to_string(),
                _ => "ChatML".to_string(),
            };
            eprintln!(
                "note: the model carries a chat template that trit does not know; conversations are laid out as {used}, which the model \
                 may not have been trained on (--template, --user-prefix and --assistant-prefix change that)"
            );
        }
        if template.reasoning_is_guessed(tokenizer) {
            eprintln!(
                "note: replies start with reasoning (`<think>`), but the model's own chat template is unknown (`.trit` files \
                 converted by earlier versions keep none): pass --no-think for models that answer straight away, such as \
                 Ternary-Bonsai, whose tool calls otherwise end up in the reasoning, or convert the model again"
            );
        }
        template
    }
}
