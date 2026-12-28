//! Chat templates that only put marks around the messages, as a table:
//! families whose tokenizers lack the ChatML tokens.

use super::Role;
use crate::tokenizer::Tokenizer;

/// A chat template made of marks around the messages of each role.
#[derive(Debug, PartialEq, Eq)]
pub struct Marks {
    pub name: &'static str,
    /// Pieces of the model's own (Jinja) chat template that tell it apart.
    source: &'static [&'static str],
    /// What stands before and after a message.
    system: [&'static str; 2],
    user: [&'static str; 2],
    pub(super) assistant: [&'static str; 2],
    /// The end-of-turn token, which ends a reply.
    pub(super) stop: &'static str,
    /// Messages lose the white space around them.
    trims: bool,
}

/// The templates known, read from the models' `tokenizer_config.json`.
static KNOWN: [Marks; 2] = [
    Marks {
        name: "Falcon3",
        source: &[r"'<|user|>\n' + message['content'] + '\n'", r"'<|assistant|>\n' + message['content'] + eos_token + '\n'"],
        system: ["<|system|>\n", "\n"],
        user: ["<|user|>\n", "\n"],
        assistant: ["<|assistant|>\n", "<|endoftext|>\n"],
        stop: "<|endoftext|>",
        trims: false,
    },
    Marks {
        name: "BitNet",
        source: &["message['role'] | capitalize + ': '+ message['content'] | trim + '<|eot_id|>'"],
        system: ["System: ", "<|eot_id|>"],
        user: ["User: ", "<|eot_id|>"],
        assistant: ["Assistant: ", "<|eot_id|>"],
        stop: "<|eot_id|>",
        trims: true,
    },
];

impl Marks {
    /// The marks of the model's own chat template, if it is one of the table.
    pub fn detect(tokenizer: &dyn Tokenizer) -> Option<&'static Self> {
        let template = tokenizer.chat_template()?;
        KNOWN.iter().find(|m| m.source.iter().all(|s| template.contains(s)) && tokenizer.token_id(m.stop).is_some())
    }

    /// What stands before and after a message of `role` (tool results are
    /// shown as user input).
    pub(super) fn around(&self, role: Role) -> [&'static str; 2] {
        match role {
            Role::System => self.system,
            Role::User | Role::Tool => self.user,
            Role::Assistant => self.assistant,
        }
    }

    /// The text of a message as the template shows it.
    pub(super) fn text<'a>(&self, content: &'a str) -> &'a str {
        if self.trims {
            content.trim()
        } else {
            content
        }
    }
}
