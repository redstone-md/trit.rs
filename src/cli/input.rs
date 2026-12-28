//! Text given to a command: the prompt of `trit generate`.

use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};

use clap::Args;

use trit::storage::read_text;
use trit::{bail, Result, TritError};

/// Where the prompt comes from.
#[derive(Args)]
pub struct PromptArgs {
    /// Prompt text, as with --prompt.
    #[arg(value_name = "PROMPT", conflicts_with_all = ["prompt", "file"])]
    pub text: Option<String>,
    /// Prompt text. Without any prompt, standard input is read when it is
    /// piped (its last line end is dropped).
    #[arg(short, long, value_name = "TEXT", conflicts_with = "file")]
    pub prompt: Option<String>,
    /// Read the prompt from a file (`-`: standard input).
    #[arg(short = 'f', long)]
    pub file: Option<PathBuf>,
}

impl PromptArgs {
    /// The prompt. Only one given as text may be empty (to generate from
    /// nothing): an empty file or input is a mistake, as is a terminal that
    /// nobody asked to read.
    pub fn read(&self) -> Result<String> {
        if let Some(text) = self.text.as_ref().or(self.prompt.as_ref()) {
            return Ok(text.clone());
        }
        let stdin = std::io::stdin();
        let prompt = match &self.file {
            Some(file) if file != Path::new("-") => read_text(file)?,
            None if stdin.is_terminal() => String::new(),
            _ => piped_prompt(stdin.lock())?,
        };
        if prompt.is_empty() {
            bail!(Config, "no prompt: pass -p TEXT, -f FILE or pipe text");
        }
        Ok(prompt)
    }
}

/// All of `input` but its last line end, which `echo` and editors add.
fn piped_prompt(mut input: impl Read) -> Result<String> {
    let mut bytes = Vec::new();
    input.read_to_end(&mut bytes)?;
    let mut text = String::from_utf8(bytes).map_err(|_| TritError::config("the prompt on standard input is not valid UTF-8"))?;
    if text.ends_with('\n') {
        text.pop();
        if text.ends_with('\r') {
            text.pop();
        }
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_piped_prompt_loses_one_line_end() {
        for (input, want) in [("a", "a"), ("a\n", "a"), ("a\r\n", "a"), ("a\n\n", "a\n"), ("\n", ""), (" a ", " a ")] {
            assert_eq!(piped_prompt(input.as_bytes()).unwrap(), want, "{input:?}");
        }
        assert!(piped_prompt(&b"\xff"[..]).is_err());
    }
}
