//! Text given to a command: the prompt of `trit generate`, and the messages
//! and commands of `trit chat`.

use std::io::{BufRead, IsTerminal, Read, Write};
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

/// What a chat is told next.
#[derive(Debug, PartialEq, Eq)]
pub enum Input {
    Message(String),
    Exit,
    Reset,
    Help,
    /// Attach the image at this path to the next message.
    Image(String),
    /// Something that cannot be followed, and what to say about it.
    Refused(String),
    /// An empty line.
    Nothing,
}

/// Opens and closes a message of several lines.
const BLOCK: &str = "\"\"\"";

impl Input {
    /// The meaning of a whole `line` (without surrounding whitespace) that
    /// opens no block. Only a single word such as `/reset` is a command, so
    /// that paths and sentences starting with `/` are messages.
    fn parse(line: &str) -> Self {
        if line.is_empty() {
            return Self::Nothing;
        }
        let Some(rest) = line.strip_prefix('/') else { return Self::Message(line.into()) };
        if rest.starts_with('/') {
            return Self::Message(rest.into());
        }
        if let Some(path) = rest.strip_prefix("image ") {
            return Self::Image(path.trim().into());
        }
        if rest.is_empty() || !rest.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
            return Self::Message(line.into());
        }
        match rest {
            "exit" | "quit" => Self::Exit,
            "reset" => Self::Reset,
            "help" => Self::Help,
            "image" => Self::Refused("usage: /image <path>".into()),
            _ => Self::Refused(format!("unknown command {line}: /help lists them, /{line} sends it as a message")),
        }
    }
}

/// The lines a chat reads, with a marker before each on a terminal.
pub struct ChatInput<R> {
    lines: R,
    /// Whether a person is typing: print the markers.
    pub terminal: bool,
}

impl<R: BufRead> ChatInput<R> {
    pub fn new(lines: R, terminal: bool) -> Self {
        Self { lines, terminal }
    }

    /// The next message or command, `None` at the end of the input.
    pub fn next(&mut self) -> Result<Option<Input>> {
        self.mark("\n> ")?;
        let Some((line, valid)) = self.line()? else { return Ok(None) };
        let line = line.trim();
        match line.strip_prefix(BLOCK) {
            Some(first) => self.block(first, valid).map(Some),
            None if !valid => Ok(Some(not_utf8())),
            None => Ok(Some(Input::parse(line))),
        }
    }

    /// The message of a block whose first line goes on with `first`, `valid`
    /// if that line is UTF-8: every line as it is, up to one that ends with
    /// the closing quotes. Where nothing follows the opening quotes, the
    /// closing ones must make up a line too, without spaces before them:
    /// pasted code has lines that end with such quotes.
    fn block(&mut self, first: &str, mut valid: bool) -> Result<Input> {
        let alone = first.is_empty();
        let mut text = String::new();
        let mut line = (!alone).then(|| first.to_string());
        loop {
            if let Some(line) = &line {
                let end = line.trim_end().strip_suffix(BLOCK).filter(|rest| !alone || rest.is_empty());
                text.push_str(end.unwrap_or(line));
                if end.is_some() {
                    break;
                }
                text.push('\n');
            }
            self.mark("... ")?;
            let Some((next, utf8)) = self.line()? else {
                return Ok(Input::Refused(format!("the input ends inside a {BLOCK} block; not sent")));
            };
            valid &= utf8;
            line = Some(next);
        }
        // The closing quotes may stand on a line of their own.
        let text = text.strip_suffix('\n').unwrap_or(&text);
        Ok(match text.trim().is_empty() {
            _ if !valid => not_utf8(),
            true => Input::Nothing,
            false => Input::Message(text.into()),
        })
    }

    /// The next line without its end, and whether it is UTF-8 (what is not
    /// is replaced, which leaves the quotes of a block recognisable).
    fn line(&mut self) -> Result<Option<(String, bool)>> {
        let mut bytes = Vec::new();
        if self.lines.read_until(b'\n', &mut bytes)? == 0 {
            return Ok(None);
        }
        while bytes.last().is_some_and(|b| b"\r\n".contains(b)) {
            bytes.pop();
        }
        let line = String::from_utf8_lossy(&bytes);
        Ok(Some((line.into_owned(), std::str::from_utf8(&bytes).is_ok())))
    }

    fn mark(&self, marker: &str) -> Result<()> {
        if self.terminal {
            print!("{marker}");
            std::io::stdout().flush()?;
        }
        Ok(())
    }
}

fn not_utf8() -> Input {
    Input::Refused("the message is not valid UTF-8; not sent".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(input: &[u8]) -> Vec<Input> {
        let mut input = ChatInput::new(input, false);
        std::iter::from_fn(|| input.next().unwrap()).collect()
    }

    fn message(text: &str) -> Input {
        Input::Message(text.into())
    }

    #[test]
    fn only_single_words_after_a_slash_are_commands() {
        assert_eq!(read(b"/exit\n/quit\n /reset \n/help"), [Input::Exit, Input::Exit, Input::Reset, Input::Help]);
        for text in ["hi", "/etc/hosts", "/reset it please", "/", "/?", "1 / 2", "a /reset"] {
            assert_eq!(Input::parse(text), message(text));
        }
        assert_eq!(read(b"//reset\n//\n// note"), [message("/reset"), message("/"), message("/ note")]);
        assert_eq!(read(b"/image a b.png\n\n"), [Input::Image("a b.png".into()), Input::Nothing]);
        for unknown in ["/rset", "/Reset", "/image", "/no-such_1"] {
            let Input::Refused(why) = Input::parse(unknown) else { panic!("{unknown} was accepted") };
            assert!(why.contains(unknown), "{why}");
        }
    }

    #[test]
    fn blocks_keep_their_lines_as_they_are() {
        let block = b"\"\"\"\r\nfn a() {\r\n    /exit\n\n}  \n\"\"\"\nnext";
        assert_eq!(read(block), [message("fn a() {\n    /exit\n\n}  "), message("next")]);
        assert_eq!(read(b"\"\"\"a\n b\"\"\" \n"), [message("a\n b")]);
        assert_eq!(read(b"\"\"\"a \"\"\" b\n\"\"\"\n"), [message("a \"\"\" b")]);
        assert_eq!(read(b"\"\"\"one\"\"\"\n\"\"\"\"\"\"\n\"\"\"\n\n\"\"\""), [message("one"), Input::Nothing, Input::Nothing]);
        // Quotes alone on a line are closed by such a line only, so that code may hold docstrings.
        let code = "def f():\n    \"\"\"One line.\"\"\"\n    \"\"\"\n    More.\n    \"\"\"\n    return 1";
        assert_eq!(read(format!("\"\"\"\n{code}\n\"\"\" \n/exit\n").as_bytes()), [message(code), Input::Exit]);
        assert!(matches!(&read(b"\"\"\"\nhalf")[..], [Input::Refused(why)] if why.contains("not sent")));
    }

    #[test]
    fn messages_that_are_not_utf8_are_skipped() {
        let refused = |input: &Input| matches!(input, Input::Refused(why) if why.contains("UTF-8"));
        let inputs = read(b"Hi \xff\xfe there\n  second \n\"\"\"\na\n\xff\nb\n\"\"\"\nthird");
        assert!(refused(&inputs[0]) && refused(&inputs[2]), "{inputs:?}");
        assert_eq!((&inputs[1], &inputs[3], inputs.len()), (&message("second"), &message("third"), 4));
        // Also where the line opens or closes a block.
        for block in [&b"\"\"\"a\xff\ntwo\n\"\"\"\nnext"[..], b"\"\"\"a\ntwo \xff\"\"\"\nnext", b"\"\"\"a\xe2\"\"\"\nnext"] {
            let inputs = read(block);
            assert!(refused(&inputs[0]) && inputs[1..] == [message("next")], "{inputs:?}");
        }
    }

    #[test]
    fn a_piped_prompt_loses_one_line_end() {
        for (input, want) in [("a", "a"), ("a\n", "a"), ("a\r\n", "a"), ("a\n\n", "a\n"), ("\n", ""), (" a ", " a ")] {
            assert_eq!(piped_prompt(input.as_bytes()).unwrap(), want, "{input:?}");
        }
        assert!(piped_prompt(&b"\xff"[..]).is_err());
    }
}
