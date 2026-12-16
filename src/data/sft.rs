//! Supervised fine-tuning data: prompt/completion examples read from JSON
//! Lines.

use std::path::Path;

use serde_json::Value;

use super::{Dataset, Example};
use crate::inference::server::api::ChatRequest;
use crate::inference::{ChatMessage, ChatTemplate};
use crate::tokenizer::Tokenizer;
use crate::{bail, Result, TritError};

/// One line of a fine-tuning file.
#[derive(Debug, Clone, PartialEq)]
pub enum SftRecord {
    /// `{"messages": [..], "tools": [..]}` (`tools` optional): an OpenAI
    /// chat conversation laid out with the chat template, with the tool
    /// definitions as the template writes them. The last message is the
    /// assistant reply to learn; the messages before it are the prompt.
    Chat { messages: Vec<ChatMessage>, tools: Vec<String> },
    /// `{"prompt": "..", "completion": ".."}`: text encoded as it is (no
    /// template and no end-of-turn marker are added).
    Text { prompt: String, completion: String },
    /// `{"prompt_ids": [..], "completion_ids": [..]}`: token ids taken as
    /// they are (e.g. sampled replies, their stop token included).
    Ids { prompt: Vec<u32>, completion: Vec<u32> },
}

impl SftRecord {
    /// Parse one JSON line.
    pub fn parse(line: &str) -> Result<Self> {
        let body: Value = serde_json::from_str(line)?;
        if !body.is_object() {
            bail!(Config, "a record must be a JSON object");
        }
        if !body["messages"].is_null() {
            let request = ChatRequest::parse(line.as_bytes(), &body)?;
            if !request.images.is_empty() {
                bail!(Config, "images are not supported in fine-tuning data");
            }
            let tools = request.rendered_tools();
            return Ok(Self::Chat { messages: request.messages, tools });
        }
        if !body["prompt_ids"].is_null() || !body["completion_ids"].is_null() {
            return Ok(Self::Ids { prompt: ids(&body, "prompt_ids")?, completion: ids(&body, "completion_ids")? });
        }
        match (body["prompt"].as_str(), body["completion"].as_str()) {
            (Some(prompt), Some(completion)) => Ok(Self::Text { prompt: prompt.into(), completion: completion.into() }),
            _ => bail!(Config, "expected \"messages\", \"prompt\" and \"completion\" strings, or \"prompt_ids\" and \"completion_ids\""),
        }
    }

    /// The example of this record; text records need an `encoder`.
    pub fn encode(&self, encoder: Option<&SftEncoder<'_>>) -> Result<Example> {
        let encoder = || encoder.ok_or_else(|| TritError::config("text records need a tokenizer"));
        let example = match self {
            Self::Chat { messages, tools } => encoder()?.encode_chat(messages, tools)?,
            Self::Text { prompt, completion } => encoder()?.encode(prompt, completion)?,
            Self::Ids { prompt, completion } => Example::new(prompt, completion),
        };
        if example.num_supervised() == 0 {
            bail!(Config, "nothing to learn: the completion is empty (or one token without a prompt)");
        }
        Ok(example)
    }
}

/// The `u32` array `body[key]`.
fn ids(body: &Value, key: &str) -> Result<Vec<u32>> {
    let bad = || TritError::config(format!("\"{key}\" must be an array of token ids"));
    let items = body[key].as_array().ok_or_else(bad)?;
    items.iter().map(|v| v.as_u64().and_then(|id| u32::try_from(id).ok()).ok_or_else(bad)).collect()
}

/// `e` as a configuration error about `at` (a file or a line).
fn located(at: impl std::fmt::Display, e: TritError) -> TritError {
    match e {
        TritError::Config(m) => TritError::config(format!("{at}: {m}")),
        other => TritError::config(format!("{at}: {other}")),
    }
}

/// Turns text records into token ids: conversations are laid out with the
/// chat template, prompt and completion are encoded separately (as the
/// prompt is at inference, the completion then being generated).
pub struct SftEncoder<'a> {
    tokenizer: &'a dyn Tokenizer,
    template: ChatTemplate,
}

impl<'a> SftEncoder<'a> {
    /// Encode with `tokenizer`, laying out conversations with `template`.
    pub fn new(tokenizer: &'a dyn Tokenizer, template: ChatTemplate) -> Self {
        Self { tokenizer, template }
    }

    /// Example of a prompt and its completion; an empty prompt starts from
    /// end-of-text (see [`Tokenizer::encode_prompt`]).
    pub fn encode(&self, prompt: &str, completion: &str) -> Result<Example> {
        Ok(Example::new(&self.tokenizer.encode_prompt(prompt)?, &self.tokenizer.encode(completion)))
    }

    /// Example of a conversation whose last message is the reply to learn
    /// (see [`ChatTemplate::split_reply`]).
    pub fn encode_chat(&self, messages: &[ChatMessage], tools: &[String]) -> Result<Example> {
        let (prompt, reply) = self.template.split_reply(messages, tools)?;
        self.encode(&prompt, &reply)
    }
}

/// Fine-tuning examples in memory.
#[derive(Debug, Clone, Default)]
pub struct SftDataset {
    examples: Vec<Example>,
}

impl SftDataset {
    /// A dataset of `examples` (e.g. sampled replies, as token ids).
    pub fn from_examples(examples: Vec<Example>) -> Self {
        Self { examples }
    }

    /// Read a JSON Lines file of [`SftRecord`]s (blank lines are skipped).
    pub fn open(path: impl AsRef<Path>, encoder: Option<&SftEncoder<'_>>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| located(path.display(), e.into()))?;
        Self::parse(&text, encoder).map_err(|e| located(path.display(), e))
    }

    /// Examples of the JSON lines of `text`; errors name the line.
    pub fn parse(text: &str, encoder: Option<&SftEncoder<'_>>) -> Result<Self> {
        let examples = text
            .lines()
            .enumerate()
            .filter(|(_, line)| !line.trim().is_empty())
            .map(|(i, line)| SftRecord::parse(line).and_then(|r| r.encode(encoder)).map_err(|e| located(format_args!("line {}", i + 1), e)))
            .collect::<Result<_>>()?;
        Ok(Self { examples })
    }

    /// The examples, in file order.
    pub fn examples(&self) -> &[Example] {
        &self.examples
    }

    /// Drop the examples of more than `max_len` tokens; returns how many.
    pub fn retain_max_len(&mut self, max_len: usize) -> usize {
        let before = self.examples.len();
        self.examples.retain(|e| e.ids.len() <= max_len);
        before - self.examples.len()
    }

    /// Split into a training head and a validation tail.
    pub fn split(mut self, val_fraction: f32) -> (Self, Self) {
        let val = ((self.examples.len() as f32) * val_fraction.clamp(0.0, 1.0)) as usize;
        let tail = self.examples.split_off(self.examples.len() - val);
        (self, Self { examples: tail })
    }

    /// Tokens of the longest example.
    pub fn max_len(&self) -> usize {
        self.examples.iter().map(|e| e.ids.len()).max().unwrap_or(0)
    }

    /// Largest token id.
    pub fn max_token(&self) -> Option<u32> {
        self.examples.iter().flat_map(|e| e.ids.iter().copied()).max()
    }

    /// Fails when a token id is outside a vocabulary of `vocab_size` entries.
    pub fn check_vocab(&self, vocab_size: usize) -> Result<()> {
        super::check_vocab(self.max_token(), vocab_size)
    }

    /// Tokens of all examples.
    pub fn num_tokens(&self) -> usize {
        self.examples.iter().map(|e| e.ids.len()).sum()
    }

    /// Targets that count towards the loss in all examples.
    pub fn num_supervised(&self) -> usize {
        self.examples.iter().map(Example::num_supervised).sum()
    }
}

impl Dataset for SftDataset {
    type Item = Example;

    fn len(&self) -> usize {
        self.examples.len()
    }

    fn get(&self, index: usize) -> Example {
        self.examples[index].clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{Batch, DataLoader, IGNORE_TARGET};
    use crate::inference::Thinking;
    use crate::testing::qwen_like_tokenizer_json;
    use crate::tokenizer::HfBpeTokenizer;

    fn tokenizer() -> HfBpeTokenizer {
        HfBpeTokenizer::from_tokenizer_json(&qwen_like_tokenizer_json()).unwrap()
    }

    fn encoder(tok: &HfBpeTokenizer) -> SftEncoder<'_> {
        SftEncoder::new(tok, ChatTemplate::ChatMl { think: Thinking::Unsupported })
    }

    const CHAT: &str = r#"{"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]}"#;

    #[test]
    fn all_three_formats_give_prompt_and_completion() {
        let tok = tokenizer();
        let enc = encoder(&tok);
        let lines = [CHAT, r#"{"prompt": "a=", "completion": "1"}"#, r#"{"prompt_ids": [7, 8], "completion_ids": [9, 263]}"#];
        let ds = SftDataset::parse(&format!("{}\n\n{}\n{}\n", lines[0], lines[1], lines[2]), Some(&enc)).unwrap();
        assert_eq!(ds.len(), 3);
        let chat = &ds.examples()[0];
        assert_eq!(tok.decode(chat.prompt()), "<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n");
        assert_eq!(tok.decode(chat.completion()), "4<|im_end|>");
        assert_eq!(chat.completion().last(), tok.token_id("<|im_end|>").as_ref());
        assert_eq!((tok.decode(ds.examples()[1].prompt()), tok.decode(ds.examples()[1].completion())), ("a=".into(), "1".into()));
        assert_eq!(ds.examples()[2], Example::new(&[7, 8], &[9, 263]));
        assert_eq!((ds.max_len(), ds.max_token(), ds.num_supervised()), (chat.ids.len(), Some(263), 2 + 1 + 2));

        // Token ids need no tokenizer, text does.
        assert_eq!(SftDataset::parse(lines[2], None).unwrap().len(), 1);
        assert!(SftDataset::parse(lines[1], None).unwrap_err().to_string().contains("line 1: text records need a tokenizer"));
    }

    #[test]
    fn bad_records_name_their_line() {
        let tok = tokenizer();
        let enc = encoder(&tok);
        for (line, error) in [
            ("[1, 2]", "a record must be a JSON object"),
            ("{\"text\": \"x\"}", "expected \"messages\""),
            ("{\"prompt_ids\": [1, -2], \"completion_ids\": [3]}", "\"prompt_ids\" must be an array of token ids"),
            ("{\"prompt\": \"a\", \"completion\": \"\"}", "nothing to learn"),
            ("{\"prompt_ids\": [], \"completion_ids\": [5]}", "nothing to learn"),
            (r#"{"messages": [{"role": "user", "content": "hi"}]}"#, "the conversation must end with an assistant message"),
            ("{not json", "json error"),
        ] {
            let err = SftDataset::parse(&format!("{CHAT}\n{line}\n"), Some(&enc)).unwrap_err().to_string();
            assert!(err.contains(&format!("line 2: {error}")), "{err}");
        }
        let dir = crate::testing::TempDir::new("sft");
        let path = dir.file("data.jsonl");
        std::fs::write(&path, format!("{CHAT}\n[]\n")).unwrap();
        let err = SftDataset::open(&path, Some(&enc)).unwrap_err().to_string();
        assert!(err.ends_with(&format!("{}: line 2: a record must be a JSON object", path.display())), "{err}");
    }

    #[test]
    fn split_filter_and_load() {
        let examples: Vec<Example> = (1..=10).map(|n| Example::new(&[1; 2], &vec![2; n])).collect();
        let mut ds = SftDataset::from_examples(examples);
        assert_eq!(ds.retain_max_len(9), 3);
        assert_eq!((ds.len(), ds.max_len(), ds.num_tokens()), (7, 9, (3..=9).sum()));
        let (train, val) = ds.split(0.3);
        assert_eq!((train.len(), val.len()), (5, 2));
        assert_eq!(val.examples()[0].completion().len(), 6);
        // The loader batches whole examples, the last batch partial.
        let mut loader = DataLoader::new(train, 2).drop_last(false);
        let batches: Vec<Batch> = std::iter::from_fn(|| loader.next_in_epoch::<Batch>()).collect();
        assert_eq!(batches.iter().map(|b| b.inputs.dims()).collect::<Vec<_>>(), [[2, 3], [2, 5], [1, 6]]);
        assert_eq!(batches[0].targets.ids[..4], [IGNORE_TARGET, 2, IGNORE_TARGET, IGNORE_TARGET]);
        assert_eq!(Batch::from_examples(&[]).num_tokens(), 0);
    }
}
