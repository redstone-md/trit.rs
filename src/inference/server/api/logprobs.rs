//! Log-probabilities of generated tokens in the response shapes of the
//! OpenAI chat and (legacy) text completion APIs.
//!
//! A response lists the tokens of the text it shows: a stop string cuts the
//! text of a choice, and a chat message shows neither the reasoning nor the
//! tool calls of a reply, so the tokens that spell only those are left out
//! ([`TokenListing`](super::listing::TokenListing)).

use std::ops::Range;

use serde_json::{json, Map, Value};

use super::listing::Listed;
use crate::inference::tools::{ReplyEvent, ReplyParser};

/// Most alternatives per token a request may ask for (`top_logprobs`, `logprobs`).
pub const MAX_TOP_LOGPROBS: usize = 20;

/// A generated token spelled out for a response, with its log-probability
/// and the most likely tokens at its position (whose own `top` is empty).
#[derive(Debug, Clone, PartialEq)]
pub struct SpelledToken {
    /// The token's text (lossy where it ends inside a UTF-8 character).
    pub text: String,
    /// The token's bytes.
    pub bytes: Vec<u8>,
    /// Its natural-log probability.
    pub logprob: f32,
    /// The most likely tokens at its position, most likely first.
    pub top: Vec<SpelledToken>,
}

impl SpelledToken {
    /// `{"token", "logprob", "bytes"}`.
    fn entry(&self) -> Value {
        json!({ "token": self.text, "logprob": self.logprob, "bytes": self.bytes })
    }
}

/// Byte ranges of the reply `text` that make up the content of a chat
/// message as taken apart by `parser` (given no text yet): its pieces of
/// text outside reasoning and tool calls
/// ([`ReplyCursor`](crate::inference::tools::ReplyCursor)).
pub fn content_spans(mut parser: ReplyParser, text: &str) -> Vec<Range<usize>> {
    let mut cursor = parser.cursor();
    let mut events = parser.push(text);
    events.extend(parser.finish());
    let content = |event: &ReplyEvent| matches!(event, ReplyEvent::Text(_));
    events.iter().filter_map(|event| cursor.locate(text, event).filter(|span| content(event) && !span.is_empty())).collect()
}

/// `logprobs` of a chat choice: `{"content": [{"token", "logprob", "bytes",
/// "top_logprobs": [...]}, ...]}`, or `null` when not asked for.
pub fn chat_logprobs(tokens: Option<&[Listed]>) -> Value {
    let Some(tokens) = tokens else { return Value::Null };
    let content: Vec<Value> = tokens
        .iter()
        .map(|t| {
            let mut entry = t.token.entry();
            entry["top_logprobs"] = t.token.top.iter().map(SpelledToken::entry).collect();
            entry
        })
        .collect();
    json!({ "content": content })
}

/// `logprobs` of a text completion choice, or of a chunk of one:
/// `{"tokens", "token_logprobs", "top_logprobs", "text_offset"}`, or `null`
/// when not asked for. The offsets count the characters of the generated
/// text up to where each token's text starts in `text`: `chars` up to byte
/// `from`, then those of `text` from there.
pub fn text_logprobs(tokens: Option<&[Listed]>, text: &str, from: usize, chars: usize) -> Value {
    let Some(tokens) = tokens else { return Value::Null };
    let (mut byte, mut chars) = (from, chars);
    let offsets: Vec<usize> = tokens
        .iter()
        .map(|t| {
            // A token that starts inside a character starts with it.
            let at = text.floor_char_boundary(t.at.min(text.len())).max(byte);
            chars += text[byte..at].chars().count();
            byte = at;
            chars
        })
        .collect();
    let top: Vec<Value> = tokens.iter().map(|t| top_by_text(&t.token.top)).collect();
    json!({
        "tokens": tokens.iter().map(|t| &t.token.text).collect::<Vec<_>>(),
        "token_logprobs": tokens.iter().map(|t| t.token.logprob).collect::<Vec<_>>(),
        "top_logprobs": top,
        "text_offset": offsets,
    })
}

/// The alternatives `top` (most likely first) of a token in a text
/// completion: an object of their log-probabilities by their text, where
/// alternatives spelled alike (such as pieces of characters, each a U+FFFD)
/// keep the most likely one's.
fn top_by_text(top: &[SpelledToken]) -> Value {
    let mut by_text = Map::new();
    for alternative in top {
        by_text.entry(alternative.text.clone()).or_insert_with(|| json!(alternative.logprob));
    }
    Value::Object(by_text)
}
