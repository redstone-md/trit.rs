//! Log-probabilities of generated tokens in the response shapes of the
//! OpenAI chat and (legacy) text completion APIs.
//!
//! A response lists the tokens of the text it shows: a stop string cuts the
//! text of a choice, and a chat message shows neither the reasoning nor the
//! tool calls of a reply, so the tokens that spell only those are left out
//! ([`shown_tokens`]).

use std::ops::Range;

use serde_json::{json, Map, Value};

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

/// The tokens of `tokens`, which spell `text[start..]` one after another,
/// that overlap any of the byte ranges `shown` of `text` (the parts of it a
/// response shows); a token cut by the end of a range is listed whole.
pub fn shown_tokens(tokens: &[SpelledToken], start: usize, shown: &[Range<usize>]) -> Vec<SpelledToken> {
    let mut at = start;
    let mut listed = Vec::new();
    for token in tokens {
        let spelled = at..at + token.bytes.len();
        at = spelled.end;
        if shown.iter().any(|r| spelled.start < r.end && r.start < spelled.end) {
            listed.push(token.clone());
        }
    }
    listed
}

/// Byte ranges of the reply `text` that make up the content of a chat
/// message as taken apart by `parser`: its pieces of text outside reasoning
/// and tool calls, each found in `text` after the pieces before it.
pub fn content_spans(mut parser: ReplyParser, text: &str) -> Vec<Range<usize>> {
    let mut events = parser.push(text);
    events.extend(parser.finish());
    let mut at = 0;
    let mut spans = Vec::new();
    for event in events {
        let (piece, content) = match &event {
            ReplyEvent::Reasoning(piece) => (piece, false),
            ReplyEvent::Text(piece) => (piece, true),
            ReplyEvent::CallStart { .. } | ReplyEvent::CallArguments { .. } => continue,
        };
        if let Some(found) = text[at..].find(piece.as_str()) {
            let span = at + found..at + found + piece.len();
            at = span.end;
            if content && !span.is_empty() {
                spans.push(span);
            }
        }
    }
    spans
}

/// `logprobs` of a chat choice: `{"content": [{"token", "logprob", "bytes",
/// "top_logprobs": [...]}, ...]}`, or `null` when not asked for.
pub fn chat_logprobs(tokens: Option<&[SpelledToken]>) -> Value {
    let Some(tokens) = tokens else { return Value::Null };
    let content: Vec<Value> = tokens
        .iter()
        .map(|t| {
            let mut entry = t.entry();
            entry["top_logprobs"] = t.top.iter().map(SpelledToken::entry).collect();
            entry
        })
        .collect();
    json!({ "content": content })
}

/// `logprobs` of a text completion choice: `{"tokens", "token_logprobs",
/// "top_logprobs", "text_offset"}` (character offsets into the generated
/// text), or `null` when not asked for.
pub fn text_logprobs(tokens: Option<&[SpelledToken]>) -> Value {
    let Some(tokens) = tokens else { return Value::Null };
    let offsets: Vec<usize> = tokens
        .iter()
        .scan(0, |at, t| {
            let start = *at;
            *at += t.text.chars().count();
            Some(start)
        })
        .collect();
    let top: Vec<Value> = tokens.iter().map(|t| top_by_text(&t.top)).collect();
    json!({
        "tokens": tokens.iter().map(|t| &t.text).collect::<Vec<_>>(),
        "token_logprobs": tokens.iter().map(|t| t.logprob).collect::<Vec<_>>(),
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
