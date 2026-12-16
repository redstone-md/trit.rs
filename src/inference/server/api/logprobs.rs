//! Log-probabilities of generated tokens in the response shapes of the
//! OpenAI chat and (legacy) text completion APIs.

use serde_json::{json, Map, Value};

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
    let top: Vec<Value> =
        tokens.iter().map(|t| Value::Object(t.top.iter().map(|a| (a.text.clone(), json!(a.logprob))).collect::<Map<_, _>>())).collect();
    json!({
        "tokens": tokens.iter().map(|t| &t.text).collect::<Vec<_>>(),
        "token_logprobs": tokens.iter().map(|t| t.logprob).collect::<Vec<_>>(),
        "top_logprobs": top,
        "text_offset": offsets,
    })
}
