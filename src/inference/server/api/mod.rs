//! Request parsing and response bodies of the OpenAI and llama.cpp APIs.

mod request;
mod response;

use serde_json::{json, Value};

use crate::inference::{json_count, SamplingConfig, StopReason};
use crate::{bail, Result, TritError};

pub use request::{parse_conversation, parse_messages, ChatRequest};
pub use response::{CallStyle, ChatDialect, Dialect, Finished, LlamaDialect, Meta, TextDialect};

/// Keys that may hold the generation limit, most specific first.
const MAX_TOKEN_KEYS: [&str; 3] = ["max_completion_tokens", "max_tokens", "n_predict"];

/// Generation options shared by every completion endpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    /// Requested limit on new tokens (`None`: the endpoint's default).
    pub max_tokens: Option<usize>,
    /// Client stop strings (empty ones are dropped).
    pub stop: Vec<String>,
    pub stream: bool,
    /// `stream_options.include_usage`: end the stream with a usage chunk.
    pub include_usage: bool,
    pub sampling: SamplingConfig,
}

impl Params {
    /// Read the options of a request body; sampling fields override `defaults`.
    /// Unknown fields are ignored; known ones of the wrong type are errors.
    pub fn parse(body: &Value, defaults: &SamplingConfig) -> Result<Self> {
        if !body.is_object() {
            bail!(Config, "the request body must be a JSON object");
        }
        match count(body, "n", false)? {
            Some(0) => bail!(Config, "'n' must be at least 1"),
            Some(n) if n > 1 => bail!(Config, "only one choice per request is supported ('n' must be 1)"),
            _ => {}
        }
        let stop = match &body["stop"] {
            Value::Null => Vec::new(),
            Value::String(s) => vec![s.clone()],
            Value::Array(items) => items
                .iter()
                .map(|v| v.as_str().map(String::from).ok_or_else(|| TritError::config("'stop' must hold only strings")))
                .collect::<Result<_>>()?,
            _ => bail!(Config, "'stop' must be a string or an array of strings"),
        };
        let mut max_tokens = None;
        for key in MAX_TOKEN_KEYS {
            // llama.cpp's `n_predict: -1` means no limit.
            max_tokens = max_tokens.or(count(body, key, key == "n_predict")?);
        }
        let options = match &body["stream_options"] {
            o @ (Value::Null | Value::Object(_)) => o,
            _ => bail!(Config, "'stream_options' must be an object"),
        };
        Ok(Self {
            max_tokens: max_tokens.map(|n| usize::try_from(n).unwrap_or(usize::MAX)),
            stop: stop.into_iter().filter(|s| !s.is_empty()).collect(),
            stream: flag(body, "stream")?,
            include_usage: flag(options, "include_usage")?,
            sampling: defaults.with_overrides(body)?,
        })
    }
}

/// The value of `key` in `body`, unless it is absent or `null`.
fn field<'a>(body: &'a Value, key: &str) -> Option<&'a Value> {
    body.get(key).filter(|v| !v.is_null())
}

/// A count field (see [`json_count`]), `None` when absent.
fn count(body: &Value, key: &str, minus_one_unset: bool) -> Result<Option<u64>> {
    field(body, key).map_or(Ok(None), |v| json_count(key, v, minus_one_unset))
}

/// A boolean field (`false` when absent).
fn flag(body: &Value, key: &str) -> Result<bool> {
    match field(body, key) {
        None => Ok(false),
        Some(v) => v.as_bool().ok_or_else(|| TritError::config(format!("'{key}' must be true or false"))),
    }
}

/// Prompt of a text completion request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Prompt {
    Text(String),
    Tokens(Vec<u32>),
}

/// The `prompt` of a text completion: a string, token ids, or a batch of one of either.
pub fn parse_prompt(body: &Value) -> Result<Prompt> {
    let value = match &body["prompt"] {
        Value::Array(items) if items.len() == 1 && !items[0].is_number() => &items[0],
        v => v,
    };
    match value {
        Value::String(s) => Ok(Prompt::Text(s.clone())),
        Value::Array(items) => items
            .iter()
            .map(|v| v.as_u64().and_then(|t| u32::try_from(t).ok()))
            .collect::<Option<Vec<u32>>>()
            .map(Prompt::Tokens)
            .ok_or_else(|| TritError::config("'prompt' must be a string or token ids; batched prompts are not supported")),
        Value::Null => bail!(Config, "'prompt' is required"),
        _ => bail!(Config, "'prompt' must be a string or an array of token ids"),
    }
}

/// OpenAI `finish_reason` of a generation.
pub fn finish_reason(stop: StopReason) -> &'static str {
    match stop {
        StopReason::MaxTokens | StopReason::ContextFull => "length",
        StopReason::StopToken | StopReason::Callback => "stop",
    }
}

/// OpenAI error body.
pub fn error_body(message: &str, kind: &str) -> Value {
    json!({ "error": { "message": message, "type": kind, "param": null, "code": null } })
}

#[cfg(test)]
mod tests;
