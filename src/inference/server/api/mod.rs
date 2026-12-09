//! Request parsing and response bodies of the OpenAI and llama.cpp APIs.

mod request;
mod response;

use serde_json::{json, Value};

use crate::inference::{SamplingConfig, StopReason};
use crate::{bail, Result, TritError};

pub use request::{parse_conversation, parse_messages, ChatRequest};
pub use response::{ChatDialect, Dialect, Finished, LlamaDialect, Meta, TextDialect};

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
    /// Unknown fields are ignored.
    pub fn parse(body: &Value, defaults: &SamplingConfig) -> Result<Self> {
        if !body.is_object() {
            bail!(Config, "the request body must be a JSON object");
        }
        if body["n"].as_u64().is_some_and(|n| n > 1) {
            bail!(Config, "only one choice per request is supported ('n' must be 1)");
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
        Ok(Self {
            max_tokens: MAX_TOKEN_KEYS.iter().find_map(|k| body[*k].as_u64()).map(|n| n as usize),
            stop: stop.into_iter().filter(|s| !s.is_empty()).collect(),
            stream: body["stream"].as_bool().unwrap_or(false),
            include_usage: body["stream_options"]["include_usage"].as_bool().unwrap_or(false),
            sampling: defaults.with_overrides(body)?,
        })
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
