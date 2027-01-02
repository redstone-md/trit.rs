//! Request parsing and response bodies of the OpenAI and llama.cpp APIs.

mod listing;
mod logprobs;
mod request;
mod response;
mod responses;

use serde_json::{json, Value};

use crate::inference::{json_count, SamplingConfig, StopReason};
use crate::{bail, Result, TritError};

pub use listing::{Listed, TokenListing};
pub use logprobs::{chat_logprobs, text_logprobs, SpelledToken, MAX_TOP_LOGPROBS};
pub use request::{parse_conversation, parse_messages, ChatRequest};
pub use response::{CallStyle, ChatDialect, Dialect, Finished, LlamaDialect, Meta, TextDialect};
pub use responses::{KeptResponses, ResponsesDialect, ResponsesRequest};

/// Keys that may hold the generation limit, most specific first.
const MAX_TOKEN_KEYS: [&str; 3] = ["max_completion_tokens", "max_tokens", "n_predict"];

/// Most choices a request may ask for (`n`).
pub const MAX_CHOICES: usize = 64;

/// An endpoint that generates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endpoint {
    /// `/v1/chat/completions`
    Chat,
    /// `/v1/responses`
    Responses,
    /// `/v1/completions`
    Text,
    /// llama.cpp's `/completion`
    Llama,
}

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
    /// Choices to generate from the prompt (`n`, at least 1); choice `i`
    /// is sampled with [`SamplingConfig::for_sample`]`(i)`.
    pub n: usize,
    /// Report the log-probability of every generated token and of this
    /// many most likely tokens at its position (`None`: no log-probabilities):
    /// `logprobs: true` and `top_logprobs` in chat completions, the count
    /// as `logprobs` in text completions; llama.cpp's `/completion` reports none.
    pub logprobs: Option<usize>,
}

impl Params {
    /// Read the options of a request body to `endpoint`; sampling fields
    /// override `defaults`. Unknown fields are ignored; known ones of the
    /// wrong type are errors, and so are constraints on the reply that
    /// `endpoint` does not enforce.
    pub fn parse(body: &Value, defaults: &SamplingConfig, endpoint: Endpoint) -> Result<Self> {
        if !body.is_object() {
            bail!(Config, "the request body must be a JSON object");
        }
        if endpoint == Endpoint::Text && flag(body, "echo")? {
            // Clients ask for it to score the prompt: answering without the
            // prompt's log-probabilities would give them wrong scores.
            bail!(Config, "'echo' is not supported: the log-probabilities of the prompt are not reported");
        }
        refuse_constraints(body, endpoint)?;
        let n = match count(body, "n", false)? {
            Some(0) => bail!(Config, "'n' must be at least 1"),
            Some(n) if n > MAX_CHOICES as u64 => bail!(Config, "at most {MAX_CHOICES} choices per request are supported ('n' is {n})"),
            n => n.map_or(1, |n| n as usize),
        };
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
            n,
            logprobs: parse_logprobs(body, endpoint)?,
        })
    }
}

/// Fields of other servers (llama.cpp, vLLM) that constrain the reply in ways
/// not supported here.
const CONSTRAINT_KEYS: [&str; 7] =
    ["grammar", "json_schema", "guided_json", "guided_regex", "guided_choice", "guided_grammar", "structured_outputs"];

/// Fails when `body` asks for a constraint that `endpoint` does not enforce:
/// a client would take the unconstrained reply for one that satisfies it.
/// Empty strings, which some clients send for unset fields, ask for nothing.
fn refuse_constraints(body: &Value, endpoint: Endpoint) -> Result<()> {
    let mut asked: Vec<&str> = CONSTRAINT_KEYS.into_iter().filter(|k| field(body, k).is_some_and(|v| v != "")).collect();
    // Chat completions enforce it.
    if endpoint != Endpoint::Chat && field(body, "response_format").is_some_and(|f| f["type"] != "text") {
        asked.push("response_format");
    }
    if asked.is_empty() {
        return Ok(());
    }
    let fields = asked.iter().map(|k| format!("'{k}'")).collect::<Vec<_>>().join(", ");
    bail!(Config, "not supported here: {fields}; replies are constrained only by the 'response_format' and 'tools' of chat completions");
}

/// [`Params::logprobs`] of a request to `endpoint`.
fn parse_logprobs(body: &Value, endpoint: Endpoint) -> Result<Option<usize>> {
    let key = match endpoint {
        Endpoint::Chat | Endpoint::Responses => "top_logprobs",
        Endpoint::Text => "logprobs",
        // Not an option of llama.cpp's endpoint (which has `n_probs`), and ignored as before.
        Endpoint::Llama => return Ok(None),
    };
    let top = match count(body, key, false)? {
        Some(top) if top > MAX_TOP_LOGPROBS as u64 => {
            bail!(Config, "at most {MAX_TOP_LOGPROBS} log-probabilities per token are supported ('{key}' is {top})")
        }
        top => top.map(|top| top as usize),
    };
    if endpoint == Endpoint::Text {
        return Ok(top);
    }
    match (flag(body, "logprobs")?, top) {
        (true, top) => Ok(Some(top.unwrap_or(0))),
        (false, Some(1..)) => bail!(Config, "'top_logprobs' needs 'logprobs': true"),
        (false, _) => Ok(None),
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
    if stop.is_cut_short() {
        "length"
    } else {
        "stop"
    }
}

/// OpenAI error body; `code` names errors that clients handle by themselves.
pub fn error_body(message: &str, kind: &str, code: Option<&str>) -> Value {
    json!({ "error": { "message": message, "type": kind, "param": null, "code": code } })
}

#[cfg(test)]
mod tests;
