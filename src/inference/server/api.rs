//! Request parsing and response bodies of the OpenAI and llama.cpp APIs.

use serde_json::{json, Value};

use crate::inference::{ChatMessage, GenerationStats, ReasoningSplitter, ReplyParts, Role, SamplingConfig, StopReason};
use crate::{bail, Result, TritError};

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

/// The `messages` of a chat completion request.
pub fn parse_messages(body: &Value) -> Result<Vec<ChatMessage>> {
    let items = body["messages"].as_array().ok_or_else(|| TritError::config("'messages' must be an array"))?;
    if items.is_empty() {
        bail!(Config, "'messages' must not be empty");
    }
    items
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let name = m["role"].as_str().ok_or_else(|| TritError::config(format!("messages[{i}] has no 'role'")))?;
            let role = Role::parse(name).ok_or_else(|| TritError::config(format!("messages[{i}] has an unknown role '{name}'")))?;
            let content = message_text(&m["content"]).map_err(|e| TritError::config(format!("messages[{i}]: {e}")))?;
            Ok(ChatMessage::new(role, content))
        })
        .collect()
}

/// Text of a message `content`: a string, `null` (assistant tool calls) or
/// an array of text parts (joined by newlines).
fn message_text(content: &Value) -> std::result::Result<String, String> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let texts = parts.iter().map(part_text).collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(texts.join("\n"))
        }
        _ => Err("'content' must be a string or an array of parts".into()),
    }
}

fn part_text(part: &Value) -> std::result::Result<&str, String> {
    if let Some(s) = part.as_str() {
        return Ok(s);
    }
    match part["type"].as_str().unwrap_or("text") {
        "text" | "input_text" | "output_text" => part["text"].as_str().ok_or_else(|| "a text part has no 'text' string".into()),
        other => Err(format!("content parts of type '{other}' are not supported (text only)")),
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

/// Outcome of one generation request.
#[derive(Debug, Clone)]
pub struct Finished {
    pub text: String,
    pub finish: &'static str,
    /// Prompt length, including the reused prefix.
    pub prompt_tokens: usize,
    /// Prompt tokens whose KV cache was kept from the previous request.
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub stats: GenerationStats,
}

impl Finished {
    /// OpenAI `usage` object.
    pub fn usage(&self) -> Value {
        json!({
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "prompt_tokens_details": { "cached_tokens": self.cached_tokens },
        })
    }

    /// llama.cpp `timings` object (`prompt_n` counts only the processed, uncached tokens).
    pub fn timings(&self) -> Value {
        let s = &self.stats;
        json!({
            "cache_n": self.cached_tokens,
            "prompt_n": s.prompt_tokens, "prompt_ms": s.prefill_secs * 1e3, "prompt_per_second": s.prefill_tokens_per_sec(),
            "predicted_n": s.generated_tokens, "predicted_ms": s.decode_secs * 1e3, "predicted_per_second": s.decode_tokens_per_sec(),
        })
    }
}

/// Identity of one response, shared by all its chunks.
#[derive(Debug, Clone)]
pub struct Meta {
    pub id: String,
    pub created: u64,
    pub model: String,
}

impl Meta {
    /// Response envelope of `object` type around `choices`.
    fn envelope(&self, object: &str, choices: Value) -> Value {
        json!({ "id": self.id, "object": object, "created": self.created, "model": self.model, "choices": choices })
    }
}

/// Response format of one endpoint, streamed or not.
pub trait Dialect {
    /// Events sent before generation starts.
    fn head(&mut self) -> Vec<Value> {
        Vec::new()
    }

    /// Events carrying a piece of generated text.
    fn delta(&mut self, piece: &str) -> Vec<Value>;

    /// Events sent once generation ended.
    fn tail(&mut self, done: &Finished) -> Vec<Value>;

    /// Body of the non-streaming response.
    fn body(&mut self, done: &Finished) -> Value;

    /// Whether the stream ends with `data: [DONE]` (OpenAI) or not (llama.cpp).
    fn done_marker(&self) -> bool {
        true
    }
}

/// `/v1/chat/completions`: `chat.completion` / `chat.completion.chunk`.
pub struct ChatDialect {
    meta: Meta,
    reasoning: bool,
    splitter: ReasoningSplitter,
    include_usage: bool,
}

impl ChatDialect {
    /// `reasoning`: route a leading `<think>` block to `reasoning_content`.
    pub fn new(meta: Meta, reasoning: bool, include_usage: bool) -> Self {
        Self { meta, reasoning, splitter: ReasoningSplitter::new(reasoning), include_usage }
    }

    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        self.meta.envelope("chat.completion.chunk", json!([{ "index": 0, "delta": delta, "logprobs": null, "finish_reason": finish }]))
    }

    fn part_chunks(&self, parts: ReplyParts) -> Vec<Value> {
        let reasoning = (!parts.reasoning.is_empty()).then(|| self.chunk(json!({ "reasoning_content": parts.reasoning }), None));
        let content = (!parts.content.is_empty()).then(|| self.chunk(json!({ "content": parts.content }), None));
        reasoning.into_iter().chain(content).collect()
    }
}

impl Dialect for ChatDialect {
    fn head(&mut self) -> Vec<Value> {
        vec![self.chunk(json!({ "role": "assistant", "content": "" }), None)]
    }

    fn delta(&mut self, piece: &str) -> Vec<Value> {
        let parts = self.splitter.push(piece);
        self.part_chunks(parts)
    }

    fn tail(&mut self, done: &Finished) -> Vec<Value> {
        let parts = self.splitter.finish();
        let mut events = self.part_chunks(parts);
        let mut last = self.chunk(json!({}), Some(done.finish));
        last["timings"] = done.timings();
        events.push(last);
        if self.include_usage {
            let mut usage = self.meta.envelope("chat.completion.chunk", json!([]));
            usage["usage"] = done.usage();
            events.push(usage);
        }
        events
    }

    fn body(&mut self, done: &Finished) -> Value {
        let parts = ReasoningSplitter::split(self.reasoning, &done.text);
        let mut message = json!({ "role": "assistant", "content": parts.content });
        if self.reasoning {
            message["reasoning_content"] = if parts.reasoning.is_empty() { Value::Null } else { parts.reasoning.into() };
        }
        let choices = json!([{ "index": 0, "message": message, "logprobs": null, "finish_reason": done.finish }]);
        let mut body = self.meta.envelope("chat.completion", choices);
        body["usage"] = done.usage();
        body["timings"] = done.timings();
        body
    }
}

/// `/v1/completions`: `text_completion` objects.
pub struct TextDialect {
    meta: Meta,
    include_usage: bool,
}

impl TextDialect {
    pub fn new(meta: Meta, include_usage: bool) -> Self {
        Self { meta, include_usage }
    }

    fn completion(&self, text: &str, finish: Option<&str>) -> Value {
        self.meta.envelope("text_completion", json!([{ "index": 0, "text": text, "logprobs": null, "finish_reason": finish }]))
    }
}

impl Dialect for TextDialect {
    fn delta(&mut self, piece: &str) -> Vec<Value> {
        vec![self.completion(piece, None)]
    }

    fn tail(&mut self, done: &Finished) -> Vec<Value> {
        let mut last = self.completion("", Some(done.finish));
        last["timings"] = done.timings();
        let mut events = vec![last];
        if self.include_usage {
            let mut usage = self.meta.envelope("text_completion", json!([]));
            usage["usage"] = done.usage();
            events.push(usage);
        }
        events
    }

    fn body(&mut self, done: &Finished) -> Value {
        let mut body = self.completion(&done.text, Some(done.finish));
        body["usage"] = done.usage();
        body["timings"] = done.timings();
        body
    }
}

/// llama.cpp `/completion`.
pub struct LlamaDialect;

impl LlamaDialect {
    fn summary(done: &Finished, content: &str) -> Value {
        json!({
            "content": content, "stop": true, "stop_type": done.finish,
            "tokens_evaluated": done.prompt_tokens, "tokens_cached": done.cached_tokens,
            "tokens_predicted": done.completion_tokens, "timings": done.timings(),
        })
    }
}

impl Dialect for LlamaDialect {
    fn delta(&mut self, piece: &str) -> Vec<Value> {
        vec![json!({ "content": piece, "stop": false })]
    }

    fn tail(&mut self, done: &Finished) -> Vec<Value> {
        vec![Self::summary(done, "")]
    }

    fn body(&mut self, done: &Finished) -> Value {
        Self::summary(done, &done.text)
    }

    fn done_marker(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(body: Value) -> Result<Params> {
        Params::parse(&body, &SamplingConfig::DEFAULT)
    }

    fn finished(text: &str) -> Finished {
        Finished { text: text.into(), finish: "stop", prompt_tokens: 10, cached_tokens: 4, completion_tokens: 3, stats: Default::default() }
    }

    fn meta() -> Meta {
        Meta { id: "chatcmpl-1".into(), created: 7, model: "m".into() }
    }

    #[test]
    fn params_defaults_and_overrides() {
        let p = params(json!({ "model": "gpt-4", "messages": [], "tools": [{}], "presence_penalty": 0.5 })).unwrap();
        assert_eq!(p, Params { max_tokens: None, stop: vec![], stream: false, include_usage: false, sampling: SamplingConfig::DEFAULT });
        let p = params(json!({
            "max_tokens": 5, "max_completion_tokens": 9, "temperature": 0, "seed": 3, "stop": ["\n\n", ""],
            "stream": true, "stream_options": { "include_usage": true },
        }))
        .unwrap();
        assert_eq!((p.max_tokens, p.stop, p.stream, p.include_usage), (Some(9), vec!["\n\n".to_string()], true, true));
        assert_eq!((p.sampling.temperature, p.sampling.seed), (0.0, Some(3)));
        assert_eq!(params(json!({ "stop": "END", "n_predict": -1, "stream": "yes" })).unwrap().stop, ["END"]);
        assert_eq!(params(json!({ "max_tokens": null, "n_predict": 4 })).unwrap().max_tokens, Some(4));
    }

    #[test]
    fn params_errors() {
        assert!(params(json!([1])).is_err());
        assert!(params(json!({ "stop": 3 })).is_err());
        assert!(params(json!({ "stop": ["a", 1] })).is_err());
        assert!(params(json!({ "n": 2 })).is_err());
        assert!(params(json!({ "n": 1 })).is_ok());
    }

    #[test]
    fn messages_accept_strings_parts_and_null() {
        let body = json!({ "messages": [
            { "role": "system", "content": "s" },
            { "role": "user", "content": [{ "type": "text", "text": "a" }, { "type": "text", "text": "b" }], "name": "x" },
            { "role": "assistant", "content": null, "tool_calls": [] },
            { "role": "tool", "content": "42", "tool_call_id": "c" },
        ]});
        let m = parse_messages(&body).unwrap();
        assert_eq!(
            m,
            [
                ChatMessage::new(Role::System, "s"),
                ChatMessage::new(Role::User, "a\nb"),
                ChatMessage::new(Role::Assistant, ""),
                ChatMessage::new(Role::Tool, "42")
            ]
        );
    }

    #[test]
    fn messages_errors() {
        for bad in [
            json!({}),
            json!({ "messages": [] }),
            json!({ "messages": [{ "content": "x" }] }),
            json!({ "messages": [{ "role": "robot", "content": "x" }] }),
            json!({ "messages": [{ "role": "user", "content": 5 }] }),
            json!({ "messages": [{ "role": "user", "content": [{ "type": "image_url", "image_url": {} }] }] }),
        ] {
            assert!(parse_messages(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn prompts() {
        assert_eq!(parse_prompt(&json!({ "prompt": "hi" })).unwrap(), Prompt::Text("hi".into()));
        assert_eq!(parse_prompt(&json!({ "prompt": ["hi"] })).unwrap(), Prompt::Text("hi".into()));
        assert_eq!(parse_prompt(&json!({ "prompt": [1, 2] })).unwrap(), Prompt::Tokens(vec![1, 2]));
        assert_eq!(parse_prompt(&json!({ "prompt": [[3]] })).unwrap(), Prompt::Tokens(vec![3]));
        for bad in [json!({}), json!({ "prompt": ["a", "b"] }), json!({ "prompt": [-1] }), json!({ "prompt": 3 })] {
            assert!(parse_prompt(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn chat_body_splits_reasoning() {
        let done = finished("<think>hmm</think>\n\nYes.");
        let body = ChatDialect::new(meta(), true, false).body(&done);
        assert_eq!(body["object"], "chat.completion");
        assert_eq!(body["choices"][0]["message"], json!({ "role": "assistant", "content": "Yes.", "reasoning_content": "hmm" }));
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(
            body["usage"],
            json!({ "prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13, "prompt_tokens_details": { "cached_tokens": 4 } })
        );
        assert_eq!(body["timings"]["cache_n"], 4);
        let plain = ChatDialect::new(meta(), false, false).body(&done);
        assert_eq!(plain["choices"][0]["message"], json!({ "role": "assistant", "content": done.text }));
    }

    #[test]
    fn chat_chunks() {
        let mut d = ChatDialect::new(meta(), true, true);
        let head = d.head();
        assert_eq!(head[0]["object"], "chat.completion.chunk");
        assert_eq!(head[0]["choices"][0]["delta"], json!({ "role": "assistant", "content": "" }));
        let deltas: Vec<Value> = ["<think>a", "</think>b"].iter().flat_map(|p| d.delta(p)).collect();
        let fields: Vec<&Value> = deltas.iter().map(|c| &c["choices"][0]["delta"]).collect();
        assert_eq!(fields, [&json!({ "reasoning_content": "a" }), &json!({ "content": "b" })]);
        assert!(deltas.iter().all(|c| c["choices"][0]["finish_reason"].is_null() && c["id"] == "chatcmpl-1"));
        let tail = d.tail(&finished("ignored"));
        assert_eq!(tail.len(), 2);
        assert_eq!((&tail[0]["choices"][0]["delta"], &tail[0]["choices"][0]["finish_reason"]), (&json!({}), &json!("stop")));
        assert_eq!((tail[1]["choices"].as_array().unwrap().len(), &tail[1]["usage"]["total_tokens"]), (0, &json!(13)));
    }

    #[test]
    fn text_and_llama_formats() {
        let done = finished("abc");
        let mut t = TextDialect::new(meta(), false);
        assert_eq!(t.delta("x")[0]["choices"][0]["text"], "x");
        assert_eq!(t.tail(&done).len(), 1);
        let body = t.body(&done);
        assert_eq!(
            (&body["object"], &body["choices"][0]["text"], &body["usage"]["prompt_tokens"]),
            (&json!("text_completion"), &json!("abc"), &json!(10))
        );
        let mut l = LlamaDialect;
        assert_eq!(l.delta("x")[0], json!({ "content": "x", "stop": false }));
        assert_eq!((l.body(&done)["content"].as_str(), l.done_marker()), (Some("abc"), false));
        assert_eq!(error_body("no", "invalid_request_error")["error"]["type"], "invalid_request_error");
    }
}
