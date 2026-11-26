//! Request parsing and response bodies of the OpenAI and llama.cpp APIs.

use serde_json::{json, Value};

use super::images::{self, ImageRef};
use crate::inference::json::Json;
use crate::inference::tools::{ParsedReply, ReplyEvent, ReplyParser, ResponseFormat, Tool, ToolChoice};
use crate::inference::{
    ChatMessage, GenerationStats, ReasoningSplitter, Role, SamplingConfig, Schema, StopReason, ToolCall, IMAGE_PLACEHOLDER,
};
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

/// A parsed chat completion request (besides the [`Params`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<Tool>,
    pub tool_choice: ToolChoice,
    /// `parallel_tool_calls` (default true): more than one call per reply.
    pub parallel_tool_calls: bool,
    pub response_format: ResponseFormat,
    /// Images of all messages in order; each is an [`IMAGE_PLACEHOLDER`] in its message's content.
    pub images: Vec<ImageRef>,
}

impl ChatRequest {
    /// Read the chat fields of `body`, whose raw bytes are `raw` (tool
    /// definitions are rendered from them with their key order).
    pub fn parse(raw: &[u8], body: &Value) -> Result<Self> {
        let needs_order = ["tools", "functions"].iter().any(|k| !body[*k].is_null())
            || body["messages"].as_array().is_some_and(|m| m.iter().any(|m| !m["tool_calls"].is_null() || !m["function_call"].is_null()));
        let ordered = match needs_order {
            true => Some(Json::parse(std::str::from_utf8(raw).map_err(|_| TritError::config("the request body is not UTF-8"))?)?),
            false => None,
        };
        let (messages, images) = parse_conversation(body, ordered.as_ref())?;
        let tools = parse_tools(body, ordered.as_ref())?;
        let tool_choice = parse_tool_choice(body, &tools)?;
        let response_format = parse_response_format(&body["response_format"])?;
        Ok(Self {
            messages,
            tools,
            tool_choice,
            parallel_tool_calls: body["parallel_tool_calls"].as_bool().unwrap_or(true),
            response_format,
            images,
        })
    }

    /// The tool definitions to show the model (as the chat template writes them).
    pub fn rendered_tools(&self) -> Vec<String> {
        self.tools.iter().map(|t| t.rendered.clone()).collect()
    }

    /// Tell the model in the system prompt to answer in JSON when the
    /// reply is constrained to JSON (as other OpenAI-compatible servers do).
    pub fn add_format_instruction(&mut self) {
        let ResponseFormat::Json { schema } = &self.response_format else { return };
        if matches!(self.tool_choice, ToolChoice::Required | ToolChoice::Function(_)) {
            return;
        }
        let mut note = "Respond with a JSON object only.".to_string();
        if let Some(schema) = schema {
            note.push_str(&format!(" It must match this JSON schema:\n{schema}"));
        }
        match self.messages.first_mut() {
            Some(m) if m.role == Role::System && !m.content.is_empty() => m.content = format!("{}\n\n{note}", m.content),
            Some(m) if m.role == Role::System => m.content = note,
            _ => self.messages.insert(0, ChatMessage::new(Role::System, note)),
        }
    }
}

/// The `messages` of a chat completion request. `ordered` is the whole
/// body with its key order, for tool call arguments given as objects.
pub fn parse_messages(body: &Value, ordered: Option<&Json>) -> Result<Vec<ChatMessage>> {
    parse_conversation(body, ordered).map(|(messages, _)| messages)
}

/// The `messages` of a chat completion request and the images of their
/// `image_url` parts (see [`message_content`]).
pub fn parse_conversation(body: &Value, ordered: Option<&Json>) -> Result<(Vec<ChatMessage>, Vec<ImageRef>)> {
    let mut images = Vec::new();
    let items = body["messages"].as_array().ok_or_else(|| TritError::config("'messages' must be an array"))?;
    if items.is_empty() {
        bail!(Config, "'messages' must not be empty");
    }
    let ordered_items = ordered.and_then(|o| o.get("messages")).and_then(Json::as_array);
    let messages = items
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let name = m["role"].as_str().ok_or_else(|| TritError::config(format!("messages[{i}] has no 'role'")))?;
            let role = Role::parse(name).ok_or_else(|| TritError::config(format!("messages[{i}] has an unknown role '{name}'")))?;
            let before = images.len();
            let content = message_content(&m["content"], &mut images).map_err(|e| TritError::config(format!("messages[{i}]: {e}")))?;
            if role == Role::System && images.len() > before {
                bail!(Config, "messages[{i}]: system messages cannot contain images");
            }
            let mut message = ChatMessage::new(role, content);
            if role == Role::Assistant {
                message.reasoning = ["reasoning_content", "reasoning"].iter().find_map(|k| m[*k].as_str()).map(String::from);
                let ordered = ordered_items.and_then(|items| items.get(i));
                message.tool_calls = parse_tool_calls(m, ordered).map_err(|e| TritError::config(format!("messages[{i}]: {e}")))?;
            }
            Ok(message)
        })
        .collect::<Result<_>>()?;
    Ok((messages, images))
}

/// The `tool_calls` (or legacy `function_call`) of an assistant message.
fn parse_tool_calls(m: &Value, ordered: Option<&Json>) -> std::result::Result<Vec<ToolCall>, String> {
    let (calls, ordered_calls): (Vec<&Value>, Vec<Option<&Json>>) = match (&m["tool_calls"], &m["function_call"]) {
        (Value::Array(calls), _) => {
            let ordered = ordered.and_then(|o| o.get("tool_calls")).and_then(Json::as_array);
            (
                calls.iter().map(|c| &c["function"]).collect(),
                (0..calls.len()).map(|j| ordered.and_then(|o| o.get(j)?.get("function"))).collect(),
            )
        }
        (Value::Null, Value::Null) => return Ok(Vec::new()),
        (Value::Null, call @ Value::Object(_)) => (vec![call], vec![ordered.and_then(|o| o.get("function_call"))]),
        _ => return Err("'tool_calls' must be an array".into()),
    };
    calls
        .iter()
        .zip(ordered_calls)
        .map(|(f, ordered)| {
            let name = f["name"].as_str().ok_or("a tool call has no function name")?.to_string();
            let arguments = match (&f["arguments"], ordered.and_then(|o| o.get("arguments"))) {
                (Value::String(s), _) => s.clone(),
                (Value::Null, _) => "{}".to_string(),
                (_, Some(o)) => o.python(),
                (v, None) => v.to_string(),
            };
            Ok(ToolCall { name, arguments })
        })
        .collect()
}

/// The `tools` (or legacy `functions`) of a request.
fn parse_tools(body: &Value, ordered: Option<&Json>) -> Result<Vec<Tool>> {
    let (key, legacy) = match (&body["tools"], &body["functions"]) {
        (Value::Null, Value::Null) => return Ok(Vec::new()),
        (Value::Null, _) => ("functions", true),
        _ => ("tools", false),
    };
    let items = body[key].as_array().ok_or_else(|| TritError::config(format!("'{key}' must be an array")))?;
    let ordered = ordered.and_then(|o| o.get(key)).and_then(Json::as_array).unwrap_or_default();
    let mut tools: Vec<Tool> = Vec::new();
    for (i, item) in items.iter().enumerate() {
        let at = |what: &str| TritError::config(format!("{key}[{i}]: {what}"));
        let function = if legacy { item } else { &item["function"] };
        if !legacy && item["type"].as_str().is_some_and(|t| t != "function") {
            return Err(at("only tools of type 'function' are supported"));
        }
        if !function.is_object() {
            return Err(at("a tool needs a 'function' object"));
        }
        let name = function["name"].as_str().filter(|n| !n.is_empty()).ok_or_else(|| at("a function needs a 'name'"))?;
        if tools.iter().any(|t| t.name == name) {
            return Err(at(&format!("the function name '{name}' is used twice")));
        }
        let parameters = match &function["parameters"] {
            Value::Null => serde_json::json!({ "type": "object", "properties": {} }),
            p @ (Value::Object(_) | Value::Bool(_)) => p.clone(),
            _ => return Err(at("'parameters' must be a JSON schema object")),
        };
        Schema::compile(&parameters).map_err(|e| at(&format!("invalid 'parameters' schema: {e}")))?;
        let tool = ordered.get(i).cloned().unwrap_or(Json::Null);
        let tool =
            if legacy { Json::Object(vec![("type".into(), Json::String("function".into())), ("function".into(), tool)]) } else { tool };
        tools.push(Tool { name: name.to_string(), parameters, rendered: tool.python() });
    }
    Ok(tools)
}

/// The `tool_choice` (or legacy `function_call`) of a request.
fn parse_tool_choice(body: &Value, tools: &[Tool]) -> Result<ToolChoice> {
    let value = if body["tool_choice"].is_null() { &body["function_call"] } else { &body["tool_choice"] };
    let choice = match value {
        Value::Null => ToolChoice::Auto,
        Value::String(s) => match s.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "required" | "any" => ToolChoice::Required,
            other => bail!(Config, "unknown tool_choice '{other}' (expected auto, none, required or a function)"),
        },
        Value::Object(_) => {
            let name = value["function"]["name"].as_str().or_else(|| value["name"].as_str());
            ToolChoice::Function(name.ok_or_else(|| TritError::config("tool_choice names no function"))?.to_string())
        }
        _ => bail!(Config, "'tool_choice' must be a string or an object"),
    };
    match &choice {
        ToolChoice::Required if tools.is_empty() => bail!(Config, "tool_choice 'required' needs tools"),
        ToolChoice::Function(name) if !tools.iter().any(|t| &t.name == name) => {
            bail!(Config, "tool_choice names the function '{name}', which is not among the tools")
        }
        _ => Ok(choice),
    }
}

/// A `response_format`: `text`, `json_object` or `json_schema` (also a
/// llama.cpp-style `schema` next to the type).
fn parse_response_format(v: &Value) -> Result<ResponseFormat> {
    let schema = |s: &Value| -> Result<Option<Value>> {
        match s {
            Value::Null => Ok(None),
            Value::Object(_) | Value::Bool(_) => {
                Schema::compile(s).map_err(|e| TritError::config(format!("invalid response_format schema: {e}")))?;
                Ok(Some(s.clone()))
            }
            _ => bail!(Config, "the response_format schema must be a JSON schema object"),
        }
    };
    match v {
        Value::Null => Ok(ResponseFormat::Text),
        Value::Object(_) => match v["type"].as_str() {
            Some("text") => Ok(ResponseFormat::Text),
            Some("json_object") => Ok(ResponseFormat::Json { schema: schema(&v["schema"])? }),
            Some("json_schema") => {
                let s = if v["json_schema"]["schema"].is_null() { &v["schema"] } else { &v["json_schema"]["schema"] };
                Ok(ResponseFormat::Json { schema: Some(schema(s)?.ok_or_else(|| TritError::config("json_schema needs a 'schema'"))?) })
            }
            _ => bail!(Config, "response_format type must be text, json_object or json_schema"),
        },
        _ => bail!(Config, "'response_format' must be an object"),
    }
}

/// Text of a message `content`: a string, `null` (assistant tool calls) or
/// an array of parts. Text parts alone are joined by newlines; with images
/// (appended to `images`) the parts are concatenated, every image as an
/// [`IMAGE_PLACEHOLDER`], and the result trimmed, as the chat template of
/// Qwen3.5 lays them out.
fn message_content(content: &Value, images: &mut Vec<ImageRef>) -> std::result::Result<String, String> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let parts = parts.iter().map(part_content).collect::<std::result::Result<Vec<_>, _>>()?;
            let texts: Option<Vec<&str>> = parts.iter().map(|p| if let Part::Text(t) = p { Some(*t) } else { None }).collect();
            if let Some(texts) = texts {
                return Ok(texts.join("\n"));
            }
            let mut out = String::new();
            for part in parts {
                match part {
                    Part::Text(t) => out.push_str(t),
                    Part::Image(image) => {
                        out.push_str(IMAGE_PLACEHOLDER);
                        images.push(image);
                    }
                }
            }
            Ok(out.trim().to_string())
        }
        _ => Err("'content' must be a string or an array of parts".into()),
    }
}

/// One content part.
enum Part<'a> {
    Text(&'a str),
    Image(ImageRef),
}

fn part_content(part: &Value) -> std::result::Result<Part<'_>, String> {
    if let Some(s) = part.as_str() {
        return Ok(Part::Text(s));
    }
    match part["type"].as_str().unwrap_or("text") {
        "text" | "input_text" | "output_text" => {
            part["text"].as_str().map(Part::Text).ok_or_else(|| "a text part has no 'text' string".into())
        }
        "image_url" | "input_image" => images::parse_part(part).map(Part::Image),
        other => Err(format!("content parts of type '{other}' are not supported (text and image_url only)")),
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

    /// llama.cpp `timings` object (`prompt_n` counts only the processed,
    /// uncached tokens; `draft_n` the tokens guessed by speculative decoding).
    pub fn timings(&self) -> Value {
        let s = &self.stats;
        json!({
            "cache_n": self.cached_tokens,
            "prompt_n": s.prompt_tokens, "prompt_ms": s.prefill_secs * 1e3, "prompt_per_second": s.prefill_tokens_per_sec(),
            "predicted_n": s.generated_tokens, "predicted_ms": s.decode_secs * 1e3, "predicted_per_second": s.decode_tokens_per_sec(),
            "draft_n": s.draft_tokens, "draft_n_accepted": s.accepted_tokens,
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
    /// Parser of the streamed reply (a fresh copy parses whole replies).
    parser: ReplyParser,
    fresh: ReplyParser,
    /// Report `reasoning_content`.
    reasoning: bool,
    include_usage: bool,
}

impl ChatDialect {
    /// `splitter` separates the reasoning of a reply (`reasoning_content`);
    /// `tools`: take tool calls out of replies (`tool_calls`).
    pub fn new(meta: Meta, splitter: ReasoningSplitter, tools: bool, include_usage: bool) -> Self {
        let reasoning = splitter.enabled();
        let parser = ReplyParser::new(splitter, tools);
        Self { meta, fresh: parser.clone(), parser, reasoning, include_usage }
    }

    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        self.meta.envelope("chat.completion.chunk", json!([{ "index": 0, "delta": delta, "logprobs": null, "finish_reason": finish }]))
    }

    fn event_chunks(&self, events: Vec<ReplyEvent>) -> Vec<Value> {
        events.into_iter().map(|e| self.chunk(event_delta(e), None)).collect()
    }

    /// `finish_reason`: `tool_calls` when a reply that ended normally made calls.
    fn finish_reason(done: &Finished, calls: usize) -> &'static str {
        if calls > 0 && done.finish == "stop" {
            "tool_calls"
        } else {
            done.finish
        }
    }
}

/// Delta of a streamed chat chunk carrying `event`.
fn event_delta(event: ReplyEvent) -> Value {
    match event {
        ReplyEvent::Reasoning(r) => json!({ "reasoning_content": r }),
        ReplyEvent::Text(t) => json!({ "content": t }),
        ReplyEvent::CallStart { index, id, name } => {
            json!({ "tool_calls": [{ "index": index, "id": id, "type": "function", "function": { "name": name, "arguments": "" } }] })
        }
        ReplyEvent::CallArguments { index, text } => json!({ "tool_calls": [{ "index": index, "function": { "arguments": text } }] }),
    }
}

impl Dialect for ChatDialect {
    fn head(&mut self) -> Vec<Value> {
        vec![self.chunk(json!({ "role": "assistant", "content": "" }), None)]
    }

    fn delta(&mut self, piece: &str) -> Vec<Value> {
        let events = self.parser.push(piece);
        self.event_chunks(events)
    }

    fn tail(&mut self, done: &Finished) -> Vec<Value> {
        let events = self.parser.finish();
        let mut events = self.event_chunks(events);
        let mut last = self.chunk(json!({}), Some(Self::finish_reason(done, self.parser.calls())));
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
        let reply = ParsedReply::parse(self.fresh.clone(), &done.text);
        let mut message = json!({ "role": "assistant", "content": reply.content });
        if self.reasoning {
            message["reasoning_content"] = if reply.reasoning.is_empty() { Value::Null } else { reply.reasoning.into() };
        }
        if !reply.calls.is_empty() {
            if message["content"] == "" {
                message["content"] = Value::Null;
            }
            let calls: Vec<Value> = reply
                .calls
                .iter()
                .map(|(id, name, args)| json!({ "id": id, "type": "function", "function": { "name": name, "arguments": args } }))
                .collect();
            message["tool_calls"] = calls.into();
        }
        let finish = Self::finish_reason(done, reply.calls.len());
        let choices = json!([{ "index": 0, "message": message, "logprobs": null, "finish_reason": finish }]);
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
        let m = parse_messages(&body, None).unwrap();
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
    fn image_parts_become_placeholders_in_order() {
        let png = json!({ "type": "image_url", "image_url": { "url": "data:image/png;base64,iVBO" } });
        let jpeg = json!({ "type": "input_image", "image_url": "data:image/jpeg;base64,/9j/" });
        let body = json!({ "messages": [
            { "role": "user", "content": [{ "type": "text", "text": " Look: " }, png, { "type": "text", "text": "and " }, jpeg] },
            { "role": "assistant", "content": "Two." },
            { "role": "user", "content": [png, "again?"] },
        ]});
        let (m, images) = parse_conversation(&body, None).unwrap();
        // As Qwen3.5's template: parts concatenated, the content trimmed.
        assert_eq!(m[0].content, format!("Look: {IMAGE_PLACEHOLDER}and {IMAGE_PLACEHOLDER}"));
        assert_eq!(m[2].content, format!("{IMAGE_PLACEHOLDER}again?"));
        assert_eq!(
            images,
            [ImageRef::Data(vec![0x89, 0x50, 0x4E]), ImageRef::Data(vec![0xFF, 0xD8, 0xFF]), ImageRef::Data(vec![0x89, 0x50, 0x4E])]
        );
        let system = json!({ "messages": [{ "role": "system", "content": [png] }] });
        assert!(parse_conversation(&system, None).unwrap_err().to_string().contains("system"));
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
            assert!(parse_messages(&bad, None).is_err(), "{bad}");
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
        let body = ChatDialect::new(meta(), ReasoningSplitter::new(true), false, false).body(&done);
        assert_eq!(body["object"], "chat.completion");
        assert_eq!(body["choices"][0]["message"], json!({ "role": "assistant", "content": "Yes.", "reasoning_content": "hmm" }));
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(
            body["usage"],
            json!({ "prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13, "prompt_tokens_details": { "cached_tokens": 4 } })
        );
        assert_eq!(body["timings"]["cache_n"], 4);
        let plain = ChatDialect::new(meta(), ReasoningSplitter::new(false), false, false).body(&done);
        assert_eq!(plain["choices"][0]["message"], json!({ "role": "assistant", "content": done.text }));
    }

    #[test]
    fn chat_chunks() {
        let mut d = ChatDialect::new(meta(), ReasoningSplitter::new(true), false, true);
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

    fn chat(body: Value) -> Result<ChatRequest> {
        ChatRequest::parse(body.to_string().as_bytes(), &body)
    }

    fn weather_tool() -> Value {
        json!({ "type": "function", "function": { "name": "get_weather", "parameters": {
            "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"],
        } } })
    }

    #[test]
    fn chat_requests_with_tools() {
        let user = json!([{ "role": "user", "content": "hi" }]);
        let r = chat(json!({ "messages": user, "tools": [weather_tool()], "parallel_tool_calls": false })).unwrap();
        assert_eq!((r.tools.len(), &r.tool_choice, r.parallel_tool_calls), (1, &ToolChoice::Auto, false));
        assert_eq!(r.tools[0].name, "get_weather");
        assert!(r.tools[0].rendered.starts_with(r#"{"function": {"name": "get_weather", "parameters": {"properties": "#));
        assert_eq!(r.response_format, ResponseFormat::Text);
        let choice = |c: Value| chat(json!({ "messages": user, "tools": [weather_tool()], "tool_choice": c })).map(|r| r.tool_choice);
        assert_eq!(choice(json!("none")).unwrap(), ToolChoice::None);
        assert_eq!(choice(json!("required")).unwrap(), ToolChoice::Required);
        let named = ToolChoice::Function("get_weather".into());
        assert_eq!(choice(json!({ "type": "function", "function": { "name": "get_weather" } })).unwrap(), named);
        assert_eq!(choice(json!({ "type": "function", "name": "get_weather" })).unwrap(), named);
        // Legacy functions / function_call, and tools without parameters.
        let legacy = chat(json!({ "messages": user, "functions": [{ "name": "f" }], "function_call": { "name": "f" } })).unwrap();
        assert_eq!(legacy.tool_choice, ToolChoice::Function("f".into()));
        assert_eq!(legacy.tools[0].rendered, r#"{"type": "function", "function": {"name": "f"}}"#);
        assert_eq!(legacy.tools[0].parameters, json!({ "type": "object", "properties": {} }));
        let formats = |f: Value| chat(json!({ "messages": user, "response_format": f })).map(|r| r.response_format);
        assert_eq!(formats(json!({ "type": "json_object" })).unwrap(), ResponseFormat::Json { schema: None });
        let schema = json!({ "type": "object", "properties": { "a": { "type": "integer" } } });
        let strict = json!({ "type": "json_schema", "json_schema": { "name": "x", "schema": schema, "strict": true } });
        assert_eq!(formats(strict).unwrap(), ResponseFormat::Json { schema: Some(schema.clone()) });
        assert_eq!(formats(json!({ "type": "json_object", "schema": schema })).unwrap(), ResponseFormat::Json { schema: Some(schema) });
    }

    #[test]
    fn chat_request_errors() {
        let user = json!([{ "role": "user", "content": "hi" }]);
        for bad in [
            json!({ "tools": {} }),
            json!({ "tools": [{ "type": "function" }] }),
            json!({ "tools": [{ "type": "retrieval", "function": { "name": "f" } }] }),
            json!({ "tools": [{ "type": "function", "function": { "description": "no name" } }] }),
            json!({ "tools": [weather_tool(), weather_tool()] }),
            json!({ "tools": [{ "type": "function", "function": { "name": "f", "parameters": "x" } }] }),
            json!({ "tools": [{ "type": "function", "function": { "name": "f", "parameters": { "$ref": "#/nowhere" } } }] }),
            json!({ "tools": [weather_tool()], "tool_choice": { "type": "function", "function": { "name": "other" } } }),
            json!({ "tools": [weather_tool()], "tool_choice": "sometimes" }),
            json!({ "tool_choice": "required" }),
            json!({ "response_format": { "type": "yaml" } }),
            json!({ "response_format": { "type": "json_schema", "json_schema": { "name": "x" } } }),
            json!({ "messages": [{ "role": "assistant", "content": null, "tool_calls": [{ "function": {} }] }] }),
        ] {
            let mut body = bad.clone();
            if body["messages"].is_null() {
                body["messages"] = user.clone();
            }
            assert!(chat(body).is_err(), "{bad}");
        }
    }

    #[test]
    fn messages_with_tool_calls_and_reasoning() {
        let raw = r#"{"messages": [
            {"role": "assistant", "content": null, "reasoning_content": "think", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"x\":1}"}},
                {"id": "c2", "type": "function", "function": {"name": "g", "arguments": {"z": 1, "a": [2.50]}}}
            ]},
            {"role": "assistant", "content": "ok", "function_call": {"name": "h", "arguments": "{}"}, "reasoning": "r"}
        ]}"#;
        let body: Value = serde_json::from_str(raw).unwrap();
        let m = ChatRequest::parse(raw.as_bytes(), &body).unwrap().messages;
        assert_eq!(m[0].reasoning.as_deref(), Some("think"));
        let calls: Vec<(&str, &str)> = m[0].tool_calls.iter().map(|c| (c.name.as_str(), c.arguments.as_str())).collect();
        // String arguments are kept verbatim, objects written in their key order.
        assert_eq!(calls, [("f", r#"{"x":1}"#), ("g", r#"{"z": 1, "a": [2.5]}"#)]);
        assert_eq!((m[1].tool_calls[0].name.as_str(), m[1].reasoning.as_deref()), ("h", Some("r")));
    }

    #[test]
    fn format_instructions_go_into_the_system_prompt() {
        let mut r =
            chat(json!({ "messages": [{ "role": "user", "content": "hi" }], "response_format": { "type": "json_object" } })).unwrap();
        r.add_format_instruction();
        assert_eq!(r.messages[0], ChatMessage::new(Role::System, "Respond with a JSON object only."));
        let schema = json!({ "type": "object" });
        let mut r = chat(json!({
            "messages": [{ "role": "system", "content": "Be brief." }, { "role": "user", "content": "hi" }],
            "response_format": { "type": "json_schema", "json_schema": { "schema": schema } },
        }))
        .unwrap();
        r.add_format_instruction();
        assert_eq!(
            r.messages[0].content,
            "Be brief.\n\nRespond with a JSON object only. It must match this JSON schema:\n{\"type\":\"object\"}"
        );
        assert_eq!(r.messages.len(), 2);
    }

    const CALL_REPLY: &str = "Checking.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

    #[test]
    fn chat_body_with_tool_calls() {
        let body = ChatDialect::new(meta(), ReasoningSplitter::new(false), true, false).body(&finished(CALL_REPLY));
        let choice = &body["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(choice["message"]["content"], "Checking.");
        let call = &choice["message"]["tool_calls"][0];
        assert!(call["id"].as_str().unwrap().starts_with("call_"));
        assert_eq!(
            (&call["type"], &call["function"]),
            (&json!("function"), &json!({ "name": "get_weather", "arguments": "{\"city\": \"Paris\"}" }))
        );
        let only_call = ChatDialect::new(meta(), ReasoningSplitter::new(false), true, false).body(&finished(&CALL_REPLY[10..]));
        assert_eq!(only_call["choices"][0]["message"]["content"], Value::Null);
        // Without tools in the request, the text is not parsed.
        let no_tools = ChatDialect::new(meta(), ReasoningSplitter::new(false), false, false).body(&finished(CALL_REPLY));
        assert_eq!(
            (&no_tools["choices"][0]["message"]["content"], &no_tools["choices"][0]["finish_reason"]),
            (&json!(CALL_REPLY), &json!("stop"))
        );
    }

    #[test]
    fn chat_chunks_with_tool_calls() {
        let mut d = ChatDialect::new(meta(), ReasoningSplitter::new(false), true, false);
        let mut chunks: Vec<Value> = CALL_REPLY.as_bytes().chunks(3).flat_map(|p| d.delta(std::str::from_utf8(p).unwrap())).collect();
        chunks.extend(d.tail(&finished("")));
        let deltas: Vec<&Value> = chunks.iter().map(|c| &c["choices"][0]["delta"]).collect();
        let content: String = deltas.iter().filter_map(|d| d["content"].as_str()).collect();
        assert_eq!(content, "Checking.");
        let calls: Vec<&Value> = deltas.iter().filter_map(|d| d["tool_calls"].as_array()).map(|c| &c[0]).collect();
        assert_eq!(
            (&calls[0]["index"], &calls[0]["type"], &calls[0]["function"]["name"]),
            (&json!(0), &json!("function"), &json!("get_weather"))
        );
        assert!(calls[0]["id"].as_str().unwrap().starts_with("call_"));
        assert!(calls[1..].iter().all(|c| c["id"].is_null() && c["index"] == 0));
        let args: String = calls.iter().filter_map(|c| c["function"]["arguments"].as_str()).collect();
        assert_eq!(args, "{\"city\": \"Paris\"}");
        assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");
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
