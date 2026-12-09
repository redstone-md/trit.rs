//! Response bodies and streamed chunks of each endpoint.

use serde_json::{json, Value};

use crate::inference::tools::{ParsedReply, ReplyEvent, ReplyParser};
use crate::inference::{GenerationStats, ReasoningSplitter};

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
