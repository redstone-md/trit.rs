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

/// How a chat reply reports the tool calls it makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallStyle {
    /// No tools were offered: all text is content.
    None,
    /// `tool_calls`, finishing with `tool_calls`.
    Tools,
    /// The deprecated `function_call` (one call), finishing with `function_call`.
    Functions,
}

/// `/v1/chat/completions`: `chat.completion` / `chat.completion.chunk`.
pub struct ChatDialect {
    meta: Meta,
    /// Parser of the streamed reply (a fresh copy parses whole replies).
    parser: ReplyParser,
    fresh: ReplyParser,
    /// Report `reasoning_content`.
    reasoning: bool,
    calls: CallStyle,
    include_usage: bool,
}

impl ChatDialect {
    /// `splitter` separates the reasoning of a reply (`reasoning_content`);
    /// `calls` says whether and how tool calls are taken out of replies.
    pub fn new(meta: Meta, splitter: ReasoningSplitter, calls: CallStyle, include_usage: bool) -> Self {
        let reasoning = splitter.enabled();
        let parser = ReplyParser::new(splitter, calls != CallStyle::None);
        Self { meta, fresh: parser.clone(), parser, reasoning, calls, include_usage }
    }

    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        self.meta.envelope("chat.completion.chunk", json!([{ "index": 0, "delta": delta, "logprobs": null, "finish_reason": finish }]))
    }

    fn event_chunks(&self, events: Vec<ReplyEvent>) -> Vec<Value> {
        events.into_iter().filter_map(|e| self.event_delta(e)).map(|d| self.chunk(d, None)).collect()
    }

    /// Delta of a streamed chat chunk carrying `event` (none for a second legacy call).
    fn event_delta(&self, event: ReplyEvent) -> Option<Value> {
        let legacy = self.calls == CallStyle::Functions;
        Some(match event {
            ReplyEvent::Reasoning(r) => json!({ "reasoning_content": r }),
            ReplyEvent::Text(t) => json!({ "content": t }),
            ReplyEvent::CallStart { index, .. } | ReplyEvent::CallArguments { index, .. } if legacy && index > 0 => return None,
            ReplyEvent::CallStart { name, .. } if legacy => json!({ "function_call": { "name": name, "arguments": "" } }),
            ReplyEvent::CallArguments { text, .. } if legacy => json!({ "function_call": { "arguments": text } }),
            ReplyEvent::CallStart { index, id, name } => {
                json!({ "tool_calls": [{ "index": index, "id": id, "type": "function", "function": { "name": name, "arguments": "" } }] })
            }
            ReplyEvent::CallArguments { index, text } => json!({ "tool_calls": [{ "index": index, "function": { "arguments": text } }] }),
        })
    }

    /// `finish_reason`: `tool_calls` (or `function_call`) when a reply that ended normally made calls.
    fn finish_reason(&self, done: &Finished, calls: usize) -> &'static str {
        match self.calls {
            _ if calls == 0 || done.finish != "stop" => done.finish,
            CallStyle::Functions => "function_call",
            _ => "tool_calls",
        }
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
        let mut last = self.chunk(json!({}), Some(self.finish_reason(done, self.parser.calls())));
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
            let function = |name: &str, args: &str| json!({ "name": name, "arguments": args });
            if self.calls == CallStyle::Functions {
                let (_, name, args) = &reply.calls[0];
                message["function_call"] = function(name, args);
            } else {
                let calls =
                    reply.calls.iter().map(|(id, name, args)| json!({ "id": id, "type": "function", "function": function(name, args) }));
                message["tool_calls"] = calls.collect::<Vec<_>>().into();
            }
        }
        let finish = self.finish_reason(done, reply.calls.len());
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
