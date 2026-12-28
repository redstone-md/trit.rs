//! `trit serve` structured output: recursive and combined schemas, in
//! `response_format` and as tool parameters.

mod common;

use std::net::SocketAddr;

use serde_json::{json, Value};

use common::server::{
    post, post_raw, serve, serve_with, start_tools, start_tools_with, stream_chunks, Guesses, Reply, ALPHABET, JSON_CHARS,
};
use trit::inference::{ChatTemplate, Thinking};
use trit::prelude::*;
use trit::tokenizer::HfBpeTokenizer;

/// A chat request with the fields of `extra`.
fn chat(addr: SocketAddr, extra: Value) -> Reply {
    let mut body = json!({ "messages": [{ "role": "user", "content": "Fill it in." }], "max_tokens": 120, "temperature": 1.0, "seed": 3 });
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    post(addr, "/v1/chat/completions", &body)
}

fn json_schema(schema: &Value) -> Value {
    json!({ "response_format": { "type": "json_schema", "json_schema": { "name": "s", "schema": schema } } })
}

/// A request whose reply must call a tool taking `parameters`.
fn required_tool(parameters: &Value) -> Value {
    json!({ "tools": [{ "type": "function", "function": { "name": "f", "parameters": parameters } }], "tool_choice": "required" })
}

/// The value a reply gave: its content, or the arguments of its first call.
fn value(reply: &Reply) -> Value {
    assert_eq!(reply.status, 200, "{}", reply.body);
    let v = reply.json();
    let message = &v["choices"][0]["message"];
    let text = message["tool_calls"][0]["function"]["arguments"].as_str().or(message["content"].as_str());
    let text = text.unwrap_or_else(|| panic!("{v}"));
    serde_json::from_str(text).unwrap_or_else(|e| panic!("{e}: {text}"))
}

/// The value of a reply that follows `schema`, as its content and as the arguments of a call.
fn values(addr: SocketAddr, schema: &Value) -> [Value; 2] {
    [json_schema(schema), required_tool(schema)].map(|extra| value(&chat(addr, extra)))
}

#[test]
fn a_schema_of_self_references_does_not_take_the_server_down() {
    let addr = start_tools();
    let mut alternatives = vec![json!({ "$ref": "#" }); 8];
    alternatives.push(json!({ "type": "null" }));
    assert_eq!(values(addr, &json!({ "anyOf": alternatives })), [Value::Null, Value::Null]);
    let strings = json!({ "anyOf": [{ "$ref": "#" }, { "$ref": "#" }, { "type": "string" }] });
    assert!(value(&chat(addr, json_schema(&strings))).is_string());
    // (Arguments given as a string are passed on as the text in it.)
    assert_eq!(chat(addr, required_tool(&strings)).status, 200);
    // The server is still there.
    assert!(value(&chat(addr, json!({ "response_format": { "type": "json_object" } }))).is_object());
}

#[test]
fn recursive_schemas_give_whole_values() {
    let addr = start_tools();
    for next in [json!([{ "$ref": "#/$defs/Node" }, { "type": "null" }]), json!([{ "type": "null" }, { "$ref": "#/$defs/Node" }])] {
        let schema = json!({
            "$defs": { "Node": {
                "type": "object",
                "properties": { "value": { "type": "integer" }, "next": { "anyOf": next } },
                "required": ["value", "next"],
                "additionalProperties": false,
            } },
            "$ref": "#/$defs/Node",
        });
        for list in values(addr, &schema) {
            let mut node = &list;
            while !node.is_null() {
                let o = node.as_object().unwrap_or_else(|| panic!("{list}"));
                assert!(o.len() == 2 && o["value"].is_i64(), "{list}");
                node = &o["next"];
            }
        }
    }
}

#[test]
fn schemas_that_cannot_be_followed_are_invalid_requests() {
    let addr = start_tools();
    let endless = json!({ "type": "object", "properties": { "a": { "$ref": "#" } }, "required": ["a"] });
    let looped = json!({ "allOf": [{ "$ref": "#" }, { "type": "object" }] });
    for (schema, message) in [(endless, "no value of at most"), (looped, "'allOf'")] {
        for (extra, field) in [(json_schema(&schema), "response_format"), (required_tool(&schema), "tools[0]")] {
            let reply = chat(addr, extra);
            assert_eq!(reply.status, 400, "{}", reply.body);
            let error = reply.json()["error"]["message"].as_str().unwrap().to_string();
            assert!(error.contains(message) && error.contains(field), "{error}");
        }
    }
}

#[test]
fn replies_keep_the_key_order_of_the_schema() {
    let addr = start_tools();
    let schema = r#"{"type": "object", "properties": {"reasoning": {"type": "string", "enum": ["b", "c"]}, "answer": {"type": "boolean"}},
                      "required": ["answer", "reasoning"], "additionalProperties": false}"#;
    for seed in 0..6 {
        let raw = format!(
            r#"{{"messages": [{{"role": "user", "content": "Is it?"}}], "max_tokens": 120, "temperature": 1.0, "seed": {seed},
                "response_format": {{"type": "json_schema", "json_schema": {{"name": "s", "schema": {schema}}}}}}}"#
        );
        let v = post_raw(addr, "/v1/chat/completions", &raw).json();
        let content = v["choices"][0]["message"]["content"].as_str().unwrap_or_else(|| panic!("{v}"));
        assert!(content.find("reasoning").unwrap() < content.find("answer").unwrap(), "{content}");
    }
}

/// The finish reasons of the choices of `reply`, whole or streamed.
fn finishes(reply: &Reply, stream: bool) -> Vec<String> {
    assert_eq!(reply.status, 200, "{}", reply.body);
    let chunks = if stream { stream_chunks(reply) } else { vec![reply.json()] };
    let choices = chunks.iter().flat_map(|c| c["choices"].as_array().unwrap());
    choices.filter_map(|c| c["finish_reason"].as_str()).map(String::from).collect()
}

/// `body` with the fields of `extra`.
fn with(mut body: Value, extra: Value) -> Value {
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    body
}

#[test]
fn a_reply_closed_for_its_limit_reports_length() {
    // Greedy, the random model pads with whitespace until its reply is closed for it.
    let text = json!({ "type": "object", "properties": { "content": { "type": "string" } }, "required": ["content"], "additionalProperties": false });
    const LIMIT: usize = 60;
    for extra in [json_schema(&text), with(required_tool(&text), json!({ "parallel_tool_calls": false }))] {
        let whole = chat(start_tools(), with(extra.clone(), json!({ "max_tokens": LIMIT, "temperature": 0 }))).json();
        let context = whole["usage"]["prompt_tokens"].as_u64().unwrap() as usize + LIMIT;
        let template = ChatTemplate::ChatMl { think: Thinking::Unsupported };
        let small = serve(format!("{ALPHABET}{JSON_CHARS}"), template, context, Guesses::None);
        for (addr, limit) in [(start_tools(), LIMIT), (start_tools_with(Guesses::Draft), LIMIT), (small, 2000)] {
            for (stream, n) in [(false, 1), (true, 1), (false, 2), (true, 2)] {
                let shape = json!({ "max_tokens": limit, "temperature": 0, "stream": stream, "n": n, "logprobs": true });
                let reply = chat(addr, with(extra.clone(), shape));
                assert_eq!(finishes(&reply, stream), vec!["length"; n], "{}", reply.body);
                if !stream {
                    // What was written is still a whole value.
                    assert!(value(&reply)["content"].is_string(), "{}", reply.body);
                    // A character a token: the end of the turn is not among the log-probabilities.
                    let choice = &reply.json()["choices"][0];
                    if let Some(content) = choice["message"]["content"].as_str() {
                        assert_eq!(choice["logprobs"]["content"].as_array().unwrap().len(), content.len(), "{}", reply.body);
                    }
                }
            }
        }
    }
}

#[test]
fn a_reply_that_ends_by_itself_just_in_time_is_complete() {
    let addr = start_tools();
    let schema = json!({ "type": "object", "properties": { "a": { "type": "boolean" }, "b": { "enum": ["x", "yes"] } }, "required": ["a", "b"], "additionalProperties": false });
    let single = with(required_tool(&schema), json!({ "parallel_tool_calls": false }));
    for (extra, finish) in [(json_schema(&schema), "stop"), (single, "tool_calls")] {
        for seed in 0..5 {
            let run = |limit: u64| chat(addr, with(extra.clone(), json!({ "max_tokens": limit, "seed": seed, "logprobs": true })));
            let free = run(300);
            assert_eq!(finishes(&free, false), [finish], "{}", free.body);
            let free = free.json();
            let used = free["usage"]["completion_tokens"].as_u64().unwrap();
            // With exactly the tokens it needs, the reply is the same...
            let exact = run(used);
            assert_eq!(finishes(&exact, false), [finish], "{}", exact.body);
            let exact = exact.json();
            let (want, got) = (&free["choices"][0], &exact["choices"][0]);
            assert_eq!(got["message"]["content"], want["message"]["content"]);
            assert_eq!(got["message"]["tool_calls"][0]["function"], want["message"]["tool_calls"][0]["function"]);
            // ...with one less it is cut, or does not fit at all.
            let short = run(used - 1);
            if short.status != 400 {
                assert_eq!(finishes(&short, false), ["length"], "{}", short.body);
                value(&short);
            }
        }
    }
}

/// The bias that bans the tokens of `text` for the server of [`start_tools`].
fn ban(text: &str) -> Value {
    let tok = CharTokenizer::from_text(&format!("{ALPHABET}{JSON_CHARS}"));
    tok.encode(text).iter().map(|t| (t.to_string(), json!(-100))).collect::<serde_json::Map<_, _>>().into()
}

#[test]
fn bans_leave_whole_replies_or_ones_reported_as_cut() {
    let schema = |of: Value| json!({ "type": "object", "properties": { "a": of }, "required": ["a"], "additionalProperties": false });
    for guesses in [Guesses::None, Guesses::Draft] {
        let addr = start_tools_with(guesses);
        // A tool call is closed without its usual newline.
        let call = with(required_tool(&schema(json!({ "type": "string" }))), json!({ "temperature": 0, "max_tokens": 60 }));
        for n in [1, 2] {
            let reply = chat(addr, with(call.clone(), json!({ "n": n, "parallel_tool_calls": false, "logit_bias": ban("\n") })));
            assert_eq!(finishes(&reply, false), vec!["length"; n], "{}", reply.body);
            assert!(value(&reply)["a"].is_string());
        }
        // The only value there is cannot be written: the reply is no complete one.
        for extra in [json_schema(&schema(json!({ "const": "x!" }))), required_tool(&schema(json!({ "const": "x!" })))] {
            for (stream, n) in [(false, 1), (true, 1), (false, 2)] {
                let reply = chat(addr, with(extra.clone(), json!({ "logit_bias": ban("!"), "stream": stream, "n": n })));
                assert_eq!(finishes(&reply, stream), vec!["length"; n], "{}", reply.body);
            }
        }
    }
}

/// The Qwen-like tokenizer with the tags of tool calls as tokens, the closing
/// one being 263, and `\u{4F4F}` (E4 BD 8F) once and twice.
fn tagged_tokenizer() -> HfBpeTokenizer {
    let mut v: Value = serde_json::from_str(&trit::testing::qwen_like_tokenizer_json()).unwrap();
    for (i, tag) in ["<tool_call>", "</tool_call>"].iter().enumerate() {
        let token = json!({ "id": 262 + i, "content": tag, "special": false, "normalized": false, "lstrip": false, "rstrip": false, "single_word": false });
        v["added_tokens"].as_array_mut().unwrap().push(token);
    }
    for (id, merge) in (264..).zip(["\u{E4} \u{BD}", "\u{E4}\u{BD} \u{131}", "\u{E4}\u{BD}\u{131} \u{E4}\u{BD}\u{131}"]) {
        v["model"]["vocab"][merge.replace(' ', "")] = json!(id);
        v["model"]["merges"].as_array_mut().unwrap().push(json!(merge));
    }
    HfBpeTokenizer::from_tokenizer_json(&v.to_string()).unwrap()
}

/// A server whose tokenizer is [`tagged_tokenizer`].
fn start_tagged() -> SocketAddr {
    serve_with(tagged_tokenizer, ChatTemplate::ChatMl { think: Thinking::Unsupported }, 1024, Guesses::None)
}

#[test]
fn the_closing_tag_as_a_stop_string_ends_the_reply_after_the_call() {
    let addr = start_tagged();
    let schema =
        json!({ "type": "object", "properties": { "a": { "type": "boolean" } }, "required": ["a"], "additionalProperties": false });
    for (choice, stream) in [("auto", false), ("auto", true), ("required", false), ("required", true)] {
        // The model opens a call as soon as it may.
        let shape = json!({ "tool_choice": choice, "stream": stream, "logit_bias": { "262": 100 }, "max_tokens": 400 });
        for (stop, seed) in [(json!(null), 0), (json!(["</tool_call>"]), 0), (json!(["</tool_call>"]), 1)] {
            // Another call may follow the first one but after a stop string.
            let more = json!({ "stop": stop, "seed": seed, "parallel_tool_calls": !stop.is_null() });
            let reply = chat(addr, with(with(required_tool(&schema), shape.clone()), more));
            assert_eq!(finishes(&reply, stream), ["tool_calls"], "{choice}, stop {stop}: {}", reply.body);
            let arguments: String = if stream {
                let chunks = stream_chunks(&reply);
                let calls = chunks.iter().map(|c| &c["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]);
                calls.filter_map(Value::as_str).collect()
            } else {
                let calls = &reply.json()["choices"][0]["message"]["tool_calls"];
                assert_eq!(calls.as_array().unwrap().len(), 1, "{}", reply.body);
                calls[0]["function"]["arguments"].as_str().unwrap().into()
            };
            let arguments: Value = serde_json::from_str(&arguments).unwrap_or_else(|e| panic!("{e}: {arguments:?}"));
            assert!(arguments["a"].is_boolean(), "{arguments}");
        }
    }
}

#[test]
fn a_reply_of_the_least_max_tokens_is_whole() {
    let (addr, tok) = (start_tagged(), tagged_tokenizer());
    // Two of these are a token, and no other place splits them.
    let long = "\u{4F4F}".repeat(80);
    let schema = json!({ "type": "object", "properties": { &long: { "type": "string" }, "b": { "const": long } }, "required": [&long, "b"], "additionalProperties": false });
    let shortest = format!("{{\"{long}\":\"\",\"b\":\"{long}\"}}");
    let least = tok.encode(&shortest).len() + 1;
    assert!(least < 100);
    let reply = |limit: usize| chat(addr, with(json_schema(&schema), json!({ "max_tokens": limit })));
    let refused = reply(least - 1);
    assert!(refused.status == 400 && refused.body.contains(&format!("at least {least} tokens")), "{}", refused.body);
    assert_eq!(value(&reply(least)), serde_json::from_str::<Value>(&shortest).unwrap());
}

#[test]
fn the_least_max_tokens_counts_the_bans() {
    let addr = start_tagged();
    let tool = with(required_tool(&json!({ "type": "object", "additionalProperties": false })), json!({ "temperature": 0 }));
    let reply = |limit: u64, bias: &Value| chat(addr, with(tool.clone(), json!({ "max_tokens": limit, "logit_bias": bias })));
    // The least limit that is accepted is enough for a whole call.
    let [free, banned] = [json!({}), json!({ "263": -100 })].map(|bias| {
        let least = (1..100).find(|&limit| reply(limit, &bias).status == 200).unwrap();
        assert_eq!(value(&reply(least, &bias)), json!({}));
        let refused = reply(least - 1, &bias).json()["error"]["message"].as_str().unwrap().to_string();
        assert!(refused.contains(&format!("at least {least} tokens")), "{refused}");
        least
    });
    assert_eq!(banned, free + "</tool_call>".len() as u64 - 1);
}
