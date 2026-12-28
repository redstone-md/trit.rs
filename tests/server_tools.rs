//! `trit serve` tool calling and structured output: constrained tool calls,
//! JSON response formats, and speculative decoding giving the same replies.

mod common;

use std::net::SocketAddr;

use serde_json::{json, Value};

use common::server::{chat_request, post, start_tools, start_tools_with, stream_chunks, Guesses, Reply};

fn tools() -> Value {
    json!([
        { "type": "function", "function": { "name": "get_weather", "description": "Weather of a city", "parameters": {
            "type": "object",
            "properties": { "city": { "type": "string" }, "unit": { "enum": ["celsius", "fahrenheit"] }, "days": { "type": "integer" } },
            "required": ["city", "unit"],
            "additionalProperties": false,
        } } },
        { "type": "function", "function": { "name": "now", "parameters": { "type": "object", "properties": {} } } },
    ])
}

fn tool_request(extra: Value) -> Value {
    let mut body = json!({
        "model": "tiny", "max_tokens": 120, "tools": tools(),
        "messages": [{ "role": "system", "content": "Use tools." }, { "role": "user", "content": "Weather in Paris?" }],
    });
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    body
}

/// Check that a tool call is well-formed and fits the schema of `tools()`.
fn check_call(call: &Value) -> (String, Value) {
    assert!(call["id"].as_str().unwrap().starts_with("call_"), "{call}");
    assert_eq!(call["type"], "function");
    let name = call["function"]["name"].as_str().unwrap().to_string();
    let args: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap_or_else(|e| panic!("{e}: {call}"));
    let o = args.as_object().unwrap_or_else(|| panic!("arguments must be an object: {call}"));
    if name == "get_weather" {
        assert!(o["city"].is_string() && ["celsius", "fahrenheit"].contains(&o["unit"].as_str().unwrap()), "{args}");
        assert!(o.keys().all(|k| ["city", "unit", "days"].contains(&k.as_str())), "{args}");
        assert!(o.get("days").is_none_or(Value::is_i64), "{args}");
    } else {
        assert_eq!(name, "now");
    }
    (name, args)
}

#[test]
fn required_tool_choice_always_gives_well_formed_calls() {
    let addr = start_tools();
    // Even a random model writes valid calls under the constraint, whatever it samples.
    for seed in 0..6 {
        for parallel in [true, false] {
            let body =
                tool_request(json!({ "tool_choice": "required", "temperature": 1.0, "seed": seed, "parallel_tool_calls": parallel }));
            let reply = post(addr, "/v1/chat/completions", &body);
            assert_eq!(reply.status, 200, "{}", reply.body);
            let v = reply.json();
            let message = &v["choices"][0]["message"];
            let calls = message["tool_calls"].as_array().unwrap_or_else(|| panic!("no tool calls: {v}"));
            assert!(!calls.is_empty() && (parallel || calls.len() == 1), "{v}");
            calls.iter().for_each(|c| drop(check_call(c)));
            assert!(["tool_calls", "length"].contains(&v["choices"][0]["finish_reason"].as_str().unwrap()), "{v}");
            assert!(v["usage"]["completion_tokens"].as_u64().unwrap() <= 120);
        }
    }
    // A named function, greedy.
    let body = tool_request(json!({ "tool_choice": { "type": "function", "function": { "name": "now" } }, "temperature": 0 }));
    let v = post(addr, "/v1/chat/completions", &body).json();
    let calls = v["choices"][0]["message"]["tool_calls"].as_array().unwrap();
    assert_eq!(check_call(&calls[0]).0, "now");
    assert!(calls.iter().all(|c| c["function"]["name"] == "now"));
}

#[test]
fn streamed_tool_calls_match_the_whole_reply() {
    let addr = start_tools();
    let body = tool_request(json!({ "tool_choice": "required", "temperature": 0, "parallel_tool_calls": false }));
    let whole = post(addr, "/v1/chat/completions", &body).json();
    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let chunks = stream_chunks(&post(addr, "/v1/chat/completions", &streamed));
    let deltas: Vec<&Value> = chunks.iter().map(|c| &c["choices"][0]["delta"]).collect();
    let parts: Vec<&Value> = deltas.iter().filter_map(|d| d["tool_calls"].as_array()).flatten().collect();
    // The first piece names the function, later ones carry argument text.
    assert!(parts[0]["id"].as_str().unwrap().starts_with("call_") && parts[0]["function"]["name"].is_string());
    assert!(parts[1..].iter().all(|p| p["id"].is_null() && p["function"]["name"].is_null() && p["index"] == 0));
    let args: String = parts.iter().filter_map(|p| p["function"]["arguments"].as_str()).collect();
    let call = &whole["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(
        (parts[0]["function"]["name"].as_str(), args.as_str()),
        (call["function"]["name"].as_str(), call["function"]["arguments"].as_str().unwrap())
    );
    // No tool-call markup leaks into the content.
    let content: String = deltas.iter().filter_map(|d| d["content"].as_str()).collect();
    assert!(!content.contains("tool_call"), "{content:?}");
    let finish = chunks.iter().rev().find_map(|c| c["choices"][0]["finish_reason"].as_str()).unwrap();
    assert_eq!(finish, whole["choices"][0]["finish_reason"]);
}

#[test]
fn auto_and_none_tool_choices() {
    let addr = start_tools();
    for seed in 0..4 {
        let v = post(addr, "/v1/chat/completions", &tool_request(json!({ "temperature": 1.0, "seed": seed }))).json();
        let message = &v["choices"][0]["message"];
        // Whatever the model chose, calls are well-formed and the text is free of markup.
        for call in message["tool_calls"].as_array().into_iter().flatten() {
            check_call(call);
        }
        assert!(message["content"].as_str().is_none_or(|c| !c.contains("<tool_call>")), "{v}");
        let none =
            post(addr, "/v1/chat/completions", &tool_request(json!({ "temperature": 1.0, "seed": seed, "tool_choice": "none" }))).json();
        assert!(none["choices"][0]["message"]["tool_calls"].is_null(), "{none}");
    }
    let bad =
        post(addr, "/v1/chat/completions", &tool_request(json!({ "tool_choice": { "type": "function", "function": { "name": "rm" } } })));
    assert_eq!(bad.status, 400);
    assert!(bad.json()["error"]["message"].as_str().unwrap().contains("rm"));
}

#[test]
fn small_limits_give_whole_calls_or_an_error() {
    let addr = start_tools();
    let request = |limit: u64, format: Value| {
        let extra = json!({ "tool_choice": "required", "temperature": 1.0, "seed": limit, "max_tokens": limit, "response_format": format });
        post(addr, "/v1/chat/completions", &tool_request(extra))
    };
    for format in [Value::Null, json!({ "type": "json_object" })] {
        // A limit the required call cannot fit in is refused up front...
        let refused = request(1, format.clone());
        assert_eq!(refused.status, 400, "{}", refused.body);
        let message = refused.json()["error"]["message"].as_str().unwrap().to_string();
        assert!(message.contains("max_tokens 1 is too small"), "{message}");
        let needed: u64 = message.split("at least ").nth(1).and_then(|m| m.split(' ').next()).unwrap().parse().unwrap();
        assert_eq!(request(needed - 1, format.clone()).status, 400);
        // ...and from the shortest fitting one up, the call is whole and the text free of markup.
        for limit in needed..needed + 12 {
            let v = request(limit, format.clone()).json();
            let message = &v["choices"][0]["message"];
            let calls = message["tool_calls"].as_array().unwrap_or_else(|| panic!("max_tokens {limit}: {v}"));
            calls.iter().for_each(|c| drop(check_call(c)));
            assert!(message["content"].as_str().is_none_or(|c| !c.contains("tool_call")), "{v}");
            assert!(v["usage"]["completion_tokens"].as_u64().unwrap() <= limit);
            // At the shortest limit the call was written for the model, which wanted another one.
            if limit == needed {
                assert_eq!(v["choices"][0]["finish_reason"], "length", "{v}");
            }
        }
    }
    let schema = json!({ "type": "json_schema", "json_schema": { "name": "s", "schema": {
        "type": "object", "properties": { "name": { "type": "string" }, "age": { "type": "integer" } }, "required": ["name", "age"],
    } } });
    let body = json!({ "messages": [{ "role": "user", "content": "Who?" }], "max_tokens": 3, "response_format": schema });
    let refused = post(addr, "/v1/chat/completions", &body);
    assert_eq!(refused.status, 400, "{}", refused.body);
}

#[test]
fn legacy_functions_get_a_function_call() {
    let addr = start_tools();
    let functions: Vec<Value> = tools().as_array().unwrap().iter().map(|t| t["function"].clone()).collect();
    let mut body = tool_request(json!({ "function_call": { "name": "get_weather" }, "temperature": 0 }));
    body.as_object_mut().unwrap().remove("tools");
    body["functions"] = functions.into();
    let v = post(addr, "/v1/chat/completions", &body).json();
    let (message, finish) = (&v["choices"][0]["message"], &v["choices"][0]["finish_reason"]);
    assert!(message["tool_calls"].is_null() && ["function_call", "length"].contains(&finish.as_str().unwrap()), "{v}");
    let call = json!({ "id": "call_x", "type": "function", "function": message["function_call"] });
    assert_eq!(check_call(&call).0, "get_weather");
    // Streamed: `function_call` deltas, the name first.
    body["stream"] = json!(true);
    let chunks = stream_chunks(&post(addr, "/v1/chat/completions", &body));
    let parts: Vec<&Value> = chunks.iter().map(|c| &c["choices"][0]["delta"]["function_call"]).filter(|p| !p.is_null()).collect();
    assert_eq!(parts[0]["name"], "get_weather");
    let args: String = parts.iter().filter_map(|p| p["arguments"].as_str()).collect();
    assert_eq!(args, message["function_call"]["arguments"].as_str().unwrap());
    assert!(chunks.iter().all(|c| c["choices"][0]["delta"]["tool_calls"].is_null()));
    assert_eq!(chunks.iter().rev().find_map(|c| c["choices"][0]["finish_reason"].as_str()), finish.as_str());
    // Every choice of a request reports its call so (greedy: the same one).
    (body["stream"], body["n"]) = (json!(false), json!(2));
    let v = post(addr, "/v1/chat/completions", &body).json();
    for (i, choice) in v["choices"].as_array().unwrap().iter().enumerate() {
        assert_eq!((&choice["index"], &choice["message"], &choice["finish_reason"]), (&json!(i), message, finish), "{v}");
    }
}

#[test]
fn json_response_formats_always_parse() {
    let addr = start_tools();
    let schema = json!({ "type": "object", "properties": { "answer": { "type": "string" }, "score": { "type": "number" } }, "required": ["score"], "additionalProperties": false });
    for seed in 0..6 {
        for format in [json!({ "type": "json_object" }), json!({ "type": "json_schema", "json_schema": { "name": "s", "schema": schema } })]
        {
            let body = json!({
                "messages": [{ "role": "user", "content": "Rate it." }], "max_tokens": 40, "temperature": 1.0, "seed": seed,
                "response_format": format,
            });
            let v = post(addr, "/v1/chat/completions", &body).json();
            let content = v["choices"][0]["message"]["content"].as_str().unwrap_or_else(|| panic!("{v}"));
            let parsed: Value = serde_json::from_str(content).unwrap_or_else(|e| panic!("{e}: {content:?}"));
            assert!(parsed.is_object(), "{content}");
            if format["type"] == "json_schema" {
                assert!(
                    parsed["score"].is_number() && parsed.as_object().unwrap().keys().all(|k| k == "answer" || k == "score"),
                    "{content}"
                );
            }
        }
    }
}

#[test]
fn tool_conversations_reuse_the_prompt_cache() {
    let addr = start_tools();
    let first = post(
        addr,
        "/v1/chat/completions",
        &tool_request(json!({ "tool_choice": "required", "temperature": 0, "parallel_tool_calls": false })),
    )
    .json();
    let call = first["choices"][0]["message"]["tool_calls"][0].clone();
    let mut next = tool_request(json!({ "temperature": 0, "max_tokens": 4 }));
    let messages = next["messages"].as_array_mut().unwrap();
    messages.push(json!({ "role": "assistant", "content": null, "tool_calls": [call] }));
    messages.push(json!({ "role": "tool", "tool_call_id": call["id"], "content": "18 C" }));
    let v = post(addr, "/v1/chat/completions", &next).json();
    // The system prompt with the tools and the user turn are still cached.
    let cached = v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    assert!(cached > 500, "{v}");
    assert!(v["usage"]["prompt_tokens"].as_u64().unwrap() > cached);
}

/// `v` without the (random) `id` fields of tool calls.
fn without_ids(mut v: Value) -> Value {
    match &mut v {
        Value::Object(o) => {
            o.remove("id");
            o.values_mut().for_each(|x| *x = without_ids(x.take()));
        }
        Value::Array(a) => a.iter_mut().for_each(|x| *x = without_ids(x.take())),
        _ => {}
    }
    v
}

#[test]
fn speculative_decoding_gives_the_same_replies() {
    // A fresh plain server each time: its prompt cache would otherwise hold
    // the requests of the round before, and report them as cached.
    for guesses in [Guesses::Draft, Guesses::Head] {
        same_replies(start_tools_with(Guesses::None), start_tools_with(guesses));
    }
}

/// `speculative` replies to a few requests as `plain` does.
fn same_replies(plain: SocketAddr, speculative: SocketAddr) {
    let requests = [
        chat_request(false),
        tool_request(json!({ "tool_choice": "required", "temperature": 0 })),
        tool_request(json!({ "temperature": 0, "max_tokens": 30, "response_format": { "type": "json_object" } })),
        json!({ "prompt": "abc abc abc abc", "temperature": 0, "max_tokens": 24 }),
    ];
    for (i, body) in requests.iter().enumerate() {
        let path = if body["prompt"].is_string() { "/v1/completions" } else { "/v1/chat/completions" };
        for stream in [false, true] {
            let mut body = body.clone();
            body["stream"] = json!(stream);
            let (want, got) = (post(plain, path, &body), post(speculative, path, &body));
            assert_eq!(got.status, 200, "{}", got.body);
            if stream {
                // The same pieces of text arrive (ids and timestamps differ).
                let content = |r: &Reply| -> Vec<Value> {
                    let events = r.events();
                    let chunks = events.iter().filter_map(|e| serde_json::from_str::<Value>(e).ok());
                    chunks.map(|c| without_ids(c["choices"].clone())).collect()
                };
                assert_eq!(content(&got), content(&want), "request {i}");
            } else {
                let (want, got) = (want.json(), got.json());
                assert_eq!(without_ids(got["choices"].clone()), without_ids(want["choices"].clone()), "request {i}");
                assert_eq!(got["usage"], want["usage"], "request {i}");
                assert_eq!(want["timings"]["draft_n"], 0);
                assert!(got["timings"]["draft_n"].as_u64().unwrap() > 0, "request {i}: {got}");
            }
        }
    }
}
