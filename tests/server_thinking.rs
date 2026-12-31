//! `trit serve` for models that write tool calls as XML: calls, thinking
//! switched per request without losing the prompt cache, and `allowed_tools`
//! (in both call formats).

mod common;

use std::net::SocketAddr;

use serde_json::{json, Value};

use common::server::{post, serve, stream_chunks, Guesses, Reply, ALPHABET, JSON_CHARS, TOOLS_CONTEXT};
use trit::inference::{ChatTemplate, Thinking, XmlVariant};

const XML: ChatTemplate = ChatTemplate::QwenXml { think: Thinking::Skip, variant: XmlVariant::JsonScalars };
const HERMES: ChatTemplate = ChatTemplate::ChatMl { think: Thinking::Skip };

fn start(template: ChatTemplate, guesses: Guesses) -> SocketAddr {
    serve(format!("{ALPHABET}{JSON_CHARS}="), template, TOOLS_CONTEXT, guesses)
}

fn request(extra: Value) -> Value {
    let function = |name: &str, parameters: Value| json!({ "type": "function", "function": { "name": name, "parameters": parameters } });
    let weather = json!({
        "type": "object", "required": ["city", "days"],
        "properties": { "city": { "type": "string" }, "days": { "type": "integer" }, "unit": { "enum": ["C", "F"] } },
    });
    let mut body = json!({
        "max_tokens": 120, "temperature": 1.0, "messages": [{ "role": "user", "content": "Weather in Paris?" }],
        "tools": [function("get_weather", weather), function("now", json!({ "type": "object", "additionalProperties": false }))],
    });
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    body
}

fn chat(addr: SocketAddr, body: &Value) -> Reply {
    post(addr, "/v1/chat/completions", body)
}

fn answer(addr: SocketAddr, body: &Value) -> Value {
    let reply = chat(addr, body);
    assert_eq!(reply.status, 200, "{}", reply.body);
    reply.json()
}

/// The name of a call whose arguments are checked.
fn check_call(call: &Value) -> String {
    let args: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap_or_else(|e| panic!("{e}: {call}"));
    let name = call["function"]["name"].as_str().unwrap();
    if name == "get_weather" {
        // `-0` is an integer too, which serde_json reads as a float.
        let whole = args["days"].as_f64().is_some_and(|d| d.fract() == 0.0);
        assert!(args["city"].is_string() && whole, "{call}");
        assert!(args.get("unit").is_none_or(|u| u == "C" || u == "F"), "{call}");
    } else {
        assert_eq!((name, &args), ("now", &json!({})));
    }
    name.to_string()
}

/// The prompt's tokens, and those of them that were cached.
fn usage(v: &Value) -> (u64, u64) {
    let u = &v["usage"];
    (u["prompt_tokens"].as_u64().unwrap(), u["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap())
}

#[test]
fn xml_calls_are_valid_streamed_and_speculated() {
    let (plain, drafted) = (start(XML, Guesses::None), start(XML, Guesses::Draft));
    let mut names = std::collections::BTreeSet::new();
    for seed in 0..6 {
        let mut body = request(json!({ "tool_choice": "required", "seed": seed }));
        let v = answer(plain, &body);
        let message = &v["choices"][0]["message"];
        assert!(message["content"].is_null(), "{v}");
        let calls = message["tool_calls"].as_array().unwrap_or_else(|| panic!("no calls: {v}"));
        names.extend(calls.iter().map(check_call));

        body["stream"] = json!(true);
        let chunks = stream_chunks(&chat(plain, &body));
        let parts: Vec<&Value> = chunks.iter().filter_map(|c| c["choices"][0]["delta"]["tool_calls"].as_array()).flatten().collect();
        for (i, call) in calls.iter().enumerate() {
            let args: String = parts.iter().filter(|p| p["index"] == i).filter_map(|p| p["function"]["arguments"].as_str()).collect();
            assert_eq!(args, call["function"]["arguments"].as_str().unwrap());
        }
    }
    assert_eq!(names.len(), 2, "{names:?}");
    let named = json!({ "type": "function", "function": { "name": "get_weather" } });
    let body = request(json!({ "tool_choice": named, "temperature": 0 }));
    let calls = |addr| -> Vec<Value> {
        let v = answer(addr, &body);
        v["choices"][0]["message"]["tool_calls"].as_array().unwrap().iter().map(|c| c["function"].clone()).collect()
    };
    let want = calls(plain);
    assert!(want.iter().all(|c| c["name"] == "get_weather"));
    assert_eq!(calls(drafted), want);
}

#[test]
fn thinking_is_switched_per_request_and_keeps_the_cache() {
    for template in [XML, HERMES] {
        let addr = start(template, Guesses::None);
        let mut messages = vec![json!({ "role": "system", "content": "Be brief." })];
        let mut before = 0;
        for (turn, on) in [false, true, false, true, true].into_iter().enumerate() {
            messages.push(json!({ "role": "user", "content": format!("Question {turn} on the weather in Paris") }));
            let thinking = if turn % 2 == 0 {
                json!({ "chat_template_kwargs": { "enable_thinking": on } })
            } else {
                json!({ "reasoning_effort": if on { "medium" } else { "none" } })
            };
            let mut body = request(thinking);
            (body["messages"], body["max_tokens"], body["tool_choice"]) = (messages.clone().into(), json!(6), json!("none"));
            // A reply of visible text only.
            body["logit_bias"] = json!({ "5": 100 });
            let v = answer(addr, &body);
            let message = &v["choices"][0]["message"];
            assert_eq!(message.get("reasoning_content").is_some_and(Value::is_string), on, "turn {turn}: {v}");
            assert_eq!(message["content"] == "", on, "turn {turn}: {v}");
            let (prompt, cached) = usage(&v);
            // All of the last prompt but the start of its reply.
            let start = "<|im_start|>assistant\n<think>\n\n</think>\n\n".len() as u64;
            assert!(turn == 0 || cached + start >= before, "turn {turn}: {cached} of {before} tokens");
            before = prompt;
            messages.push(json!({ "role": "assistant", "content": "Sunny." }));
        }
    }
    // Wrong types are refused, and a model without reasoning stays as it is.
    let addr = start(ChatTemplate::ChatMl { think: Thinking::Unsupported }, Guesses::None);
    let prompt = |extra| usage(&answer(addr, &request(extra))).0;
    let on = json!({ "chat_template_kwargs": { "enable_thinking": true }, "max_tokens": 1 });
    assert_eq!(prompt(on), prompt(json!({ "max_tokens": 1 })));
    assert_eq!(chat(addr, &request(json!({ "chat_template_kwargs": { "enable_thinking": 1 } }))).status, 400);
}

#[test]
fn allowed_tools_limit_the_calls_but_not_the_prompt() {
    for template in [XML, HERMES] {
        let addr = start(template, Guesses::None);
        let allow = |mode: &str, name: &str| {
            let tools = json!([{ "type": "function", "function": { "name": name } }]);
            json!({ "type": "allowed_tools", "allowed_tools": { "mode": mode, "tools": tools } })
        };
        let (all, _) = usage(&answer(addr, &request(json!({ "max_tokens": 1 }))));
        for (seed, name) in (0..6).map(|i| (i, ["now", "get_weather"][i % 2])) {
            let v = answer(addr, &request(json!({ "tool_choice": allow("required", name), "seed": seed })));
            let calls = v["choices"][0]["message"]["tool_calls"].as_array().unwrap_or_else(|| panic!("no calls: {v}"));
            assert!(calls.iter().all(|c| check_call(c) == name), "{v}");
            let v = answer(addr, &request(json!({ "tool_choice": allow("auto", name), "max_tokens": 1 })));
            let (prompt, cached) = usage(&v);
            assert!(prompt == all && cached + 1 >= all, "{cached} of {prompt} tokens cached, {all} without a choice");
        }
        let refused = chat(addr, &request(json!({ "tool_choice": allow("auto", "rm") })));
        assert!(refused.status == 400 && refused.body.contains("'rm'"), "{}", refused.body);
    }
}

#[test]
fn stop_strings_that_no_xml_call_can_do_without_are_refused() {
    let (xml, hermes) = (start(XML, Guesses::None), start(HERMES, Guesses::None));
    let named = json!({ "type": "function", "function": { "name": "now" } });
    for choice in [json!("auto"), json!("required"), named] {
        let mut body = request(json!({ "tool_choice": choice, "stop": ["\n"] }));
        let reply = chat(xml, &body);
        let message = reply.json()["error"]["message"].as_str().unwrap_or_default().to_string();
        assert!(reply.status == 400 && message.contains(r#"the stop string "\n""#), "{}", reply.body);
        assert_eq!(chat(hermes, &body).status, 200);
        body["stop"] = json!("</function>\n</tool_call>");
        assert_eq!(chat(xml, &body).status, 400);
        for stop in ["\n\n", "</tool_call>", "<tool_call>"] {
            body["stop"] = json!(stop);
            let reply = answer(xml, &body);
            let calls = reply["choices"][0]["message"]["tool_calls"].as_array().cloned().unwrap_or_default();
            // What the prompt holds of a required call is not searched for them.
            assert!(!calls.is_empty() || body["tool_choice"] == "auto", "{stop:?}: {reply}");
            calls.iter().for_each(|call| _ = check_call(call));
        }
    }
    answer(xml, &request(json!({ "tool_choice": "none", "stop": "\n" })));
}
