//! Request parsing and response formats of the OpenAI and llama.cpp APIs.

use serde_json::{json, Value};

use super::super::images::ImageRef;
use super::*;
use crate::inference::json::Json;
use crate::inference::tools::{ResponseFormat, ToolChoice};
use crate::inference::{ChatMessage, ReasoningSplitter, Role, SamplingConfig, IMAGE_PLACEHOLDER};
use crate::Result;

mod choices;
mod options;

/// The options of a chat completion request `body`.
fn params(body: Value) -> Result<Params> {
    Params::parse(&body, &SamplingConfig::DEFAULT, Endpoint::Chat)
}

/// The options of a text completion request `body`.
fn text_params(body: Value) -> Result<Params> {
    Params::parse(&body, &SamplingConfig::DEFAULT, Endpoint::Text)
}

fn finished(text: &str) -> Finished {
    Finished {
        text: text.into(),
        finish: "stop",
        prompt_tokens: 10,
        cached_tokens: 4,
        completion_tokens: 3,
        stats: Default::default(),
        logprobs: None,
        generated_from: 0,
    }
}

fn meta() -> Meta {
    Meta { id: "chatcmpl-1".into(), created: 7, model: "m".into() }
}

#[test]
fn params_defaults_and_overrides() {
    let p = params(json!({ "model": "gpt-4", "messages": [], "tools": [{}], "store": false })).unwrap();
    let defaults = Params {
        max_tokens: None,
        stop: vec![],
        stream: false,
        include_usage: false,
        sampling: SamplingConfig::DEFAULT,
        n: 1,
        logprobs: None,
    };
    assert_eq!(p, defaults);
    let p = params(json!({
        "max_tokens": 5, "max_completion_tokens": 9, "temperature": 0, "seed": 3, "stop": ["\n\n", ""],
        "stream": true, "stream_options": { "include_usage": true },
    }))
    .unwrap();
    assert_eq!((p.max_tokens, p.stop, p.stream, p.include_usage), (Some(9), vec!["\n\n".to_string()], true, true));
    assert_eq!((p.sampling.temperature, p.sampling.seed), (0.0, Some(3)));
    let p = params(json!({ "stop": "END", "n_predict": -1, "stream": null, "stream_options": null })).unwrap();
    assert_eq!((p.stop, p.max_tokens, p.stream), (vec!["END".to_string()], None, false));
    assert_eq!(params(json!({ "max_tokens": null, "n_predict": 4 })).unwrap().max_tokens, Some(4));
    // Integral floats are integers; `n` may be 1 in any spelling.
    for (limit, n) in [(json!(5.0), json!(1.0)), (json!(5), json!(1)), (json!(0.5e1), json!(null))] {
        assert_eq!(params(json!({ "max_tokens": limit, "n": n })).unwrap().max_tokens, Some(5), "{limit}");
    }
    assert_eq!(params(json!({ "max_completion_tokens": 1e2 })).unwrap().max_tokens, Some(100));
    // Chat asks for log-probabilities with a flag, text completions with a count.
    let p = params(json!({ "n": 3, "logprobs": true, "top_logprobs": 2 })).unwrap();
    assert_eq!((p.n, p.logprobs), (3, Some(2)));
    assert_eq!(params(json!({ "logprobs": true })).unwrap().logprobs, Some(0));
    assert_eq!(text_params(json!({ "logprobs": 4, "n": 2.0 })).unwrap().logprobs, Some(4));
    assert_eq!(params(json!({ "logprobs": false, "top_logprobs": 0, "n": null })).unwrap(), defaults);
    assert_eq!(text_params(json!({ "logprobs": null })).unwrap(), defaults);
    // llama.cpp's `/completion` has no such option: it ignores the field, of any value.
    for value in [json!(true), json!(5), json!(50), json!("2")] {
        let p = Params::parse(&json!({ "logprobs": value }), &SamplingConfig::DEFAULT, Endpoint::Llama).unwrap();
        assert_eq!(p, defaults, "{value}");
    }
}

#[test]
fn constraints_that_are_not_enforced_are_refused() {
    let (schema, format) = (json!({ "type": "object" }), json!({ "type": "json_object" }));
    let parse = |body: &Value, endpoint| Params::parse(body, &SamplingConfig::DEFAULT, endpoint);
    let all = [Endpoint::Chat, Endpoint::Text, Endpoint::Llama];
    for (key, value) in [
        ("grammar", json!("root ::= \"a\"")),
        ("json_schema", schema.clone()),
        ("guided_json", schema.clone()),
        ("guided_regex", json!("a+")),
        ("guided_choice", json!(["a", "b"])),
        ("guided_grammar", json!("root ::= \"a\"")),
        ("structured_outputs", json!({ "choice": ["a"] })),
    ] {
        for endpoint in all {
            let e = parse(&json!({ key: value }), endpoint).unwrap_err().to_string();
            assert!(e.contains(&format!("not supported here: '{key}';")), "{endpoint:?}: {e}");
            assert!(parse(&json!({ key: null }), endpoint).is_ok() && parse(&json!({ key: "" }), endpoint).is_ok(), "{key}");
        }
    }
    for endpoint in [Endpoint::Text, Endpoint::Llama] {
        for format in [&format, &json!({ "type": "json_schema", "json_schema": { "schema": schema } }), &json!("json")] {
            let e = parse(&json!({ "response_format": format, "guided_regex": "a" }), endpoint).unwrap_err().to_string();
            assert!(e.contains("'guided_regex', 'response_format';"), "{e}");
        }
        assert!(parse(&json!({ "response_format": { "type": "text" } }), endpoint).is_ok());
        assert!(parse(&json!({ "response_format": null }), endpoint).is_ok());
    }
    assert!(parse(&json!({ "response_format": format }), Endpoint::Chat).is_ok());
}

#[test]
fn params_errors() {
    assert!(params(json!([1])).is_err());
    assert!(params(json!({ "stop": 3 })).is_err());
    assert!(params(json!({ "stop": ["a", 1] })).is_err());
    // At least one choice and at most `MAX_CHOICES`.
    assert_eq!(params(json!({ "n": MAX_CHOICES })).unwrap().n, MAX_CHOICES);
    let e = params(json!({ "n": MAX_CHOICES + 1 })).unwrap_err().to_string();
    assert!(e.contains(&format!("at most {MAX_CHOICES} choices")), "{e}");
    assert!(params(json!({ "n": 0 })).unwrap_err().to_string().contains("'n' must be at least 1"));
    // At most `MAX_TOP_LOGPROBS` alternatives per token, asked for as each API does.
    assert_eq!(params(json!({ "logprobs": true, "top_logprobs": MAX_TOP_LOGPROBS })).unwrap().logprobs, Some(MAX_TOP_LOGPROBS));
    assert!(params(json!({ "logprobs": true, "top_logprobs": MAX_TOP_LOGPROBS + 1 })).is_err());
    assert!(text_params(json!({ "logprobs": MAX_TOP_LOGPROBS + 1 })).is_err());
    assert!(params(json!({ "top_logprobs": 2 })).unwrap_err().to_string().contains("'logprobs': true"));
    // Text completions cannot echo the prompt (nor report its log-probabilities).
    let e = text_params(json!({ "echo": true, "logprobs": 1 })).unwrap_err().to_string();
    assert!(e.contains("'echo' is not supported"), "{e}");
    assert!(text_params(json!({ "echo": "yes" })).unwrap_err().to_string().contains("'echo'"));
    assert_eq!(text_params(json!({ "echo": false })).unwrap().n, 1);
    // Other endpoints have no such option.
    assert!(Params::parse(&json!({ "echo": true }), &SamplingConfig::DEFAULT, Endpoint::Llama).is_ok());
}

#[test]
fn params_reject_wrongly_typed_fields() {
    // Each was once ignored, so that e.g. a chat ran to the end of the context.
    for (key, bad) in [
        ("max_tokens", json!("5")),
        ("max_tokens", json!(-5)),
        ("max_tokens", json!(5.5)),
        ("max_tokens", json!(true)),
        ("max_completion_tokens", json!(-1)),
        ("n_predict", json!(-2)),
        ("n_predict", json!("8")),
        ("n", json!("2")),
        ("n", json!(2.5)),
        ("n", json!(0)),
        ("logprobs", json!(2)),
        ("logprobs", json!("true")),
        ("top_logprobs", json!(-1)),
        ("top_logprobs", json!(1.5)),
        ("stream", json!("true")),
        ("stream", json!(1)),
        ("stream_options", json!(true)),
        ("temperature", json!("0")),
    ] {
        let mut body = json!({});
        body[key] = bad.clone();
        let e = params(body).unwrap_err().to_string();
        assert!(e.contains(&format!("'{key}'")), "{key}: {bad} gave {e}");
    }
    // Text completions give a count of alternatives as `logprobs`.
    for bad in [json!(true), json!(-1), json!("2")] {
        let e = text_params(json!({ "logprobs": bad })).unwrap_err().to_string();
        assert!(e.contains("'logprobs'"), "{bad} gave {e}");
    }
    let e = params(json!({ "stream": true, "stream_options": { "include_usage": "yes" } })).unwrap_err();
    assert!(e.to_string().contains("include_usage"), "{e}");
    // The most specific limit wins, but every one given must be valid.
    assert!(params(json!({ "max_completion_tokens": 3, "max_tokens": "x" })).is_err());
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
        json!({ "messages": [{ "role": "user" }] }),
        json!({ "messages": [{ "role": "system", "content": null }] }),
        json!({ "messages": [{ "role": "tool", "tool_call_id": "c" }] }),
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
    let body = ChatDialect::new(meta(), ReasoningSplitter::new(true), CallStyle::None, false).body(&done);
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["choices"][0]["message"], json!({ "role": "assistant", "content": "Yes.", "reasoning_content": "hmm" }));
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        body["usage"],
        json!({ "prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13, "prompt_tokens_details": { "cached_tokens": 4 } })
    );
    assert_eq!(body["timings"]["cache_n"], 4);
    let plain = ChatDialect::new(meta(), ReasoningSplitter::new(false), CallStyle::None, false).body(&done);
    assert_eq!(plain["choices"][0]["message"], json!({ "role": "assistant", "content": done.text }));
}

#[test]
fn chat_chunks() {
    let mut d = ChatDialect::new(meta(), ReasoningSplitter::new(true), CallStyle::None, true);
    let head = d.head();
    assert_eq!(head[0]["object"], "chat.completion.chunk");
    assert_eq!(head[0]["choices"][0]["delta"], json!({ "role": "assistant", "content": "" }));
    let deltas: Vec<Value> = ["<think>a", "</think>b"].iter().flat_map(|p| d.delta(p, None)).collect();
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
    // The legacy API makes one call per reply, reported as `function_call`.
    assert_eq!((legacy.call_style(), legacy.parallel_tool_calls), (CallStyle::Functions, false));
    assert_eq!(r.call_style(), CallStyle::Tools);
    assert_eq!(chat(json!({ "messages": user })).unwrap().call_style(), CallStyle::None);
    let formats = |f: Value| chat(json!({ "messages": user, "response_format": f })).map(|r| r.response_format);
    assert_eq!(formats(json!({ "type": "json_object" })).unwrap(), ResponseFormat::Json { schema: None });
    let schema = json!({ "type": "object", "properties": { "a": { "type": "integer" } } });
    let strict = json!({ "type": "json_schema", "json_schema": { "name": "x", "schema": schema, "strict": true } });
    assert_eq!(formats(strict).unwrap(), ResponseFormat::Json { schema: Some(Json::from_value(&schema)) });
    assert_eq!(
        formats(json!({ "type": "json_object", "schema": schema })).unwrap(),
        ResponseFormat::Json { schema: Some(Json::from_value(&schema)) }
    );
}

#[test]
fn the_format_instruction_shows_the_schema_compactly_in_its_key_order() {
    let schema = r#"{"type": "object", "properties": {"reasoning": {"type": "string"}, "answer": {"type": "integer"}}, "additionalProperties": false}"#;
    let format = format!(r#"{{"type": "json_schema", "json_schema": {{"name": "x", "schema": {schema}}}}}"#);
    let raw = format!(r#"{{"messages": [{{"role": "user", "content": "hi"}}], "response_format": {format}}}"#);
    let mut r = ChatRequest::parse(raw.as_bytes(), &serde_json::from_str(&raw).unwrap()).unwrap();
    r.add_format_instruction();
    assert_eq!(r.messages[0].role, Role::System);
    let shown =
        r#"{"type":"object","properties":{"reasoning":{"type":"string"},"answer":{"type":"integer"}},"additionalProperties":false}"#;
    assert_eq!(r.messages[0].content, format!("Respond with a JSON object only. It must match this JSON schema:\n{shown}"));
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
    let mut r = chat(json!({ "messages": [{ "role": "user", "content": "hi" }], "response_format": { "type": "json_object" } })).unwrap();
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
    let body = ChatDialect::new(meta(), ReasoningSplitter::new(false), CallStyle::Tools, false).body(&finished(CALL_REPLY));
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["content"], "Checking.");
    let call = &choice["message"]["tool_calls"][0];
    assert!(call["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(
        (&call["type"], &call["function"]),
        (&json!("function"), &json!({ "name": "get_weather", "arguments": "{\"city\": \"Paris\"}" }))
    );
    let only_call = ChatDialect::new(meta(), ReasoningSplitter::new(false), CallStyle::Tools, false).body(&finished(&CALL_REPLY[10..]));
    assert_eq!(only_call["choices"][0]["message"]["content"], Value::Null);
    // Without tools in the request, the text is not parsed.
    let no_tools = ChatDialect::new(meta(), ReasoningSplitter::new(false), CallStyle::None, false).body(&finished(CALL_REPLY));
    assert_eq!(
        (&no_tools["choices"][0]["message"]["content"], &no_tools["choices"][0]["finish_reason"]),
        (&json!(CALL_REPLY), &json!("stop"))
    );
}

#[test]
fn chat_chunks_with_tool_calls() {
    let mut d = ChatDialect::new(meta(), ReasoningSplitter::new(false), CallStyle::Tools, false);
    let mut chunks: Vec<Value> = CALL_REPLY.as_bytes().chunks(3).flat_map(|p| d.delta(std::str::from_utf8(p).unwrap(), None)).collect();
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
    assert_eq!(t.delta("x", None)[0]["choices"][0]["text"], "x");
    assert_eq!(t.tail(&done).len(), 1);
    let body = t.body(&done);
    assert_eq!(
        (&body["object"], &body["choices"][0]["text"], &body["usage"]["prompt_tokens"]),
        (&json!("text_completion"), &json!("abc"), &json!(10))
    );
    let mut l = LlamaDialect;
    assert_eq!(l.delta("x", None)[0], json!({ "content": "x", "stop": false }));
    assert_eq!((l.body(&done)["content"].as_str(), l.done_marker()), (Some("abc"), false));
    assert_eq!(error_body("no", "invalid_request_error", None)["error"]["type"], "invalid_request_error");
}

#[test]
fn legacy_function_calls() {
    let two_calls = format!("{CALL_REPLY}\n{}", &CALL_REPLY[10..]);
    let body = ChatDialect::new(meta(), ReasoningSplitter::new(false), CallStyle::Functions, false).body(&finished(&two_calls));
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "function_call");
    assert_eq!(
        choice["message"],
        json!({ "role": "assistant", "content": "Checking.", "function_call": { "name": "get_weather", "arguments": "{\"city\": \"Paris\"}" } })
    );
    let mut d = ChatDialect::new(meta(), ReasoningSplitter::new(false), CallStyle::Functions, false);
    let mut chunks: Vec<Value> = two_calls.as_bytes().chunks(3).flat_map(|p| d.delta(std::str::from_utf8(p).unwrap(), None)).collect();
    chunks.extend(d.tail(&finished("")));
    let deltas: Vec<&Value> = chunks.iter().map(|c| &c["choices"][0]["delta"]).collect();
    assert!(deltas.iter().all(|d| d["tool_calls"].is_null()));
    let calls: Vec<&Value> = deltas.iter().map(|d| &d["function_call"]).filter(|c| !c.is_null()).collect();
    assert_eq!(calls[0], &json!({ "name": "get_weather", "arguments": "" }));
    assert!(calls[1..].iter().all(|c| c["name"].is_null()));
    let args: String = calls.iter().filter_map(|c| c["arguments"].as_str()).collect();
    assert_eq!(args, "{\"city\": \"Paris\"}");
    assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "function_call");
}
