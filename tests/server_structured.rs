//! `trit serve` structured output: recursive and combined schemas, in
//! `response_format` and as tool parameters.

mod common;

use std::net::SocketAddr;

use serde_json::{json, Value};

use common::server::{post, post_raw, start_tools, Reply};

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
