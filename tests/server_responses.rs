//! `/v1/responses` of `trit serve`: the same replies as chat completions,
//! reported as items and named events, and conversations going on by reference.

mod common;

use serde_json::{json, Value};

use common::server::{post, start_tools, Reply};

/// The named events of a stream, whose names must be their types.
fn events(reply: &Reply) -> Vec<Value> {
    assert_eq!(reply.status, 200, "{}", reply.body);
    let events = reply.body.split("\n\n").filter(|e| !e.is_empty() && !e.starts_with(':')).map(|event| {
        let (name, data) = event.split_once('\n').unwrap_or_else(|| panic!("no name: {event:?}"));
        let value: Value = serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(name.strip_prefix("event: "), value["type"].as_str());
        value
    });
    events.collect()
}

#[test]
fn responses_are_the_replies_of_chat_completions() {
    let addr = start_tools();
    let parameters = json!({ "type": "object", "properties": { "city": { "enum": ["Paris", "Rome"] } }, "required": ["city"] });
    let (name, text) = ("weather", "Weather in Paris?");
    let body = json!({
        "instructions": "Use tools.", "input": text, "max_output_tokens": 120, "temperature": 0, "parallel_tool_calls": false,
        "tools": [{ "type": "function", "name": name, "parameters": parameters }], "tool_choice": "required",
    });
    let response = post(addr, "/v1/responses", &body).json();
    let chat = json!({
        "messages": [{ "role": "system", "content": "Use tools." }, { "role": "user", "content": text }], "max_tokens": 120,
        "temperature": 0, "parallel_tool_calls": false, "tool_choice": "required",
        "tools": [{ "type": "function", "function": { "name": name, "parameters": parameters } }],
    });
    let chat = post(addr, "/v1/chat/completions", &chat).json();
    let call = &response["output"][0];
    assert_eq!((&call["type"], &call["name"]), (&json!("function_call"), &json!(name)), "{response}");
    assert_eq!(call["arguments"], chat["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]);
    assert_eq!(response["usage"]["input_tokens"], chat["usage"]["prompt_tokens"]);
    assert_eq!((&response["object"], &response["instructions"]), (&json!("response"), &json!("Use tools.")));

    // Streamed, the last event holds the same output, but for the ids.
    let mut streamed = body;
    streamed["stream"] = json!(true);
    let reply = post(addr, "/v1/responses", &streamed);
    assert!(!reply.body.contains("[DONE]"));
    let events = events(&reply);
    assert_eq!(events[0]["type"], "response.created");
    let last = &events.last().unwrap()["response"];
    assert_eq!((&last["status"], &last["output"][0]["arguments"]), (&response["status"], &call["arguments"]));

    // The conversation goes on from the response, whose tokens are cached.
    let result = json!([{ "type": "function_call_output", "call_id": last["output"][0]["call_id"], "output": "Sun" }]);
    let next = json!({ "previous_response_id": last["id"], "input": result, "max_output_tokens": 4, "temperature": 0 });
    let next = post(addr, "/v1/responses", &next).json();
    assert_eq!((&next["object"], &next["previous_response_id"]), (&json!("response"), &last["id"]), "{next}");
}

#[test]
fn errors_come_as_for_other_endpoints() {
    let addr = start_tools();
    for body in [json!({}), json!({ "input": "a", "previous_response_id": "resp_gone" }), json!({ "input": "a", "temperature": -1 })] {
        let reply = post(addr, "/v1/responses", &body);
        assert_eq!((reply.status, &reply.json()["error"]["type"]), (400, &json!("invalid_request_error")), "{}", reply.body);
    }
    let long = json!({ "input": "a ".repeat(4000), "stream": true });
    assert_eq!(post(addr, "/v1/responses", &long).json()["error"]["code"], "context_length_exceeded");
}
