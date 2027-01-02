use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use super::super::{Dialect, Finished};
use super::*;
use crate::inference::{GenerationStats, ReasoningSplitter};

fn parse(body: Value) -> Result<ResponsesRequest> {
    ResponsesRequest::parse(body.to_string().as_bytes(), &KeptResponses::default())
}

/// The chat request that `body` amounts to.
fn chat(body: Value) -> Value {
    serde_json::from_slice(&parse(body).unwrap().chat).unwrap()
}

#[test]
fn requests_become_chat_requests() {
    let tool = json!({ "type": "function", "name": "now", "description": null, "parameters": { "type": "object" }, "strict": true });
    let format = json!({ "type": "json_schema", "name": "x", "schema": { "type": "object" } });
    let got = chat(json!({
        "model": "m", "instructions": "Be brief.", "input": "Hi", "stream": true, "temperature": 0.5, "max_output_tokens": 9,
        "tools": [tool, { "type": "web_search" }], "tool_choice": { "type": "function", "name": "now" },
        "reasoning": { "effort": "low", "summary": "auto" }, "text": { "format": format }, "previous_response_id": null,
    }));
    let want = json!({
        "model": "m", "stream": true, "temperature": 0.5, "max_completion_tokens": 9,
        "messages": [{ "role": "system", "content": "Be brief." }, { "role": "user", "content": "Hi" }],
        "tools": [{ "type": "function", "function": { "name": "now", "parameters": { "type": "object" } } }],
        "tool_choice": { "type": "function", "name": "now" }, "reasoning_effort": "low", "response_format": format,
    });
    assert_eq!(got, want);
}

#[test]
fn items_of_one_turn_become_one_message() {
    let call = |id: &str| json!({ "type": "function_call", "call_id": id, "name": "f", "arguments": "{}" });
    let output = |id: &str| json!({ "type": "function_call_output", "call_id": id, "output": "1" });
    let reasoning = |text: &str| json!({ "type": "reasoning", "summary": [{ "type": "summary_text", "text": text }] });
    let parts = json!([{ "type": "output_text", "text": "So" }]);
    let input = json!([
        { "role": "user", "content": "Q" }, reasoning("hm"), { "type": "message", "role": "assistant", "content": parts },
        call("a"), call("b"), output("a"), output("b"), reasoning("ah"), { "role": "assistant", "content": "A" },
    ]);
    let chat_call = |id: &str| json!({ "id": id, "type": "function", "function": { "name": "f", "arguments": "{}" } });
    let want = json!([
        { "role": "user", "content": "Q" },
        { "role": "assistant", "content": parts, "reasoning_content": "hm", "tool_calls": [chat_call("a"), chat_call("b")] },
        { "role": "tool", "tool_call_id": "a", "content": "1" }, { "role": "tool", "tool_call_id": "b", "content": "1" },
        { "role": "assistant", "content": "A", "reasoning_content": "ah" },
    ]);
    assert_eq!(chat(json!({ "input": input }))["messages"], want);
}

#[test]
fn what_is_not_supported_is_refused() {
    for (body, says) in [
        (json!([]), "JSON object"),
        (json!({ "input": 1 }), "'input' must be"),
        (json!({ "input": "a", "background": true }), "'background' is not supported"),
        (json!({ "input": "a", "conversation": "c" }), "'conversation' is not supported"),
        (json!({ "input": "a", "previous_response_id": "resp_x" }), "'resp_x' is not kept"),
        (json!({ "input": [{ "type": "item_reference", "id": "msg_x" }] }), "'msg_x' is not kept"),
        (json!({ "input": [{ "type": "computer_call" }] }), "'computer_call' are not supported"),
        (json!({ "input": [{ "type": "function_call", "name": "f" }] }), "has no 'arguments'"),
    ] {
        let error = parse(body).unwrap_err().to_string();
        assert!(error.contains(says), "{error}");
    }
}

#[test]
fn the_latest_responses_are_kept() {
    let item = |id: &str| Arc::new(Json::from_value(&json!({ "id": id })));
    let size = item("a").compact().len();
    let mut kept = KeptResponses::with_limit(3 * size);
    kept.keep("1".into(), vec![item("a")]);
    kept.keep("2".into(), vec![item("a"), item("b")]);
    assert_eq!((kept.conversation("1").unwrap().len(), kept.conversation("2").unwrap().len()), (1, 2));
    kept.keep("3".into(), vec![item("c")]);
    assert!(kept.conversation("1").is_none() && kept.item("a") == Some(item("a")) && kept.item("c").is_some());
    // One too large for all the memory is not kept, nor is anything else then.
    kept.keep("4".into(), vec![item("d"); 4]);
    assert!(kept.item("d").is_none() && kept.item("c").is_none());
}

/// Stream `text` in small pieces; the events and the response of the last one.
fn stream(text: &str, request: Value, finish: &'static str, kept: &Arc<Mutex<KeptResponses>>) -> (Vec<Value>, Value) {
    let request = parse(request).unwrap();
    let mut dialect = ResponsesDialect::new(request, ("m", 7), ReasoningSplitter::opened(), true, None, kept);
    let done = Finished {
        text: text.into(),
        finish,
        prompt_tokens: 5,
        cached_tokens: 2,
        completion_tokens: 3,
        stats: GenerationStats::default(),
        logprobs: None,
        generated_from: 0,
    };
    let mut events = dialect.head();
    for c in text.chars() {
        events.extend(dialect.delta(&c.to_string(), None));
    }
    events.extend(dialect.finish(&done));
    let last = events.last().unwrap()["response"].clone();
    (events, last)
}

const REPLY: &str = "hm</think>\n\nLet me see.\n<tool_call>\n{\"name\": \"f\", \"arguments\": {\"x\": 1}}\n</tool_call>";

/// The pieces of text that the events called `name` carry, joined.
fn joined(events: &[Value], name: &str) -> String {
    events.iter().filter(|e| e["type"] == name).filter_map(|e| e["delta"].as_str()).collect()
}

#[test]
fn replies_are_streamed_as_items() {
    let kept = Arc::default();
    let (events, response) = stream(REPLY, json!({ "input": "Q" }), "stop", &kept);
    assert!(events.iter().enumerate().all(|(i, e)| e["sequence_number"] == i));
    let mut names: Vec<&str> = events.iter().filter_map(|e| e["type"].as_str()?.strip_prefix("response.")).collect();
    names.dedup();
    let text_item = |text: &'static str| {
        ["output_item.added", "content_part.added"].into_iter().chain(match text {
            "output_text" => ["output_text.delta", "output_text.done", "content_part.done", "output_item.done"],
            _ => ["reasoning_text.delta", "reasoning_text.done", "content_part.done", "output_item.done"],
        })
    };
    let call = ["output_item.added", "function_call_arguments.delta", "function_call_arguments.done", "output_item.done"];
    let want: Vec<&str> = ["created", "in_progress"]
        .into_iter()
        .chain(text_item("reasoning_text"))
        .chain(text_item("output_text"))
        .chain(call)
        .chain(["completed"])
        .collect();
    assert_eq!(names, want);

    let output = response["output"].as_array().unwrap();
    assert_eq!((&output[0]["type"], &output[0]["content"][0]["text"]), (&json!("reasoning"), &json!("hm")));
    let text = output[1]["content"][0]["text"].as_str().unwrap();
    assert!(text.starts_with("Let me see.") && joined(&events, "response.output_text.delta") == text, "{text:?}");
    assert_eq!((&output[2]["name"], &output[2]["status"]), (&json!("f"), &json!("completed")));
    assert_eq!(joined(&events, "response.function_call_arguments.delta"), output[2]["arguments"].as_str().unwrap());
    assert!(output[2]["call_id"].as_str().unwrap().starts_with("call_") && output[2]["id"].as_str().unwrap().starts_with("fc_"));
    assert_eq!((&response["status"], &response["usage"]["total_tokens"]), (&json!("completed"), &json!(8)));

    // Later requests may refer to the response, or to its items one by one.
    let kept = kept.lock().unwrap();
    let parse = |body: Value| ResponsesRequest::parse(body.to_string().as_bytes(), &kept).unwrap().chat;
    let result = json!({ "type": "function_call_output", "call_id": output[2]["call_id"], "output": "2" });
    let references = output.iter().map(|item| json!({ "type": "item_reference", "id": item["id"] }));
    let all: Vec<Value> = [json!({ "role": "user", "content": "Q" })].into_iter().chain(references).chain([result.clone()]).collect();
    let (after, referring) = (parse(json!({ "previous_response_id": response["id"], "input": [result] })), parse(json!({ "input": all })));
    let messages = |chat: &[u8]| serde_json::from_slice::<Value>(chat).unwrap()["messages"].clone();
    assert_eq!(messages(&after), messages(&referring));
    assert_eq!(messages(&after)[1]["reasoning_content"], "hm");
}

#[test]
fn summaries_cuts_and_unkept_responses() {
    let kept = Arc::default();
    let request = json!({ "input": "Q", "store": false, "reasoning": { "summary": "auto" } });
    let (events, response) = stream("hm</think>\n\nWell", request, "length", &kept);
    assert_eq!(joined(&events, "response.reasoning_summary_text.delta"), "hm");
    assert_eq!(response["output"][0]["summary"][0]["text"], "hm");
    assert_eq!((&response["status"], &response["output"][1]["status"]), (&json!("incomplete"), &json!("incomplete")));
    assert_eq!(response["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(events.last().unwrap()["type"], "response.incomplete");
    assert!(kept.lock().unwrap().item(response["output"][1]["id"].as_str().unwrap()).is_none());
}
