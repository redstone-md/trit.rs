//! What a chat request says about reasoning and the tools it allows.

use super::*;
use crate::inference::tools::{ResponseFormat, ToolChoice};
use crate::inference::{Effort, ThinkingChoice};

fn parse(extra: Value) -> Result<ChatRequest> {
    let mut body = json!({
        "messages": [{ "role": "user", "content": "hi" }],
        "tools": [
            { "type": "function", "function": { "name": "a" } },
            { "type": "function", "function": { "name": "b" } },
        ],
    });
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    ChatRequest::parse(body.to_string().as_bytes(), &body)
}

fn refusal(extra: Value) -> String {
    parse(extra).unwrap_err().to_string()
}

#[test]
fn thinking_comes_from_the_template_arguments_or_the_effort() {
    let thinking = |extra| parse(extra).unwrap().thinking;
    let choice = |enabled, effort| ThinkingChoice { enabled, effort };
    assert_eq!(thinking(json!({})), ThinkingChoice::default());
    assert_eq!(thinking(json!({ "reasoning_effort": null, "chat_template_kwargs": null })), ThinkingChoice::default());
    assert_eq!(thinking(json!({ "chat_template_kwargs": { "enable_thinking": null, "other": 1 } })), ThinkingChoice::default());
    assert_eq!(thinking(json!({ "chat_template_kwargs": { "enable_thinking": true } })), choice(Some(true), None));
    assert_eq!(thinking(json!({ "reasoning_effort": "none" })), choice(Some(false), None));
    let efforts = [
        ("minimal", Effort::Low),
        ("low", Effort::Low),
        ("medium", Effort::Medium),
        ("high", Effort::High),
        ("xhigh", Effort::High),
        ("max", Effort::High),
    ];
    for (name, effort) in efforts {
        assert_eq!(thinking(json!({ "reasoning_effort": name })), choice(Some(true), Some(effort)));
        let off = json!({ "reasoning_effort": name, "chat_template_kwargs": { "enable_thinking": false } });
        assert_eq!(thinking(off), choice(Some(false), Some(effort)));
    }
    let on = json!({ "reasoning_effort": "none", "chat_template_kwargs": { "enable_thinking": true } });
    assert_eq!(thinking(on), choice(Some(true), None));
    for bad in [json!("lots"), json!(3), json!(true)] {
        assert!(refusal(json!({ "reasoning_effort": bad })).contains("reasoning_effort"));
    }
    assert!(refusal(json!({ "chat_template_kwargs": { "enable_thinking": "yes" } })).contains("enable_thinking"));
    assert!(refusal(json!({ "chat_template_kwargs": [] })).contains("chat_template_kwargs"));
}

#[test]
fn allowed_tools_name_tools_of_the_request() {
    let function = |name: &str| json!({ "type": "function", "function": { "name": name } });
    let nested = |mode: Value, tools: Value| json!({ "tool_choice": { "type": "allowed_tools", "allowed_tools": { "mode": mode, "tools": tools } } });
    let allowed = |names: &[&str], required| ToolChoice::Allowed { names: names.iter().map(|n| n.to_string()).collect(), required };
    let given = parse(nested(json!("auto"), json!([function("b")]))).unwrap();
    assert_eq!(given.tool_choice, allowed(&["b"], false));
    assert_eq!(given.rendered_tools().len(), 2, "the model is shown all tools");
    let flat = json!({ "type": "allowed_tools", "mode": "required", "tools": [{ "type": "function", "name": "a" }, function("b")] });
    assert_eq!(parse(json!({ "tool_choice": flat })).unwrap().tool_choice, allowed(&["a", "b"], true));

    assert!(refusal(nested(json!("auto"), json!([function("a"), function("rm")]))).contains("'rm', which is not among the tools"));
    for tools in [json!([]), json!(null), json!("a")] {
        assert!(refusal(nested(json!("auto"), tools)).contains("not empty"));
    }
    for mode in [json!("none"), json!(null), json!(1)] {
        assert!(refusal(nested(mode, json!([function("a")]))).contains("mode"));
    }
    assert!(refusal(nested(json!("auto"), json!([{ "type": "function" }]))).contains("names no function"));
    let mut none = nested(json!("required"), json!([function("a")]));
    none["tools"] = json!([]);
    assert!(refusal(none).contains("not among the tools"));
}

#[test]
fn a_required_call_is_not_told_to_answer_in_json() {
    for (mode, noted) in [("auto", true), ("required", false)] {
        let tools = json!([{ "type": "function", "function": { "name": "a" } }]);
        let choice = json!({ "type": "allowed_tools", "allowed_tools": { "mode": mode, "tools": tools } });
        let mut chat = parse(json!({ "tool_choice": choice, "response_format": { "type": "json_object" } })).unwrap();
        assert_ne!(chat.response_format, ResponseFormat::Text);
        chat.add_format_instruction();
        assert_eq!(chat.messages.len() == 2, noted, "{mode}");
    }
}
