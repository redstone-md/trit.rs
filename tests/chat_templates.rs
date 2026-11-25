//! Prompts of tool-calling conversations, byte for byte as HF transformers
//! renders them with the models' own chat templates (Ternary-Bonsai's and
//! Maple's). The fixtures come from `fixtures/gen_chat_templates.py`.

use serde_json::Value;

use trit::inference::json::Json;
use trit::inference::server::api::ChatRequest;
use trit::inference::{ChatTemplate, Thinking};

const FIXTURES: &str = include_str!("fixtures/chat_templates.jsonl");

/// Fixtures to check: `$TRIT_CHAT_TEMPLATE_FIXTURES` (a file written by the
/// generator script) if set, else the committed ones.
fn fixtures() -> String {
    std::env::var("TRIT_CHAT_TEMPLATE_FIXTURES").map_or_else(|_| FIXTURES.to_string(), |path| std::fs::read_to_string(path).unwrap())
}

/// Render the raw OpenAI request `raw` with `template`.
fn render(template: &ChatTemplate, raw: &str) -> String {
    let body: Value = serde_json::from_str(raw).unwrap();
    let chat = ChatRequest::parse(raw.as_bytes(), &body).unwrap();
    template.render_with_tools(&chat.messages, &chat.rendered_tools())
}

#[test]
fn prompts_match_the_reference_chat_templates() {
    let mut cases = 0;
    for line in fixtures().lines().filter(|l| !l.trim().is_empty()) {
        let case: Value = serde_json::from_str(line).unwrap();
        let think = match case["template"].as_str().unwrap() {
            "bonsai" => Thinking::Skip,
            "maple" => Thinking::Open,
            other => panic!("unknown template {other}"),
        };
        let (raw, expected) = (case["request"].as_str().unwrap(), case["expected"].as_str().unwrap());
        let got = render(&ChatTemplate::ChatMl { think }, raw);
        if got != expected {
            let at = got.bytes().zip(expected.bytes()).take_while(|(a, b)| a == b).count();
            let from = got.floor_char_boundary(at.saturating_sub(80));
            panic!(
                "{think:?} template differs at byte {at}\n  trit: {:?}\n  HF:   {:?}\nrequest: {raw}",
                &got[from..got.ceil_char_boundary((at + 80).min(got.len()))],
                &expected[from..expected.ceil_char_boundary((at + 80).min(expected.len()))],
            );
        }
        cases += 1;
    }
    assert!(cases >= 10, "only {cases} fixtures");
}

#[test]
fn the_tools_prefix_is_stable_across_turns() {
    // The system turn with the tools comes first and does not depend on the
    // rest of the conversation, so the prompt cache keeps it between turns.
    let case: Value = serde_json::from_str(FIXTURES.lines().nth(4).unwrap()).unwrap();
    let raw = case["request"].as_str().unwrap();
    let template = ChatTemplate::ChatMl { think: Thinking::Skip };
    let full = render(&template, raw);
    let Json::Object(mut members) = Json::parse(raw).unwrap() else { panic!("not an object") };
    for (key, value) in &mut members {
        if let (true, Json::Array(messages)) = (key == "messages", value) {
            assert!(messages.len() > 3);
            messages.truncate(2);
        }
    }
    let short = render(&template, &Json::Object(members).python());
    let tools_end = full.find("\n</tools>\n").unwrap();
    assert!(full[..tools_end].contains("get_weather"));
    let turns_end = full.find("<|im_start|>assistant").unwrap();
    assert_eq!(full[..turns_end], short[..turns_end]);
}
