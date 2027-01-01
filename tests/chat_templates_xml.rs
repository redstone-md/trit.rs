//! Prompts of the models that write tool calls as XML (Qwen3.5, Qwen4 and
//! Ternary-Bonsai 27B, 2 and 2.5) and of the templates made of marks
//! (Falcon3, BitNet), and of GLM-5.3, byte for byte as HF transformers renders them with the
//! models' own chat templates, thinking on and off. The fixtures come from
//! `fixtures/gen_xml_chat_templates.py`.

use serde_json::{json, Value};

use trit::inference::server::api::ChatRequest;
use trit::inference::{ChatTemplate, Layout, Thinking};
use trit::testing::qwen_like_tokenizer_json;
use trit::tokenizer::{HfBpeTokenizer, Tokenizer};

const FIXTURES: &str = include_str!("fixtures/chat_templates_xml.jsonl");

const OPENS: &str = r"{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}";
const SKIPS: &str = r"{%- if enable_thinking is defined and enable_thinking is true %}{{- '<think>\n' }}";
const PYTHON: &str = "{%- set args_value = args_value | tojson | safe if args_value is mapping else args_value | string %}";
const JSON: &str = "{%- set args_value = args_value | string if args_value is string else args_value | tojson | safe %}";

/// The parts of the models' chat templates that tell them apart.
fn source(name: &str) -> String {
    let xml = |more: &str, scalars: &str, start: &str| {
        let head = "{{- '<|im_start|>system\\n' }}{%- for tool in tools %}{{- tool | tojson }}{{- '<tool_call>\\n<function=' }}";
        format!("{head}{more}{scalars}{{%- if add_generation_prompt %}}{start}")
    };
    match name {
        "qwen35" => xml("", PYTHON, OPENS),
        "bonsai27" => xml("", JSON, OPENS),
        "bonsai2" => xml("", PYTHON, SKIPS),
        "bonsai25" => xml("{%- if enable_thinking is defined and enable_thinking is true %}Reasoning effort is set to low.", JSON, OPENS),
        "qwen4" => xml("Reasoning effort is set to {{- '<|im_start|>tool\\n' }}", JSON, "{{- '<think>' -}}"),
        "falcon3" => {
            r"{{- '<|user|>\n' + message['content'] + '\n' }}{{- '<|assistant|>\n' + message['content'] + eos_token + '\n' }}".into()
        }
        "bitnet" => "{% set content = message['role'] | capitalize + ': '+ message['content'] | trim + '<|eot_id|>' %}".into(),
        "glm53" => "[gMASK]<sop>\n<|system|>Reasoning Effort: {{ effective_reasoning_effort | capitalize }}".into(),
        other => panic!("unknown template {other}"),
    }
}

/// A tokenizer with the special tokens and the chat template of `name`.
fn tokenizer(name: &str) -> HfBpeTokenizer {
    let mut spec: Value = serde_json::from_str(&qwen_like_tokenizer_json()).unwrap();
    let tokens = spec["added_tokens"].as_array_mut().unwrap();
    let known: &[&str] = match name {
        "falcon3" => &["<|endoftext|>"],
        "bitnet" => &["<|eot_id|>"],
        "glm53" => &["<|endoftext|>", "<|user|>", "<|assistant|>", "<|observation|>", "<think>"],
        _ => &["<|im_start|>", "<|im_end|>", "<think>"],
    };
    let mut next = tokens.iter().filter_map(|t| t["id"].as_u64()).max().unwrap() + 1;
    tokens.retain(|t| !t["content"].as_str().unwrap().starts_with("<|im_"));
    for token in known {
        if tokens.iter().all(|t| t["content"] != *token) {
            tokens.push(json!({ "id": next, "content": token, "special": true }));
            next += 1;
        }
    }
    // $TRIT_CHAT_TEMPLATES: the directory the generator script read.
    let own = std::env::var("TRIT_CHAT_TEMPLATES").map(|dir| std::fs::read_to_string(format!("{dir}/{name}.jinja")).unwrap());
    HfBpeTokenizer::from_tokenizer_json(&spec.to_string()).unwrap().with_chat_template(Some(own.unwrap_or_else(|_| source(name))))
}

/// The template trit picks for the model.
fn template(tokenizer: &dyn Tokenizer) -> ChatTemplate {
    Layout { think: true, ..Layout::default() }.resolve(tokenizer)
}

/// The prompt of the raw OpenAI request `raw`, as the server lays it out.
fn render(name: &str, raw: &str) -> String {
    let body: Value = serde_json::from_str(raw).unwrap();
    let chat = ChatRequest::parse(raw.as_bytes(), &body).unwrap();
    let tokenizer = tokenizer(name);
    let template = template(&tokenizer);
    template.render_from(&chat.messages, &chat.rendered_tools(), template.start(&tokenizer, chat.thinking))
}

fn cases() -> impl Iterator<Item = (String, String, String)> {
    FIXTURES.lines().map(|line| {
        let case: Value = serde_json::from_str(line).unwrap();
        let text = |key: &str| case[key].as_str().unwrap().to_string();
        (text("template"), text("request"), text("expected"))
    })
}

#[test]
fn prompts_match_the_reference_chat_templates() {
    let mut names = std::collections::BTreeMap::new();
    for (name, raw, expected) in cases() {
        assert_eq!(render(&name, &raw), expected, "{name}: {raw}");
        *names.entry(name).or_insert(0) += 1;
    }
    let count = |n: &str| names[n];
    assert_eq!(
        ["qwen35", "bonsai27", "bonsai2", "bonsai25", "falcon3", "bitnet", "glm53", "qwen4"].map(count),
        [10, 10, 10, 14, 2, 2, 6, 6]
    );
}

#[test]
fn the_templates_are_recognised() {
    for (name, think) in [
        ("qwen35", Thinking::Open),
        ("bonsai27", Thinking::Open),
        ("bonsai2", Thinking::Skip),
        ("bonsai25", Thinking::Open),
        ("qwen4", Thinking::Open),
    ] {
        let tokenizer = tokenizer(name);
        let template = template(&tokenizer);
        assert!(matches!(template, ChatTemplate::QwenXml { think: t, .. } if t == think), "{name}: {template:?}");
        assert!(!Layout::default().picks_foreign(&template, &tokenizer), "{name}");
    }
    for name in ["falcon3", "bitnet"] {
        let tokenizer = tokenizer(name);
        let template = template(&tokenizer);
        assert!(matches!(template, ChatTemplate::Marked(_)), "{name}: {template:?}");
        assert!(!Layout::default().picks_foreign(&template, &tokenizer), "{name}");
        // Prefixes the user gave are used.
        let given = Layout { user_prefix: "Q: ".into(), ..Layout::default() };
        assert!(matches!(given.resolve(&tokenizer), ChatTemplate::Plain { .. }));
        assert!(!given.picks_foreign(&given.resolve(&tokenizer), &tokenizer));
    }
    let tokenizer_glm = tokenizer("glm53");
    let glm = template(&tokenizer_glm);
    assert_eq!(glm, ChatTemplate::Glm { think: Thinking::Open });
    assert!(!Layout::default().picks_foreign(&glm, &tokenizer_glm));
    assert_eq!(glm.stop_tokens(&tokenizer_glm).len(), 3);
    // A template that is not known, as Zephyr's, which ends user turns too.
    let zephyr = r"{{ '<|user|>\n' + message['content'] + eos_token }}{{ '<|assistant|>\n' + message['content'] + eos_token }}";
    let tokenizer = tokenizer("falcon3").with_chat_template(Some(zephyr.into()));
    let plain = template(&tokenizer);
    assert!(matches!(plain, ChatTemplate::Plain { .. }) && Layout::default().picks_foreign(&plain, &tokenizer));
    assert!(!Layout::default().picks_foreign(&plain, &tokenizer.with_chat_template(None)));
}

/// What a request says about thinking changes the start of the reply only,
/// except for the templates whose system turn tells how much to think.
#[test]
fn thinking_leaves_the_conversation_as_it_is() {
    let mut checked = 0;
    for (name, raw, _) in
        cases().filter(|(name, raw, _)| name != "glm53" && !raw.contains("enable_thinking") && !raw.contains("reasoning_effort"))
    {
        let with = |field: &str| render(&name, &format!("{},{field}}}", raw.trim_end().strip_suffix('}').unwrap()));
        let history = |prompt: String| prompt[..prompt.rfind("<|im_start|>assistant\n").unwrap()].to_string();
        if !name.starts_with("falcon") && !name.starts_with("bitnet") {
            let on = with(r#""chat_template_kwargs":{"enable_thinking":true}"#);
            let off = with(r#""chat_template_kwargs":{"enable_thinking":false}"#);
            let (open, empty) = if name == "qwen4" { ("<think>", "<think></think>") } else { ("<think>\n", "<think>\n\n</think>\n\n") };
            assert!(on.ends_with(&format!("<|im_start|>assistant\n{open}")) && off.ends_with(empty));
            assert_eq!(history(on) == history(off), !["bonsai25", "qwen4"].contains(&name.as_str()), "{name}: {raw}");
            checked += 1;
        } else {
            assert_eq!(with(r#""reasoning_effort":"high""#), render(&name, &raw));
        }
    }
    assert!(checked >= 16, "{checked}");
}

/// The turns a chat session feeds spell the conversation, but for the
/// reasoning block that the models' templates drop from earlier replies.
#[test]
fn turns_match_the_first_prompt() {
    for name in ["qwen35", "bonsai27", "bonsai2", "bonsai25", "qwen4", "falcon3", "bitnet", "glm53"] {
        let template = template(&tokenizer(name));
        for system in ["", "Be brief."] {
            let mut messages = vec![json!({ "role": "user", "content": "hi" })];
            if !system.is_empty() {
                messages.insert(0, json!({ "role": "system", "content": system }));
            }
            let raw = json!({ "messages": messages }).to_string();
            assert_eq!(template.turn(system, true, false, "hi"), render(name, &raw), "{name}");
        }
    }
}
