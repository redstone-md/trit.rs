use super::template::{split_reasoning, tools_system};
use super::*;
use crate::testing::qwen_like_tokenizer_json;
use crate::tokenizer::{HfBpeTokenizer, Tokenizer};

fn conversation() -> Vec<ChatMessage> {
    vec![
        ChatMessage::new(Role::System, "Be brief."),
        ChatMessage::new(Role::User, "hi"),
        ChatMessage::new(Role::Assistant, "Hello!"),
        ChatMessage::new(Role::User, "next"),
    ]
}

#[test]
fn chatml_turns() {
    let t = ChatTemplate::ChatMl { think: Thinking::Skip };
    let first = t.turn("Be brief.", true, false, "hi");
    assert_eq!(
        first,
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    assert!(t.turn("Be brief.", false, true, "next").starts_with("<|im_end|>\n<|im_start|>user\nnext"));
    let plain = ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() };
    assert_eq!(plain.turn("", true, false, "hi"), "User: hi\nAssistant:");
    assert_eq!(plain.turn("", false, true, "next"), "\nUser: next\nAssistant:", "the reply is closed");
    assert_eq!(plain.stop_strings(), ["\nUser:"]);
}

#[test]
fn chat_tokens_end_a_reply() {
    let tok = HfBpeTokenizer::from_tokenizer_json(&qwen_like_tokenizer_json()).unwrap();
    let stops = ChatTemplate::ChatMl { think: Thinking::Skip }.stop_tokens(&tok);
    assert_eq!(tok.decode(&stops), "<|im_end|><|im_start|><|endoftext|>");
}

#[test]
fn render_matches_turns() {
    let mut msgs = conversation();
    for think in [Thinking::Unsupported, Thinking::Skip, Thinking::Open] {
        let t = ChatTemplate::ChatMl { think };
        assert_eq!(t.render(&msgs[..2]), t.turn("Be brief.", true, false, "hi"));
        // With reasoning, the generated reply continues the opened `<think>` block.
        let reply = if think == Thinking::Open { "Hmm.\n</think>\n\nHello!" } else { "Hello!" };
        msgs[2].reasoning = (think == Thinking::Open).then(|| "Hmm.".to_string());
        let replayed = t.turn("Be brief.", true, false, "hi") + reply + &t.turn("Be brief.", false, true, "next");
        assert_eq!(t.render(&msgs), replayed, "{think:?}");
    }
    msgs[2].reasoning = None;
    let plain = ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() };
    assert_eq!(plain.render(&msgs[..2]), plain.turn("Be brief.", true, false, "hi"));
    assert_eq!(plain.render(&msgs), "Be brief.\nUser: hi\nAssistant:Hello!\nUser: next\nAssistant:");
    let replayed = plain.turn("Be brief.", true, false, "hi") + "Hello!" + &plain.turn("Be brief.", false, true, "next");
    assert_eq!(plain.render(&msgs), replayed);
}

#[test]
fn render_tool_results_and_empty_system() {
    let t = ChatTemplate::ChatMl { think: Thinking::Unsupported };
    let msgs = [ChatMessage::new(Role::System, ""), ChatMessage::new(Role::Tool, "42"), ChatMessage::new(Role::Tool, "7")];
    assert_eq!(
        t.render(&msgs),
        "<|im_start|>user\n<tool_response>\n42\n</tool_response>\n<tool_response>\n7\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
    );
    assert_eq!(Role::parse("developer"), Some(Role::System));
    assert_eq!(Role::parse("robot"), None);
}

#[test]
fn render_tools_and_calls() {
    let tools = [r#"{"type": "function", "function": {"name": "f"}}"#.to_string()];
    let mut call = ChatMessage::new(Role::Assistant, "");
    call.tool_calls =
        vec![ToolCall { name: "f".into(), arguments: "{}".into() }, ToolCall { name: "f".into(), arguments: r#"{"a": 1}"#.into() }];
    let msgs = [ChatMessage::new(Role::User, "go"), call, ChatMessage::new(Role::Tool, "ok")];
    let t = ChatTemplate::ChatMl { think: Thinking::Skip };
    let text = t.render_with_tools(&msgs, &tools);
    let expected = concat!(
        "<|im_start|>system\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n",
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        r#"{"type": "function", "function": {"name": "f"}}"#,
        "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n",
        "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n",
        "<|im_start|>user\ngo<|im_end|>\n",
        // Qwen3 lays out no reasoning block for an earlier assistant turn.
        "<|im_start|>assistant\n<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>\n",
        "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}}\n</tool_call><|im_end|>\n",
        "<|im_start|>user\n<tool_response>\nok\n</tool_response><|im_end|>\n",
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
    assert_eq!(text, expected);
    // A reasoning block in the content is taken apart.
    let mut m = ChatMessage::new(Role::Assistant, "<think>\nwhy\n</think>\n\nanswer");
    let open = ChatTemplate::ChatMl { think: Thinking::Open };
    assert_eq!(split_reasoning(&m), ("why".to_string(), "answer".to_string()));
    m.tool_calls = vec![ToolCall { name: "f".into(), arguments: "{}".into() }];
    let text = open.render_with_tools(&[m], &tools);
    assert!(text.ends_with("<|im_start|>assistant\n<think>\nwhy\n</think>\n\nanswer\n<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call><|im_end|>\n<|im_start|>assistant\n<think>\n"), "{text}");
}

/// A task that offers tools lays them out itself, in a system message, as
/// a server lays out a request's tools.
#[test]
fn the_tools_prompt_as_a_system_message_renders_as_tools() {
    let tools = [r#"{"type": "function", "function": {"name": "f"}}"#.to_string(), r#"{"type": "function"}"#.to_string()];
    let plain = ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() };
    let chatml = [Thinking::Skip, Thinking::Open, Thinking::Unsupported].map(|think| ChatTemplate::ChatMl { think });
    for t in chatml.into_iter().chain([plain]) {
        for system in [None, Some("Be brief.")] {
            let user = ChatMessage::new(Role::User, "go");
            let baked = [ChatMessage::new(Role::System, tools_system(system, &tools)), user.clone()];
            let given: Vec<ChatMessage> = system.map(|s| ChatMessage::new(Role::System, s)).into_iter().chain([user]).collect();
            assert_eq!(t.render(&baked), t.render_with_tools(&given, &tools), "{t:?}, system {system:?}");
        }
    }
}

#[test]
fn reasoning_split_whole_and_streamed() {
    let text = "<think>\nLet me see.\n</think>\n\nThe answer is 4.";
    let expected = ReplyParts { reasoning: "Let me see.".into(), content: "The answer is 4.".into() };
    assert_eq!(ReasoningSplitter::split(true, text), expected);
    // Any split into pieces, including inside tags, gives the same result.
    for step in 1..=4 {
        let mut s = ReasoningSplitter::new(true);
        let mut parts = ReplyParts::default();
        let chars: Vec<char> = text.chars().collect();
        for piece in chars.chunks(step) {
            parts.extend(s.push(&piece.iter().collect::<String>()));
        }
        parts.extend(s.finish());
        assert_eq!(parts, expected, "pieces of {step}");
    }
}

#[test]
fn reasoning_split_edge_cases() {
    assert_eq!(ReasoningSplitter::split(true, "Plain answer"), ReplyParts { reasoning: "".into(), content: "Plain answer".into() });
    assert_eq!(ReasoningSplitter::split(true, "<think>cut off"), ReplyParts { reasoning: "cut off".into(), content: "".into() });
    assert_eq!(ReasoningSplitter::split(true, "<thi"), ReplyParts { reasoning: "".into(), content: "<thi".into() });
    assert_eq!(ReasoningSplitter::split(false, "<think>x</think>y").content, "<think>x</think>y");
    let mut s = ReasoningSplitter::new(true);
    assert!(s.push("<think>ab</thi").reasoning == "ab");
    assert_eq!(s.push("nk>c").content, "c");
    assert_eq!(partial_suffix("ab</th", THINK_CLOSE), 4);
    assert_eq!(partial_suffix("x", THINK_CLOSE), 0);
}

#[test]
fn thinking_follows_the_models_own_template() {
    /// A tokenizer that knows `<think>`, with a chat template.
    struct Tok(Option<&'static str>);
    impl Tokenizer for Tok {
        fn encode(&self, _: &str) -> Vec<u32> {
            Vec::new()
        }
        fn decode_bytes(&self, _: &[u32]) -> Vec<u8> {
            Vec::new()
        }
        fn vocab_size(&self) -> usize {
            1
        }
        fn eos_id(&self) -> Option<u32> {
            None
        }
        fn token_id(&self, token: &str) -> Option<u32> {
            (token == THINK_OPEN).then_some(0)
        }
        fn chat_template(&self) -> Option<&str> {
            self.0
        }
    }
    // Ternary-Bonsai's template always pre-fills an empty block; Qwen3's only
    // when thinking is switched off, Maple's opens one.
    let bonsai = r"{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<think>\n\n</think>\n\n' }}{%- endif %}";
    let qwen3 = r"{{- '<|im_start|>assistant\n' }}{%- if enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}";
    let maple = r"{{- '<|im_start|>assistant\n<think>\n' }}";
    assert_eq!(Thinking::detect(&Tok(Some(bonsai)), true), Thinking::Skip);
    assert_eq!(Thinking::detect(&Tok(Some("<|im_start|>assistant\n<think>\n\n</think>\n\n")), true), Thinking::Skip);
    for template in [None, Some(qwen3), Some(maple)] {
        assert_eq!(Thinking::detect(&Tok(template), true), Thinking::Open, "{template:?}");
        assert_eq!(Thinking::detect(&Tok(template), false), Thinking::Skip, "{template:?}");
    }
    // Reasoning is only a guess without the model's template (a `.trit` file
    // converted by an earlier version), which the CLI points out.
    let chat = |think| ChatTemplate::ChatMl { think };
    assert!(chat(Thinking::Open).reasoning_is_guessed(&Tok(None)));
    assert!(!chat(Thinking::Open).reasoning_is_guessed(&Tok(Some(maple))));
    assert!(!chat(Thinking::Skip).reasoning_is_guessed(&Tok(None)));
}

#[test]
fn a_tool_call_ends_the_reasoning_where_calls_are_parsed() {
    // A model that skips `</think>` (Ternary-Bonsai with reasoning pre-filled)
    // still makes its call; elsewhere the tag stays reasoning.
    let text = "Weather needed.\n<tool_call>\n{}\n</tool_call>";
    let calls = ReplyParts { reasoning: "Weather needed.".into(), content: "<tool_call>\n{}\n</tool_call>".into() };
    for step in 1..=5 {
        let chars: Vec<char> = text.chars().collect();
        let split = |mut s: ReasoningSplitter| {
            let mut parts = ReplyParts::default();
            chars.chunks(step).for_each(|piece| parts.extend(s.push(&piece.iter().collect::<String>())));
            parts.extend(s.finish());
            parts
        };
        assert_eq!(split(ReasoningSplitter::opened().ending_at_calls()), calls, "pieces of {step}");
        assert_eq!(split(ReasoningSplitter::opened()), ReplyParts { reasoning: text.into(), content: "".into() }, "pieces of {step}");
    }
    // Whichever tag comes first ends the reasoning.
    let s = || ReasoningSplitter::opened().ending_at_calls();
    let mut first = s();
    let mut parts = first.push("a</think>b<tool_call>c");
    parts.extend(first.finish());
    assert_eq!(parts, ReplyParts { reasoning: "a".into(), content: "b<tool_call>c".into() });
    let mut first = s();
    assert_eq!(first.push("a<tool_call>b</think>c"), ReplyParts { reasoning: "a".into(), content: "<tool_call>b</think>c".into() });
}

#[test]
fn split_reply_separates_the_prompt_from_the_generated_reply() {
    let mut msgs = conversation();
    msgs.truncate(3);
    for think in [Thinking::Unsupported, Thinking::Skip] {
        let t = ChatTemplate::ChatMl { think };
        let (prompt, reply) = t.split_reply(&msgs, &[]).unwrap();
        assert_eq!(prompt, t.turn("Be brief.", true, false, "hi"));
        assert_eq!(reply, "Hello!<|im_end|>");
    }
    // A pre-filled `<think>` block is continued by the reasoning.
    let open = ChatTemplate::ChatMl { think: Thinking::Open };
    assert!(open.split_reply(&msgs, &[]).is_err());
    msgs[2].reasoning = Some("Hmm.".into());
    let (prompt, reply) = open.split_reply(&msgs, &[]).unwrap();
    assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n"));
    assert_eq!(reply, "Hmm.\n</think>\n\nHello!<|im_end|>");
    msgs[2].reasoning = None;

    // A plain reply ends with the newline and the user prefix that stop generation.
    let plain = ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() };
    assert_eq!(plain.split_reply(&msgs, &[]).unwrap(), ("Be brief.\nUser: hi\nAssistant:".into(), "Hello!\nUser:".into()));

    // Tool calls are part of the reply; the tools go into the prompt.
    let t = ChatTemplate::ChatMl { think: Thinking::Skip };
    msgs[2].tool_calls = vec![ToolCall { name: "f".into(), arguments: "{}".into() }];
    let tools = ["{\"type\": \"function\"}".to_string()];
    let (prompt, reply) = t.split_reply(&msgs, &tools).unwrap();
    assert!(prompt.contains("<tools>") && prompt.ends_with("<think>\n\n</think>\n\n"));
    assert_eq!(reply, "Hello!\n<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call><|im_end|>");

    assert!(t.split_reply(&msgs[..2], &[]).is_err());
    assert!(t.split_reply(&[], &[]).is_err());
}

#[test]
fn split_replies_end_with_the_stop_string_that_ends_generation() {
    let mut msgs = conversation();
    msgs.truncate(3);
    let templates = [
        ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() },
        ChatTemplate::Plain { user: "Q:".into(), assistant: "A:".into() },
        ChatTemplate::ChatMl { think: Thinking::Unsupported },
        ChatTemplate::ChatMl { think: Thinking::Skip },
        ChatTemplate::ChatMl { think: Thinking::Open },
    ];
    for t in &templates {
        msgs[2].reasoning = t.reasoning().then(|| "Hmm.".into());
        let (_, reply) = t.split_reply(&msgs, &[]).unwrap();
        let stops = t.stop_strings();
        let ends_with = |s: &String| reply.ends_with(s.as_str()) && reply.matches(s.as_str()).count() == 1;
        assert!(stops.iter().any(ends_with), "{t:?}: reply {reply:?} does not end with one of {stops:?}");
    }

    // Generation would stop inside a reply that holds a stop string.
    msgs[2].reasoning = None;
    for (t, content) in [(&templates[0], "One.\nUser: two."), (&templates[3], "One.<|im_end|>two.")] {
        msgs[2].content = content.into();
        let err = t.split_reply(&msgs, &[]).unwrap_err().to_string();
        assert!(err.contains("exactly once, at its end"), "{t:?}: {err}");
    }
}
