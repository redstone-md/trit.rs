use super::super::grammar::Constraint;
use super::super::ReasoningSplitter;
use super::*;
use serde_json::json;

fn tool(name: &str, parameters: Value) -> Tool {
    Tool { name: name.into(), parameters, rendered: String::new() }
}

fn tools() -> Vec<Tool> {
    vec![
        tool("get_weather", json!({ "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] })),
        tool("now", json!({ "type": "object", "properties": {} })),
    ]
}

fn constraint(choice: ToolChoice, parallel: bool, format: ResponseFormat, reasoning: bool) -> ReplyConstraint {
    let stops = vec!["<|im_end|>".to_string()];
    ReplyConstraint::new(ReplySpec::new(&tools(), &choice, parallel, &format, CallFormat::Hermes, reasoning, stops).unwrap().unwrap())
}

/// Whether `text` is accepted and may end there.
fn accepts(c: &ReplyConstraint, text: &str) -> bool {
    let mut c = c.clone();
    let ok = c.allows(text.as_bytes());
    c.advance(text.as_bytes());
    ok && c.can_end()
}

const CALL: &str = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

#[test]
fn auto_tools_allow_text_and_valid_calls() {
    let c = constraint(ToolChoice::Auto, true, ResponseFormat::Text, false);
    assert!(accepts(&c, "Just text < and <tool and <tool_ca."));
    assert!(accepts(&c, &format!("Let me check.\n{CALL}\n{CALL}")));
    assert!(!c.allows(b"<tool_call>\n{\"name\": \"rm_rf\""));
    assert!(!c.allows(b"<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {}}"));
    assert!(!accepts(&c, "<tool_call>\n{\"name\": \"now\", \"arguments\": {}}"), "the call must be closed");
    // A stop string cannot end the reply inside a call.
    assert!(!c.allows(b"<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"<|im_end|>"));
    assert!(c.allows(b"Done.<|im_end|>"));
    let single = constraint(ToolChoice::Auto, false, ResponseFormat::Text, false);
    assert!(accepts(&single, CALL) && !single.allows(format!("{CALL}\n<tool_call>").as_bytes()));
    assert!(accepts(&single, &format!("{CALL}\n")) && !single.allows(format!("{CALL}\nMore.").as_bytes()));
    let none = ReplyConstraint::new(
        ReplySpec::new(&tools(), &ToolChoice::None, true, &ResponseFormat::Text, CallFormat::Hermes, false, vec![]).unwrap().unwrap(),
    );
    assert!(accepts(&none, "<tool_ca") && !none.allows(b"<tool_call>"));
}

#[test]
fn required_and_named_calls() {
    let c = constraint(ToolChoice::Required, true, ResponseFormat::Text, false);
    assert!(!c.can_end() && !c.allows(b"Sure") && c.allows(b"\n<tool"));
    assert!(accepts(&c, &format!("{CALL}\n{CALL}")));
    assert!(!c.allows(format!("{CALL}\nDone").as_bytes()));
    let spec =
        ReplySpec::new(&tools(), &ToolChoice::Function("now".into()), true, &ResponseFormat::Text, CallFormat::Hermes, false, vec![])
            .unwrap()
            .unwrap();
    assert_eq!(spec.prefill(), "<tool_call>\n{\"name\": \"now\", \"arguments\": ");
    let mut named = ReplyConstraint::new(spec);
    named.advance(b"<tool_call>\n{\"name\": \"now\", \"arguments\": ");
    assert!(named.allows(b"{}}\n</tool_call>") && !named.allows(b"[]"));
    assert_eq!(named.completion().unwrap(), b"{}}</tool_call>");
    // With reasoning the tag is not pre-filled but forced after it.
    let think = constraint(ToolChoice::Required, true, ResponseFormat::Text, true);
    assert!(think.allows(b"I should call it.</think>\n\n<tool_call>") && !think.allows(b"x</think>\n\nNo."));
    assert_eq!(
        String::from_utf8(think.completion().unwrap()).unwrap(),
        "</think><tool_call>{\"name\":\"now\",\"arguments\":{}}</tool_call>"
    );
}

#[test]
fn json_replies() {
    let c = constraint(ToolChoice::None, true, ResponseFormat::Json { schema: None }, false);
    assert!(accepts(&c, " {\"a\": [1, 2]}\n") && !c.allows(b"Here") && !c.allows(b"[1]"));
    assert!(accepts(&c, "{} \n") && !c.allows(b"{} x"));
    let mut open = c.clone();
    open.advance(b"{\"a\": \"x");
    assert_eq!(open.completion().unwrap(), b"\"}");
    let schema = json!({ "type": "object", "properties": { "n": { "type": "integer" } }, "required": ["n"] });
    let typed = constraint(ToolChoice::None, true, ResponseFormat::Json { schema: Some(Json::from_value(&schema)) }, true);
    assert!(accepts(&typed, "Thinking.</think>\n{\"n\": 3}") && !typed.allows(b"</think>{\"n\": \"3\""));
    // JSON or a tool call.
    let either = constraint(ToolChoice::Auto, true, ResponseFormat::Json { schema: None }, false);
    assert!(accepts(&either, CALL) && accepts(&either, "{}"));
}

#[test]
fn completions_are_accepted_unless_they_contain_a_stop_string() {
    let properties = json!({ "name": { "type": "string" }, "n": { "type": "integer" } });
    let schema = json!({ "type": "object", "properties": properties, "required": ["name", "n"] });
    let c = |choice, format, stop: &str| {
        ReplyConstraint::new(
            ReplySpec::new(&tools(), &choice, true, &format, CallFormat::Hermes, false, vec![stop.into()]).unwrap().unwrap(),
        )
    };
    let cases = [
        (ToolChoice::None, ResponseFormat::Json { schema: Some(Json::from_value(&schema)) }, "{\"n\": 12,\"name\":\"a", "\"}"),
        (ToolChoice::Required, ResponseFormat::Text, CALL, "}</"),
    ];
    for (choice, format, text, stop) in cases {
        let mut free = c(choice.clone(), format.clone(), "<|im_end|>");
        let mut stopped = c(choice, format, stop);
        let mut cut = 0;
        for (at, b) in text.as_bytes().chunks(1).enumerate() {
            let rest = String::from_utf8(free.completion().unwrap()).unwrap();
            assert!(accepts(&free, &rest), "{rest}");
            // The room needed is known all the same, but the stop string
            // would cut the reply before its end: it is never written.
            assert_eq!(stopped.completion(), free.completion());
            let stops = (text[..at].to_string() + &rest).contains(stop);
            assert_eq!(accepts(&stopped, &rest), !stops, "{rest}");
            cut += usize::from(stops);
            if !stopped.allows(b) {
                break;
            }
            free.advance(b);
            stopped.advance(b);
        }
        assert!(cut > 0, "{stop}");
    }
}

#[test]
fn a_stop_string_after_the_json_of_a_call_ends_the_reply() {
    let stopped = |stop: &str, text: &str| {
        let spec = ReplySpec::new(&tools(), &ToolChoice::Auto, true, &ResponseFormat::Text, CallFormat::Hermes, false, vec![stop.into()])
            .unwrap()
            .unwrap();
        let mut c = ReplyConstraint::new(spec);
        let allowed = c.allows(text.as_bytes());
        c.advance(text.as_bytes());
        (allowed, allowed && c.can_end())
    };
    // (The tag ends a call by itself: `CALL` is whole.)
    for stop in ["</tool_call>", "\n</tool_call>", "</"] {
        let end = CALL.find(stop).unwrap() + stop.len();
        assert_eq!(stopped(stop, &CALL[..end]), (true, true), "{stop:?}");
        assert_eq!(stopped(stop, &CALL[..end - 1]), (true, false), "{stop:?}");
        // What is left of the text is a whole call.
        let r = parse(&CALL[..end - stop.len()], false);
        assert_eq!(calls(&r), [("get_weather", r#"{"city": "Paris"}"#)], "{stop:?}");
    }
    // These would take a part of the JSON with them.
    for stop in ["}\n</tool_call>", "}}", "Par"] {
        assert!(!stopped(stop, CALL).0, "{stop:?}");
    }
}

fn parse(text: &str, reasoning: bool) -> ParsedReply {
    let splitter = if reasoning { ReasoningSplitter::opened() } else { ReasoningSplitter::new(false) };
    ParsedReply::parse(ReplyParser::new(splitter, true), text)
}

fn calls(reply: &ParsedReply) -> Vec<(&str, &str)> {
    reply.calls.iter().map(|(_, n, a)| (n.as_str(), a.as_str())).collect()
}

#[test]
fn parses_calls_out_of_replies() {
    let r = parse(&format!("Let me check.\n{CALL}\n<tool_call>\n{{\"name\": \"now\", \"arguments\": {{}}}}\n</tool_call>"), false);
    assert_eq!(r.content, "Let me check.");
    assert_eq!(calls(&r), [("get_weather", r#"{"city": "Paris"}"#), ("now", "{}")]);
    assert!(r.calls.iter().all(|(id, _, _)| id.starts_with("call_") && id.len() == 29));
    assert_ne!(r.calls[0].0, r.calls[1].0);

    // Reasoning first; no closing tag at the end; compact JSON without whitespace.
    let r = parse("Weather needed.\n</think>\n\n<tool_call>{\"name\":\"now\",\"arguments\":{\"a\":{\"b\":1}}}", true);
    assert_eq!((r.reasoning.as_str(), r.content.as_str()), ("Weather needed.", ""));
    assert_eq!(calls(&r), [("now", r#"{"a":{"b":1}}"#)]);

    // Other key orders and string arguments are parsed as a whole.
    let r = parse("<tool_call>{\"arguments\": {\"x\": 1.0}, \"name\": \"f\"}</tool_call> after", false);
    assert_eq!((calls(&r), r.content.as_str()), (vec![("f", r#"{"x": 1.0}"#)], "after"));
    let r = parse("<tool_call>{\"name\": \"f\", \"arguments\": \"{\\\"x\\\":1}\"}</tool_call>", false);
    assert_eq!(calls(&r), [("f", r#"{"x":1}"#)]);
    // What is not a call stays text.
    let r = parse("a <tool_call>oops</tool_call> b", false);
    assert_eq!((r.content.as_str(), r.calls.len()), ("a<tool_call>oops</tool_call>b", 0));
    let r = parse("  plain text\n", false);
    assert_eq!((r.content.as_str(), r.calls.len()), ("  plain text\n", 0));
    // Nor is the start of a tag that the model never finished.
    for (text, content) in [("Hi <tool_call", "Hi"), ("Hi <tool_", "Hi"), ("Hi <tool", "Hi <tool"), ("Hi <tool_call x", "Hi <tool_call x")]
    {
        assert_eq!(parse(text, false).content, content);
    }
    // A call cut off (by the token limit) before its name is complete is
    // dropped, not shown with a closing tag the model never wrote.
    for cut in ["<tool_call>\n", "Hi <tool_call>\n{\"name", "Hi\n<tool_call>\n{\"name\": \"f\", \"argu"] {
        let r = parse(cut, false);
        assert_eq!((r.content.as_str(), r.calls.len()), (cut.split('<').next().unwrap().trim_end(), 0), "{cut:?}");
    }
}

#[test]
fn a_call_written_inside_the_reasoning_is_a_call() {
    // A model that skips `</think>` (Ternary-Bonsai with reasoning
    // pre-filled): its call ends the reasoning, is constrained and parsed.
    let auto = constraint(ToolChoice::Auto, true, ResponseFormat::Text, true);
    assert!(accepts(&auto, &format!("Weather needed.\n{CALL}")));
    assert!(!auto.allows(b"Hmm.\n<tool_call>\n{\"name\": \"rm_rf\""));
    assert!(accepts(&constraint(ToolChoice::Required, true, ResponseFormat::Text, true), CALL));
    let r = parse(&format!("Weather needed.\n{CALL}"), true);
    assert_eq!((r.reasoning.as_str(), r.content.as_str()), ("Weather needed.", ""));
    assert_eq!(calls(&r), [("get_weather", r#"{"city": "Paris"}"#)]);
    // Where calls are not allowed, no call can start there either.
    let none = ReplyConstraint::new(
        ReplySpec::new(&tools(), &ToolChoice::None, true, &ResponseFormat::Text, CallFormat::Hermes, true, vec![]).unwrap().unwrap(),
    );
    assert!(accepts(&none, "Thinking <tool_ca") && !none.allows(b"x<tool_call>"));
}

#[test]
fn a_closing_tag_in_an_argument_does_not_end_the_call() {
    let html = r#"{"html":"a </tool_call> b","n":{"x":"}\\\"</tool_call>"}}"#;
    let call = format!("<tool_call>\n{{\"name\": \"f\", \"arguments\": {html}}}\n</tool_call>");
    let r = parse(&format!("Hi\n{call}\n{call}"), false);
    assert_eq!((calls(&r), r.content.as_str()), (vec![("f", html), ("f", html)], "Hi"));
    // Cut off after its JSON or within the tag, too.
    for cut in [1, 12, 13] {
        assert_eq!(calls(&parse(&call[..call.len() - cut], false)), [("f", html)], "{cut}");
    }
    let r = parse("<tool_call>{\"arguments\":{\"x\":\"</tool_call>\"},\"name\":\"f\"}</tool_call> ok", false);
    assert_eq!((calls(&r), r.content.as_str()), (vec![("f", r#"{"x": "</tool_call>"}"#)], "ok"));
    // Where the JSON is broken or never ends, the first tag closes the call.
    for (args, after) in
        [(r#"{"a":"x"#, " and </tool_call>"), (r#"{"a":"x"#, " \"b\" more </tool_call>"), (r#"{"a" "x"#, "\"}}</tool_call>")]
    {
        let r = parse(&format!("<tool_call>{{\"name\":\"f\",\"arguments\":{args}</tool_call>{after}"), false);
        assert_eq!((calls(&r), r.content.as_str()), (vec![("f", args)], after.trim_start()));
    }
}

#[test]
fn the_text_after_a_call_with_a_closing_tag_in_it_is_located() {
    let call = r#"<tool_call>{"name":"f","arguments":{"a":"</tool_call> b"}}</tool_call>"#;
    let text = format!("b {call}{call} b");
    let mut parser = ReplyParser::new(ReasoningSplitter::new(false), true);
    let mut cursor = parser.cursor();
    let mut events = parser.push(&text);
    events.extend(parser.finish());
    let found: Vec<_> = events.iter().filter_map(|e| cursor.locate(&text, e)).collect();
    assert_eq!(found, [0..1, text.len() - 1..text.len()]);
}

#[test]
fn streaming_matches_whole_parse() {
    let mut texts = vec![
        format!("Checking now.\n\n{CALL}\n{CALL}\n"),
        "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": {\"b\": [1, 2]} , \"c\": \"}\"} }\n</tool_call>".to_string(),
        "Ok </tool <tool_call x".to_string(),
        "<tool_call>{\"name\": \"é\", \"arguments\": {\"t\": \"ü\"}}".to_string(),
        "Cut <tool_call>\n{\"name\": \"f".to_string(),
        "<tool_call>{\"name\":\"f\",\"arguments\":{\"a\":\"x </tool_call> }\"}}</tool_call> <tool_call>{\"name\":\"g\",\"arguments\":{}}</tool_call> y".to_string(),
        "<tool_call>{\"name\":\"f\",\"arguments\":{\"a\":\"x</tool_call> y <tool_call>{\"name\":\"g\",\"arguments\":{}}</tool_call> z".to_string(),
        "<tool_call>{\"name\":\"f\",\"arguments\":{\"a\":\"x</tool_call> y <tool_".to_string(),
        "<tool_call>[\"</tool_call>\"] <tool_call>{\"x\":\"</tool_call>\"} </tool_call>".to_string(),
    ];
    // Numbers cut off are not broken JSON yet; the last two are.
    for n in ["-5", "12.5", "1e5", "1E-5", "-0.5e+10", "5", "true", "-", "1.e"] {
        texts.push(format!("<tool_call>{{\"name\":\"f\",\"arguments\":{{\"a\":\"x </tool_call> y\",\"n\":{n}}}}}</tool_call> z"));
    }
    for text in &texts {
        let whole = parse(text, false);
        let check = |pieces: Vec<String>| {
            let streamed = streamed(&pieces);
            assert!(whole.content.contains("tool_call>") || !streamed.content.contains("tool_call>"));
            assert_eq!((&streamed.content, calls(&streamed)), (&whole.content, calls(&whole)), "{pieces:?}");
        };
        let chars: Vec<char> = text.chars().collect();
        (1..=7).for_each(|step| check(chars.chunks(step).map(String::from_iter).collect()));
        (0..chars.len()).for_each(|at| check(vec![String::from_iter(&chars[..at]), String::from_iter(&chars[at..])]));
    }
}

/// The reply that comes in `pieces`.
fn streamed(pieces: &[String]) -> ParsedReply {
    let mut parser = ReplyParser::new(ReasoningSplitter::new(false), true);
    let mut events: Vec<ReplyEvent> = pieces.iter().flat_map(|piece| parser.push(piece)).collect();
    events.extend(parser.finish());
    let mut reply = ParsedReply::default();
    for e in events {
        match e {
            ReplyEvent::Reasoning(r) => reply.reasoning.push_str(&r),
            ReplyEvent::Text(t) => reply.content.push_str(&t),
            ReplyEvent::CallStart { id, name, index } => {
                assert_eq!(index, reply.calls.len());
                reply.calls.push((id, name, String::new()));
            }
            ReplyEvent::CallArguments { index, text } => reply.calls[index].2.push_str(&text),
        }
    }
    reply
}
