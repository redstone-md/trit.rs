mod cost;
mod ends;
mod open;
mod stops;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::json;

use super::super::*;
use super::*;
use crate::inference::grammar::{Constraint, JsonMachine};
use crate::inference::ReasoningSplitter;

fn edit_schema() -> Value {
    json!({
        "type": "object",
        "$defs": { "tag": { "type": "object", "properties": { "k": { "type": "string" } }, "required": ["k"], "additionalProperties": false } },
        "properties": {
            "path": { "type": "string" },
            "mode": { "enum": ["fast", "\"slow\"\n", "é"] },
            "line": { "type": "integer", "minimum": 3 },
            "all": { "type": "boolean" },
            "tags": { "type": "array", "items": { "$ref": "#/$defs/tag" }, "maxItems": 3 },
            "note": { "anyOf": [{ "type": "string", "minLength": 2 }, { "type": "null" }, { "type": "integer" }] },
            "any": {},
        },
        "required": ["path", "line", "mode"],
        "additionalProperties": false,
    })
}

/// A function with two kinds of arguments, which read the same text differently.
fn kinds_schema() -> Value {
    json!({ "anyOf": [
        { "type": "object", "properties": { "v": { "enum": ["1", "x"] }, "a": { "type": "string" } }, "required": ["v", "a"] },
        { "type": "object", "properties": { "v": { "type": "integer" }, "bee": { "type": "boolean" } }, "required": ["v", "bee"] },
    ] })
}

/// A function that takes parameters by any name, numbers but for `v`.
fn map_schema() -> Value {
    json!({ "type": "object", "properties": { "v": { "type": "string" } }, "additionalProperties": { "type": "integer" } })
}

fn tools() -> Vec<Tool> {
    let tool = |name: &str, parameters| Tool { name: name.into(), parameters, rendered: String::new() };
    let now = json!({ "type": "object", "properties": {}, "additionalProperties": false });
    vec![tool("edit", edit_schema()), tool("now", now), tool("kinds", kinds_schema()), tool("set", map_schema())]
}

fn spec(choice: ToolChoice) -> ReplySpec {
    let stops = vec!["<|im_end|>".to_string()];
    ReplySpec::new(&tools(), &choice, true, &ResponseFormat::Text, CallFormat::QwenXml, false, stops).unwrap().unwrap()
}

fn constraint(choice: ToolChoice) -> ReplyConstraint {
    ReplyConstraint::new(spec(choice))
}

fn parser() -> ReplyParser {
    ReplyParser::new(ReasoningSplitter::new(false), true).reading(spec(ToolChoice::Auto).calls.as_ref())
}

/// Whether `text` is accepted and may end there.
fn accepts(text: &str) -> bool {
    let mut c = constraint(ToolChoice::Auto);
    let ok = c.allows(text.as_bytes());
    c.advance(text.as_bytes());
    ok && c.can_end()
}

/// The text of a call of `name` with `args`, as the chat templates write it.
fn call(name: &str, args: &[(&str, &str)]) -> String {
    let args: String = args.iter().map(|(k, v)| format!("<parameter={k}>\n{v}\n</parameter>\n")).collect();
    format!("<tool_call>\n<function={name}>\n{args}</function>\n</tool_call>")
}

/// Whether the arguments `text` fit the schema of the function `name`.
fn valid(name: &str, text: &str) -> bool {
    let tool = tools().into_iter().find(|t| t.name == name).unwrap();
    let mut m = JsonMachine::new(Arc::new(Schema::compile(&tool.parameters).unwrap()));
    m.feed(text.as_bytes()) && m.is_complete()
}

const REQUIRED: [(&str, &str); 3] = [("path", "a"), ("line", "3"), ("mode", "fast")];

fn with(name: &str, value: &str) -> String {
    let mut args = REQUIRED.to_vec();
    args.retain(|(k, _)| *k != name);
    args.push((name, value));
    call("edit", &args)
}

#[test]
fn only_valid_calls_are_accepted() {
    assert!(accepts("Just <text>, <tool_ca") && accepts(&call("now", &[])) && accepts(&call("edit", &REQUIRED)));
    assert!(accepts(&format!("Editing.\n\n{}\n{}", call("edit", &REQUIRED), call("now", &[]))));
    assert!(!accepts(&call("rm", &[])), "an unknown function");
    assert!(!accepts(&call("now", &[("x", "1")])), "an unknown parameter");
    assert!(!accepts(&call("edit", &REQUIRED[..2])), "a required parameter is missing");
    assert!(!accepts(&call("edit", &[&REQUIRED[..], &REQUIRED[..1]].concat())), "a parameter given twice");
    assert!(!accepts(&call("edit", &REQUIRED).replace("</function>\n", "")));
    let good = [
        ("path", "<parameter=path>\n<parameter=a>\n</parameter>\n</parameter>\n </function"),
        ("path", "if x:\n  \"y\" <b>\\n</parameter> \n</param>\n</tool_call>"),
        ("path", ""),
        ("mode", "\"slow\"\n"),
        ("mode", "é"),
        ("line", "12"),
        ("all", "true"),
        ("tags", "[{\"k\": \"a\\n</parameter>\"},\n {\"k\": \"\"}]"),
        ("note", "null"),
        ("note", "nullify"),
        ("note", "-7"),
        ("any", "{\"a\": [1]}"),
        ("any", "{\"a\": [1"),
    ];
    for (name, value) in good {
        assert!(accepts(&with(name, value)), "{name}: {value:?}");
    }
    let bad = [
        ("mode", "slow"),
        ("mode", ""),
        ("line", "2"),
        ("line", "x"),
        ("line", "\"5\""),
        ("line", ""),
        ("all", "True"),
        ("tags", "[{}]"),
        ("tags", "[{\"k\": \"a\", \"z\": 1}]"),
        ("note", "x"),
        ("path", "<|im_end|>"),
    ];
    for (name, value) in bad {
        assert!(!accepts(&with(name, value)), "{name}: {value:?}");
    }
    // Models leave out the empty line of an empty value, too.
    assert!(accepts(&with("path", "").replace("\n\n</parameter>", "\n</parameter>")));
}

#[test]
fn arguments_become_typed_json() {
    let tags = r#"[{"k": "ü"}]"#;
    let args = [
        ("path", " a\n\t\"b\" \\ é</tool_call>\n</parameter"),
        ("line", "12"),
        ("mode", "\"slow\"\n"),
        ("all", "false"),
        ("tags", tags),
        ("note", "5"),
        ("any", "\"q\""),
    ];
    let text = format!("Hi.\n\n{}\n{}\nBye", call("edit", &args), call("now", &[]));
    let reply = ParsedReply::parse(parser(), &text);
    assert_eq!((reply.content.as_str(), reply.calls.len()), ("Hi.Bye", 2));
    let want = format!(
        r#"{{"path": " a\n\t\"b\" \\ é</tool_call>\n</parameter", "line": 12, "mode": "\"slow\"\n", "all": false, "tags": {tags}, "note": 5, "any": "\"q\""}}"#
    );
    assert_eq!((reply.calls[0].1.as_str(), reply.calls[0].2.as_str()), ("edit", want.as_str()));
    assert_eq!((reply.calls[1].1.as_str(), reply.calls[1].2.as_str()), ("now", "{}"));
    assert!(valid("edit", &want));
    let empty = ParsedReply::parse(parser(), &with("path", "").replace("\n\n</parameter>", "\n</parameter>"));
    assert!(empty.calls[0].2.ends_with(r#""path": ""}"#), "{:?}", empty.calls);
}

/// The events of `text` fed in the pieces that `cuts` (byte offsets) make.
fn streamed(text: &str, cuts: &[usize]) -> (Vec<ReplyEvent>, ParsedReply) {
    let mut parser = parser();
    let mut ends = cuts.to_vec();
    ends.push(text.len());
    let (mut events, mut from) = (Vec::new(), 0);
    for end in ends {
        events.extend(parser.push(&text[from..end]));
        from = end;
    }
    events.extend(parser.finish());
    let mut reply = ParsedReply::default();
    for e in events.clone() {
        match e {
            ReplyEvent::Reasoning(r) => reply.reasoning.push_str(&r),
            ReplyEvent::Text(t) => reply.content.push_str(&t),
            ReplyEvent::CallStart { name, .. } => reply.calls.push((String::new(), name, String::new())),
            ReplyEvent::CallArguments { index, text } => reply.calls[index].2.push_str(&text),
        }
    }
    (events, reply)
}

#[test]
fn every_split_gives_the_same_reply() {
    let args = [
        ("path", "é\n</par </tool_call><parameter>\n</parameter>\n</functio\n"),
        ("line", "33"),
        ("mode", "é"),
        ("note", "12\n</parameter>\n monkeys"),
        ("tags", "[ {\"k\":\n\"\"} ]"),
    ];
    let whole = format!("Now.\n\n{}\n{}\nok", call("edit", &args), call("kinds", &[("v", "1"), ("bee", "true")]));
    let texts = [
        whole.clone(),
        whole[..whole.find("monkeys").unwrap()].to_string(),
        "a <tool_call>\n<function=ed".to_string(),
        "a <tool_call".to_string(),
        "a <tool_call>\n<function=now>\n</function>\n</tool_ca".to_string(),
        "a <tool_call>\n<function=now>\n</function>\n</tool_call>\n<tool_call".to_string(),
        "a <tool_call>\n<function=edit>\n<parameter=path>\nb\n</param".to_string(),
        "a <tool_call>oops</tool_call> b".to_string(),
        format!("{} <tool_call>\n<function=rm>\n</function>\n</tool_call> b", call("now", &[])),
    ];
    for text in &texts {
        let (_, want) = streamed(text, &[]);
        let cuts: Vec<usize> = (1..text.len()).filter(|&i| text.is_char_boundary(i)).collect();
        assert_eq!(streamed(text, &cuts).1, want, "{text:?} by characters");
        for &cut in &cuts {
            assert_eq!(streamed(text, &[cut]).1, want, "{text:?} cut at {cut}");
        }
    }
    let shown = |i: usize| (streamed(&texts[i], &[]).1.content, streamed(&texts[i], &[]).1.calls.len());
    // Tags that were not finished are not shown.
    let cut = [2, 3, 4, 5, 6].map(shown);
    assert_eq!((shown(0), cut), (("Now.ok".into(), 2), [0, 0, 1, 1, 1].map(|calls| ("a".to_string(), calls))));
    assert!(streamed(&texts[6], &[]).1.calls[0].2 == r#"{"path": "b"#);
    assert_eq!(shown(7), ("a<tool_call>oops</tool_call>b".into(), 0));
    assert_eq!(shown(8).1, 1);
    // Strings arrive as they are written, not once they end.
    let start = "<tool_call>\n<function=edit>\n<parameter=path>\nsrc/main";
    let (events, _) = streamed(start, &[]);
    assert!(matches!(&events[1], ReplyEvent::CallArguments { text, .. } if text == "{\"path\": \"src/main"), "{events:?}");
}

#[test]
fn text_is_located_after_calls_that_hold_the_closing_tag() {
    let text = format!("ok {}\n ok", with("path", "</tool_call> ok"));
    let mut parser = parser();
    let mut cursor = parser.cursor();
    let mut events = parser.push(&text);
    events.extend(parser.finish());
    let at: Vec<_> = events.iter().filter_map(|e| cursor.locate(&text, e)).collect();
    assert_eq!(at, [0..2, text.len() - 2..text.len()]);
}

/// Random pieces under the constraint, closed by its completion: whatever
/// was written, the calls name known functions with valid arguments.
#[test]
fn random_replies_make_valid_calls() {
    let pieces: Vec<Vec<u8>> = [
        "<",
        ">",
        "\n",
        "</parameter>",
        "\n</parameter>\n",
        "</",
        "function>",
        "parameter=",
        "=",
        "path",
        "note",
        "any",
        "tags",
        "line",
        "mode",
        "all",
        "v",
        "a",
        "bee",
        "fast",
        "\"",
        "{",
        "}",
        "[",
        "]",
        ":",
        ",",
        "k",
        "1",
        "33",
        "true",
        "null",
        " ",
        "x",
        "\\",
        "é",
        "<tool_call>",
        "</tool_call>",
        "<parameter=",
        "\n</parameter>\n<parameter=",
        "\n</parameter>\n</function>",
        "<parameter=path>\n",
        "<parameter=zz>\n",
        "<parameter name=\"zz\">",
        "</function>",
        "<function=edit>",
        "<function=kinds>",
        "<function=set>",
        "\t",
    ]
    .iter()
    .map(|p| p.as_bytes().to_vec())
    .chain([vec![0xC3], vec![0xA9], vec![0xF0], vec![0x9F]])
    .collect();
    let (mut calls, mut names) = (0, std::collections::BTreeMap::new());
    for seed in 0..400 {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut c = constraint(ToolChoice::Required);
        let mut text = Vec::new();
        for _ in 0..rng.gen_range(0..160) {
            let open: Vec<&Vec<u8>> = pieces.iter().filter(|p| c.allows(p)).collect();
            let Some(piece) = open.get(rng.gen_range(0..open.len().max(1))) else {
                assert!(c.can_end() || c.completion().is_some(), "stuck after {:?}", String::from_utf8_lossy(&text));
                break;
            };
            c.advance(piece);
            text.extend_from_slice(piece);
            let rest = c.completion().unwrap_or_else(|| panic!("no way on from {:?}", String::from_utf8_lossy(&text)));
            assert!(c.allows(&rest), "{:?} then {:?}", String::from_utf8_lossy(&text), String::from_utf8_lossy(&rest));
        }
        let rest = c.completion().unwrap();
        c.advance(&rest);
        assert!(c.can_end());
        text.extend(rest);
        let text = String::from_utf8(text).unwrap();
        let reply = ParsedReply::parse(parser(), &text);
        assert!(!reply.calls.is_empty() && reply.content.is_empty(), "{text:?}");
        for (_, name, args) in &reply.calls {
            assert!(valid(name, args), "{name} {args} from {text:?}");
            *names.entry(name.clone()).or_insert(0) += 1;
            calls += 1;
        }
    }
    assert!(calls >= 400 && names.len() == 4, "{names:?}");
}

#[test]
fn required_and_named_calls_are_opened_in_the_prompt() {
    assert_eq!(spec(ToolChoice::Required).prefill(), "<tool_call>\n");
    let named = spec(ToolChoice::Function("edit".into()));
    assert_eq!(named.prefill(), "<tool_call>\n<function=edit>\n");
    let prefill = named.prefill();
    let mut c = ReplyConstraint::new(named);
    c.advance(prefill.as_bytes());
    assert!(c.allows(b"<parameter=path>\n") && !c.allows(b"</function>"));
    let rest = String::from_utf8(c.completion().unwrap()).unwrap();
    let reply = ParsedReply::parse(parser(), &format!("{prefill}{rest}"));
    assert_eq!(reply.calls[0].2, r#"{"line": 3, "mode": "é", "path": ""}"#);
}

#[test]
fn what_the_format_cannot_spell_is_refused() {
    let refused = |name: &str, parameters: Value| XmlCalls::new([(name, &parameters)], &[]).unwrap_err().to_string();
    let object = |properties: Value| json!({ "type": "object", "properties": properties });
    assert!(refused("a>b", object(json!({}))).contains("cannot be written"));
    assert!(refused("f", object(json!({ "a\nb": {} }))).contains("cannot be written"));
    // Strings that the schema names must be read back whole.
    let named = |values: &[&str], other: Value| json!({ "properties": { "a": { "enum": values }, "b": other } });
    let ended = "x\n</parameter>\n \n";
    let cut = ["</function>", "</functions>", "<parameter=b>", "<parameter=c>"].map(|tag| format!("{ended}{tag}"));
    let nested = ["</function>", "<parameter=b>"].map(|tag| format!("<parameter=a>{ended}{tag}"));
    for value in cut.iter().chain(&nested) {
        let before = &value[..value.find("\n<").unwrap()];
        assert!(refused("f", named(&[before, value], json!({}))).contains("another tag"), "{value:?}");
    }
    for value in ["\n</parameter><parameter=b>", "\n</parameter>\n"] {
        assert!(refused("f", named(&["", value], json!({}))).contains("another tag"), "{value:?}");
    }
    // What cannot be taken for the end of the value is no trouble: what
    // stands before the tag is no value, or the value opened it.
    let whole = [format!("<parameter=a>{ended}<parameter=c>"), format!("<parameter=a>{ended}<parameter=a>")];
    let whole = whole.iter().map(|value| vec![value.as_str(), &value[..value.find("\n<").unwrap()]]);
    for values in whole.chain(cut.iter().chain(&nested).map(|value| vec![value.as_str()])) {
        for required in [json!(["a"]), json!(["a", "b"])] {
            let mut schema = named(&values, json!({ "type": "string" }));
            schema["required"] = required;
            let given = arguments(&schema, &[("a", values[0]), ("b", "")]).unwrap();
            assert_eq!(serde_json::from_str::<Value>(&given).unwrap(), json!({ "a": values[0], "b": "" }));
        }
    }
    assert!(refused("f", json!({ "type": "string" })).contains("must be an object"));
}

#[test]
fn stop_strings_in_the_text_of_every_call_are_refused() {
    let new = |stop: &str| {
        let parameters = edit_schema();
        XmlCalls::new([("edit", &parameters)], &["<|im_end|>".into(), stop.into()]).map(drop).map_err(|e| e.to_string())
    };
    for stop in ["\n", "<", "</function>", "=edit>\n<", "</parameter>\n<parameter=line>", "path", "</parameter>\n</"] {
        assert!(new(stop).unwrap_err().contains(&format!("the stop string {stop:?} is part of")), "{stop:?}");
    }
    for stop in ["", "\n\n", "Observation:", "<tool_call>", "</tool_call>", "0"] {
        assert_eq!(new(stop), Ok(()), "{stop:?}");
    }
}

/// A constraint on calls of `f` with these parameters, after `<tool_call>`
/// and the function's tag.
fn in_call(parameters: Value) -> (ReplyConstraint, ReplySpec) {
    let tool = Tool { name: "f".into(), parameters, rendered: String::new() };
    let choice = ToolChoice::Function("f".into());
    let spec = ReplySpec::new(&[tool], &choice, false, &ResponseFormat::Text, CallFormat::QwenXml, false, vec![]).unwrap().unwrap();
    let mut c = ReplyConstraint::new(spec.clone());
    c.advance(spec.prefill().as_bytes());
    (c, spec)
}

/// The arguments of a call of `f` with `args`, if it is allowed.
fn arguments(parameters: &Value, args: &[(&str, &str)]) -> Option<String> {
    let (_, spec) = in_call(parameters.clone());
    let text = call("f", args);
    let allowed = ReplyConstraint::new(spec.clone()).allows(text.as_bytes());
    let parser = ReplyParser::new(ReasoningSplitter::new(false), true).reading(spec.calls.as_ref());
    allowed.then(|| ParsedReply::parse(parser, &text).calls[0].2.clone())
}

/// The shortest value of the kind that is followed may be read otherwise by
/// another kind, which then goes before it.
#[test]
fn completions_follow_the_kinds_their_values_leave() {
    let kind = |properties: Value| {
        let required: Vec<&String> = properties.as_object().unwrap().keys().collect();
        json!({ "type": "object", "required": required, "properties": properties, "additionalProperties": false })
    };
    let schema = json!({ "anyOf": [
        kind(json!({ "v": { "enum": ["1"] }, "z": { "type": "string" } })),
        kind(json!({ "v": { "type": "integer" }, "bee": { "enum": ["22"] } })),
        kind(json!({ "v": { "enum": [1, "x"] }, "bee": { "type": "integer" }, "zz": { "type": "string" } })),
    ] });
    let (c, spec) = in_call(schema);
    let rest = c.completion().unwrap();
    assert!(c.allows(&rest));
    let text = format!("{}{}", spec.prefill(), String::from_utf8(rest).unwrap());
    let parser = ReplyParser::new(ReasoningSplitter::new(false), true).reading(spec.calls.as_ref());
    assert_eq!(ParsedReply::parse(parser, &text).calls[0].2, r#"{"v": 1, "bee": 22, "zz": ""}"#);
}

/// Written out for every kind and parameter, one completion took a minute.
#[test]
fn completions_of_many_kinds_and_parameters_are_quick() {
    let name = |i: usize| format!("p{i}");
    let properties: serde_json::Map<String, Value> = (0..300).map(|i| (name(i), json!({ "type": "integer" }))).collect();
    let required: Vec<String> = (0..200).map(name).collect();
    let kinds: Vec<Value> = (200..300).map(|i| json!({ "required": [name(i)] })).collect();
    let started = std::time::Instant::now();
    let (mut c, _) = in_call(json!({ "type": "object", "properties": properties, "required": required, "anyOf": kinds }));
    let rest = c.completion().unwrap();
    assert!(c.allows(&rest));
    let mut left = rest.len();
    for piece in rest.chunks(16) {
        c.advance(piece);
        let rest = c.completion().unwrap();
        assert!(rest.len() < left);
        left = rest.len();
    }
    assert!(c.can_end());
    // Far more than it takes, even unoptimised.
    assert!(started.elapsed().as_secs() < 30, "{:?}", started.elapsed());
}
