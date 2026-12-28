//! Where a value ends: strings may hold the tags of calls.

use super::*;

const CONFIG: &str = "<config>\n<parameter=a>\n1\n</parameter>\n</config>";

fn write_file() -> Value {
    let string = json!({ "type": "string" });
    json!({ "type": "object", "properties": { "path": string, "content": string, "mode": string }, "required": ["path", "content"] })
}

/// The text of a call of `f`, with the arguments it must be read as.
fn check(schema: &Value, args: &[(&str, &str)], want: Value) {
    let given = arguments(schema, args).unwrap_or_else(|| panic!("not allowed: {args:?}"));
    assert_eq!(serde_json::from_str::<Value>(&given).unwrap(), want, "{args:?}");
}

#[test]
fn strings_hold_closing_tags_that_do_not_end_them() {
    let schema = write_file();
    let two = CONFIG.replace("</config>", "<parameter=b>\n2\n</parameter>\n</config>");
    let inside = [
        CONFIG,
        // Not a parameter of the function, and ones that were given.
        &two,
        &two.replace("=b>", "=path>"),
        &two.replace("=b>", "=content>"),
        &two.replace("=a>", " name=\"a\" >").replace("=b>", "\nname=\"b\">"),
        "<parameter=a><parameter>\n</parameter>\n</parameter>\n</functions>",
        "a\n</parameter>\nb\n</parameter>.\n</function>",
        "a\n</parameter> b <parameter=c>",
        "<parameter=a>\n</parameters></parameter>\n<parameters/><parameter/><parameter name=\"a\"/>",
        "<parameter  name=\"a\"></parameters>\n</parameter>\n<b>",
        // More whitespace than a call may have there.
        "a\n</parameter>\n\n\n\n\n\n\n\n\n</function>",
    ];
    for text in inside {
        check(&schema, &[("path", "p"), ("content", text)], json!({ "path": "p", "content": text }));
        check(&schema, &[("path", "p"), ("content", text), ("mode", "m")], json!({ "path": "p", "content": text, "mode": "m" }));
    }
    // The end of the call is none while a required parameter is owed.
    let text = format!("<tool_call>\n<function=f>\n{}</function>\n</tool_call>", "<parameter=a>\n1\n</parameter>\n");
    check(&schema, &[("content", &text), ("path", "p")], json!({ "content": text, "path": "p" }));
    // A maximum length leaves no room for it.
    let short = json!({ "type": "object", "properties": { "a": { "type": "string", "maxLength": 24 } } });
    assert_eq!(arguments(&short, &[("a", "<parameter>\n</parameter>")]).as_deref(), Some(r#"{"a": "<parameter>\n</parameter>"}"#));
    assert_eq!(arguments(&short, &[("a", "<parameter>x\n</parameter>")]), None);
}

/// What looks like the end is the end: nothing tells such a string apart.
#[test]
fn values_end_where_the_call_can_go_on() {
    let schema = write_file();
    let read = |text: &str| {
        let (mut c, spec) = in_call(schema.clone());
        let parser = ReplyParser::new(ReasoningSplitter::new(false), true).reading(spec.calls.as_ref());
        assert!(c.allows(text.as_bytes()), "{text:?}");
        c.advance(text.as_bytes());
        let reply = ParsedReply::parse(parser, &format!("{}{text}", spec.prefill()));
        (c.can_end(), serde_json::from_str::<Value>(&reply.calls[0].2).ok())
    };
    let end = "</function>\n</tool_call>";
    for gap in ["", "\n", " \n\n\t"] {
        let text = format!("<parameter=path>\np\n</parameter>{gap}<parameter=content>\nc\n</parameter>{gap}{end}");
        assert_eq!(read(&text), (true, Some(json!({ "path": "p", "content": "c" }))), "{gap:?}");
    }
    let text = format!("<parameter=path>\np\n</parameter>\n<parameter=content>\nc\n</parameter>\n<parameter=mode>\nm\n</parameter>{end}");
    assert_eq!(read(&text), (true, Some(json!({ "path": "p", "content": "c", "mode": "m" }))));
}

/// After a closing tag that the value did not open, a tag that may not come
/// next is a mistake of the model. Taken as text, it and all that follows
/// would become part of the string.
#[test]
fn mistakes_after_a_value_are_not_part_of_it() {
    let closed = |mut schema: Value| {
        schema["additionalProperties"] = json!(false);
        schema
    };
    let after = |schema: Value, text: &str| {
        let (mut c, _) = in_call(schema);
        let text = format!("{text}\n</parameter>\n");
        assert!(c.allows(text.as_bytes()));
        c.advance(text.as_bytes());
        c
    };
    // A required parameter is missing: its tag is all there is.
    let owed = after(write_file(), "<parameter=content>\nc");
    for tag in ["</", "</function>", "</parameter>", "<tool_call>", "<b>", "\n </"] {
        assert!(!owed.allows(tag.as_bytes()), "{tag:?}");
    }
    assert!(owed.allows(b"<parameter=path>\n") && owed.allows(b"<parameter=mode>\n"));
    assert_eq!(owed.completion().unwrap(), b"<parameter=path>\n\n</parameter>\n</function>\n</tool_call>");
    // A parameter that a closed schema does not have, and one given already.
    let city = json!({ "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] });
    let given = after(closed(city.clone()), "<parameter=city>\nParis");
    for tag in ["<p", "<parameter=unit>", "<parameter=city>", "</parameter>", "</functions"] {
        assert!(!given.allows(tag.as_bytes()), "{tag:?}");
    }
    assert!(given.allows(b"</function>\n</tool_call>"));
    let mode = after(closed(write_file()), "<parameter=path>\np");
    assert!(mode.allows(b"<parameter=mode>") && !mode.allows(b"<parameter=mood>"));
    // A string that is too short cannot end, nor take in what follows.
    let titled = json!({ "type": "object", "properties": { "title": { "type": "string", "minLength": 3 } } });
    let (mut c, _) = in_call(titled.clone());
    c.advance(b"<parameter=title>\nab");
    assert!(c.allows(b"\n</parameter") && !c.allows(b"\n</parameter>") && c.allows(b"c\n</parameter>"));
    check(&titled, &[("title", "<parameter>\n</parameter>")], json!({ "title": "<parameter>\n</parameter>" }));
    // An open schema takes the other parameter.
    let unit = [("city", "Paris"), ("unit", "fahrenheit")];
    check(&city, &unit, json!({ "city": "Paris", "unit": "fahrenheit" }));
    assert!(!after(city, "<parameter=city>\nParis").allows(b"<parameter=city>"));
}

/// Text that one kind of arguments reads as JSON and another as a string is
/// the one with which the call can go on.
#[test]
fn values_are_strings_where_the_call_cannot_go_on_with_json() {
    let string = json!({ "type": "string" });
    let kinds = |more: Value| {
        let mut kinds = [
            json!({ "type": "object", "properties": { "id": { "type": "integer" }, "x": string }, "required": ["id", "x"] }),
            json!({ "type": "object", "properties": { "id": string, "name": string }, "required": ["id", "name"] }),
        ];
        kinds.iter_mut().for_each(|kind| kind.as_object_mut().unwrap().extend(more.as_object().unwrap().clone()));
        json!({ "anyOf": kinds })
    };
    let closed = kinds(json!({ "additionalProperties": false }));
    for schema in [&closed, &kinds(json!({}))] {
        check(schema, &[("name", "bob"), ("id", "12")], json!({ "name": "bob", "id": "12" }));
        check(schema, &[("name", "bob"), ("id", "k")], json!({ "name": "bob", "id": "k" }));
        check(schema, &[("id", "12"), ("x", "bob")], json!({ "id": 12, "x": "bob" }));
    }
    check(&closed, &[("id", "12"), ("name", "bob")], json!({ "id": "12", "name": "bob" }));
    let (mut c, _) = in_call(closed);
    c.advance(b"<parameter=id>\n12\n</parameter>\n<parameter=n");
    assert_eq!(c.completion().unwrap(), b"ame>\n\n</parameter>\n</function>\n</tool_call>");
}

/// A value that was JSON up to the tag is a string if it goes on after it.
#[test]
fn json_that_goes_on_after_the_tag_is_a_string() {
    let schema = json!({ "type": "object", "properties": { "v": { "type": ["integer", "string"] }, "n": { "type": "integer" } } });
    check(&schema, &[("v", "12")], json!({ "v": 12 }));
    check(&schema, &[("v", "12\n</parameter>\n12")], json!({ "v": "12\n</parameter>\n12" }));
    check(&schema, &[("v", "12"), ("n", "3")], json!({ "v": 12, "n": 3 }));
    assert_eq!(arguments(&schema, &[("n", "12\n</parameter>\n12")]), None);
}

/// Streamed text is held back as long as it may belong to the end of the
/// value, and no longer.
#[test]
fn streaming_holds_back_what_may_be_the_end() {
    let (_, spec) = in_call(write_file());
    let args = [("path", "p"), ("content", CONFIG), ("mode", "<parameter=b>\n</parameter>\n\n</func")];
    let text = call("f", &args);
    let mut parser = ReplyParser::new(ReasoningSplitter::new(false), true).reading(spec.calls.as_ref());
    let mut so_far = String::new();
    let mut seen = Vec::new();
    for c in text.chars() {
        for event in parser.push(&c.to_string()) {
            if let ReplyEvent::CallArguments { text, .. } = event {
                so_far.push_str(&text);
            }
        }
        seen.push(so_far.clone());
    }
    let want = json!({ "path": "p", "content": CONFIG, "mode": args[2].1 });
    assert_eq!(serde_json::from_str::<Value>(&so_far).unwrap(), want);
    // Nothing was passed on that had to be taken back.
    assert!(seen.iter().all(|s| so_far.starts_with(s.as_str())));
    let after = |piece: &str| seen[text.find(piece).unwrap() + piece.len() - 1].as_str();
    assert!(after("1\n</parameter>\n</").ends_with("\\n1"), "{}", after("1\n</parameter>\n</"));
    assert!(after("1\n</parameter>\n</c").ends_with("1\\n</parameter>\\n</c"));
}

/// The completion from anywhere in such a text makes a valid call of it.
#[test]
fn completions_from_inside_what_may_be_the_end() {
    let schemas = [
        write_file(),
        json!({ "type": "object" }),
        json!({ "type": "object", "properties": {
            "content": { "enum": [CONFIG, "<parameter=c>\n</parameter>\n<parameter=content>"] },
            "path": { "type": "string", "minLength": 40 },
        }, "required": ["path", "content"] }),
    ];
    for schema in schemas {
        for args in [[("path", CONFIG), ("content", CONFIG)], [("content", CONFIG), ("path", CONFIG)]] {
            let (mut c, spec) = in_call(schema.clone());
            let call = call("f", &args);
            let mut text = spec.prefill();
            for &b in &call.as_bytes()[text.len()..] {
                assert!(c.allows(&[b]), "{text:?}");
                c.advance(&[b]);
                text.push(char::from(b));
                let rest = c.completion().unwrap();
                assert!(c.allows(&rest), "{text:?} then {:?}", String::from_utf8_lossy(&rest));
                let parser = ReplyParser::new(ReasoningSplitter::new(false), true).reading(spec.calls.as_ref());
                let reply = ParsedReply::parse(parser, &format!("{text}{}", String::from_utf8(rest).unwrap()));
                let mut m = JsonMachine::new(Arc::new(Schema::compile(&schema).unwrap()));
                assert!(m.feed(reply.calls[0].2.as_bytes()) && m.is_complete(), "{text:?}: {:?}", reply.calls);
            }
            assert!(c.can_end());
        }
    }
}

/// The room for the end of a reply is planned by its completion: that does
/// not grow while it is written, whichever tags its values hold.
#[test]
fn completions_do_not_grow_while_they_are_followed() {
    let string = json!({ "type": "string" });
    let schema = json!({ "anyOf": [
        { "type": "object", "additionalProperties": string, "required": ["a", "v"], "properties": {
            "a": { "type": "object", "properties": { "k": string, "l": string }, "required": ["k", "l"] }, "v": { "enum": [8, null] },
        } },
        { "type": "object", "additionalProperties": false, "required": ["path"], "properties": { "path": { "const": "a\n</parameter>\nb" } } },
    ] });
    let (mut c, _) = in_call(schema);
    let rest = c.completion().unwrap();
    for (at, b) in rest.iter().enumerate() {
        c.advance(&[*b]);
        assert_eq!(c.completion().unwrap(), &rest[at + 1..]);
    }
    assert!(c.can_end());
}

/// Text after a call would be made up: only another call may follow.
#[test]
fn only_calls_follow_a_call() {
    let now = call("now", &[]);
    for text in ["", "\n", "\n\n<tool_call>\n<function=now>\n</function>\n</tool_call>\n"] {
        assert!(accepts(&format!("Well.\n{now}{text}")), "{text:?}");
    }
    let mut c = constraint(ToolChoice::Auto);
    c.advance(now.as_bytes());
    for text in ["<think>", "\n<think>", "\nIt is noon.", "</tool_call>", "\n<tool_response>"] {
        assert!(!c.allows(text.as_bytes()), "{text:?}");
    }
}
