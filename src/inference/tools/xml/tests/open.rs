//! Functions that take parameters which their schemas do not declare.

use super::*;

/// As JSON Schema and the Hermes grammar have it, whichever way the schema
/// says nothing of the parameters.
#[test]
fn schemas_that_declare_nothing_take_anything() {
    let given = [("age", "31"), ("name", "Ann"), ("tags", "[1, \"a\"]")];
    let want = r#"{"age": 31, "name": "Ann", "tags": [1, "a"]}"#;
    let bare = json!({ "type": "object" });
    for schema in [
        bare.clone(),
        json!({ "type": "object", "properties": {} }),
        json!({}),
        json!(true),
        json!({ "type": "object", "minProperties": 1 }),
    ] {
        assert_eq!(arguments(&schema, &given).as_deref(), Some(want), "{schema}");
        assert_eq!(arguments(&schema, &[]).as_deref(), Some("{}"), "{schema}");
        let (c, _) = in_call(schema);
        assert_eq!(c.completion().unwrap(), b"</function>\n</tool_call>");
    }
    let closed = json!({ "type": "object", "additionalProperties": false });
    assert_eq!(arguments(&closed, &[]).as_deref(), Some("{}"));
    assert_eq!(arguments(&closed, &given), None);
    // Names that are only required do not close a schema.
    for schema in
        [json!({ "type": "object", "required": ["name"] }), json!({ "anyOf": [{ "required": ["name"] }, { "required": ["id"] }] })]
    {
        assert_eq!(arguments(&schema, &given).as_deref(), Some(want), "{schema}");
        assert_eq!(arguments(&schema, &given[..1]), None, "{schema}");
    }
    // Neither do declared ones.
    let kinds = |other: &Value| json!({ "anyOf": [{ "type": "object", "properties": { "name": { "type": "string" } } }, other] });
    assert_eq!(arguments(&kinds(&closed), &given).as_deref(), Some(want));
    assert_eq!(arguments(&kinds(&bare), &given).as_deref(), Some(want));
}

#[test]
fn maps_take_parameters_by_any_name() {
    let map = json!({ "type": "object", "additionalProperties": { "type": "string" } });
    let given = arguments(&map, &[("a", "1"), ("é \"b\"", "x")]);
    assert_eq!(given.as_deref(), Some(r#"{"a": "1", "é \"b\"": "x"}"#));
    assert_eq!(arguments(&map, &[("", "1")]), None, "no name");
    let mixed = map_schema();
    assert_eq!(arguments(&mixed, &[("v", "1"), ("w", "1")]).as_deref(), Some(r#"{"v": "1", "w": 1}"#));
    assert_eq!(arguments(&mixed, &[("w", "x")]), None);
    assert_eq!(arguments(&mixed, &[("w", "1"), ("w", "2")]), None, "given twice");
    // A name is completed to a new one, from inside a character too.
    let (mut c, _) = in_call(mixed);
    for (piece, rest) in [("<parameter=v", "_>\n0\n</parameter>"), ("_>\n5\n</parameter>\n<parameter=v_", "_>\n0\n</parameter>")] {
        assert!(c.allows(piece.as_bytes()));
        c.advance(piece.as_bytes());
        let text = String::from_utf8(c.completion().unwrap()).unwrap();
        assert!(piece.ends_with("=v") && text.starts_with(">\n\n</parameter>") || text.starts_with(rest), "{piece:?} {text:?}");
        assert!(c.allows(text.as_bytes()));
    }
    assert!(c.allows(&[0xC3]) && !c.allows(&[0xA9]));
    c.advance(&[0xC3]);
    assert!(c.allows(&c.completion().unwrap()));
}

/// A parameter that no value satisfies is declared all the same.
#[test]
fn parameters_without_a_value_cannot_be_given() {
    let string = json!({ "type": "string" });
    for never in [json!(false), json!({ "enum": [] }), json!({ "type": "string", "minLength": 2, "maxLength": 1 })] {
        let one = json!({ "type": "object", "properties": { "a": string, "old": never, "o<d": never } });
        assert_eq!(arguments(&one, &[("old", "5")]), None, "{never}");
        assert_eq!(arguments(&one, &[("a", "5"), ("older", "5")]).as_deref(), Some(r#"{"a": "5", "older": 5}"#));
        let (mut c, _) = in_call(one.clone());
        c.advance(b"<parameter=old");
        assert!(c.completion().unwrap().starts_with(b"_>\n"));
        // Its name is no text of a call, so a stop string may be part of it.
        assert!(XmlCalls::new([("f", &one)], &["old".into()]).is_ok());
        // Where another kind of arguments takes it, that one is meant.
        let kinds = |other: Value| json!({ "anyOf": [one, { "type": "object", "properties": other, "required": ["b"] }] });
        let given = [("old", "5"), ("b", "1")];
        assert_eq!(arguments(&kinds(json!({ "b": string })), &given).as_deref(), Some(r#"{"old": 5, "b": "1"}"#));
        assert_eq!(arguments(&kinds(json!({ "b": string, "old": string })), &given).as_deref(), Some(r#"{"old": "5", "b": "1"}"#));
        assert_eq!(arguments(&kinds(json!({ "b": string })), &given[..1]), None);
    }
}

#[test]
fn open_kinds_take_what_other_kinds_declare() {
    let a = json!({ "type": "object", "properties": { "a": { "type": "string" } } });
    let b = json!({ "type": "object", "properties": { "b": { "type": "integer" } }, "required": ["b"] });
    let both = [("b", "2"), ("a", "1")];
    assert_eq!(arguments(&json!({ "anyOf": [a, b] }), &both).as_deref(), Some(r#"{"b": 2, "a": "1"}"#));
    let closed = |mut schema: Value| {
        schema["additionalProperties"] = json!(false);
        schema
    };
    assert_eq!(arguments(&json!({ "anyOf": [closed(a), closed(b)] }), &both), None);
}

/// Every tool of a request with a thousand can be called, and looking for the
/// shortest call among them, as every token does, takes no long time.
#[test]
fn every_tool_of_many_can_be_called() {
    let schemas = [
        json!({ "type": "object", "properties": { "q": { "type": "string", "minLength": 1 } }, "required": ["q"] }),
        json!({ "type": "object", "properties": { "n": { "type": "integer" } } }),
    ];
    // Names with common beginnings, some of them the beginning of others.
    let name = |i: usize| format!("get_{}{i}", ["", "user_", "é"][i % 3]);
    let tools: Vec<Tool> = (0..1000).map(|i| Tool { name: name(i), parameters: schemas[i % 2].clone(), rendered: String::new() }).collect();
    let spec = ReplySpec::new(&tools, &ToolChoice::Auto, true, &ResponseFormat::Text, CallFormat::QwenXml, false, vec![]);
    let spec = spec.unwrap().unwrap();
    let parser = ReplyParser::new(ReasoningSplitter::new(false), true).reading(spec.calls.as_ref());
    let c = ReplyConstraint::new(spec);
    for i in 0..tools.len() {
        let (q, n) = (call(&name(i), &[("q", "x")]), call(&name(i), &[("n", "5")]));
        let (right, other) = if i % 2 == 0 { (q, n) } else { (n, q.replace("=q>", "=n>")) };
        assert!(c.allows(right.as_bytes()) && !c.allows(other.as_bytes()), "{right}");
        let reply = ParsedReply::parse(parser.clone(), &right);
        assert_eq!((reply.calls.len(), &reply.calls[0].1), (1, &name(i)));
    }
    assert!(!c.allows(call("get_1000", &[]).as_bytes()));
    let mut c = c;
    c.fill_with(b'a');
    // Not the shortest name, but the shortest call.
    let started = std::time::Instant::now();
    for (i, piece) in ["<tool_call>", "\n", "<function", "=", "get", "_", "user"].iter().enumerate() {
        c.advance(piece.as_bytes());
        let rest = String::from_utf8(c.completion().unwrap()).unwrap();
        assert!(c.allows(rest.as_bytes()));
        assert!(i == 6 || rest.ends_with("3>\n</function>\n</tool_call>"), "{rest:?}");
    }
    assert!(started.elapsed().as_secs() < 3, "{:?}", started.elapsed());
    c.advance(b"_4>\n<parameter=q>\n");
    assert_eq!(c.completion().unwrap(), b"a\n</parameter>\n</function>\n</tool_call>");
}
