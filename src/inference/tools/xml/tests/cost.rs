//! What it takes to work out how the kinds of arguments read values.

use std::time::Instant;

use super::super::texts::Texts;
use super::super::value::Reading;
use super::*;

/// 128 kinds of arguments, all of whose parameters are required.
fn kinds(properties: impl Fn(usize) -> Value) -> Value {
    let kind = |i: usize| {
        let properties = properties(i);
        let required: Vec<&String> = properties.as_object().unwrap().keys().collect();
        json!({ "type": "object", "required": required, "properties": properties })
    };
    json!({ "anyOf": (0..128).map(kind).collect::<Vec<_>>() })
}

fn calls(parameters: &Value) -> Result<Arc<XmlCalls>> {
    XmlCalls::new([("f", parameters)], &[]).map(Arc::new)
}

/// Every kind used to read the shortest value of every other one: three
/// minutes for one parameter, optimised.
#[test]
fn long_strings_of_many_kinds_are_not_read_by_each_other() {
    let started = Instant::now();
    let mut long = calls(&kinds(|i| json!({ "a": { "type": "string", "minLength": 60_000 + i } }))).unwrap();
    XmlCalls::fill_with(&mut long, b'x');
    let rest = XmlMachine::new(long).completion();
    assert_eq!(rest.iter().filter(|&&b| b == b'x').count(), 60_000);
    assert!(started.elapsed().as_secs() < 20, "{:?}", started.elapsed());
}

/// Where it does matter how they are read, that has a limit.
#[test]
fn strings_that_other_kinds_may_read_as_json_are_read_within_a_limit() {
    let started = Instant::now();
    let too_much = |schema: &Value| calls(schema).unwrap_err().to_string().contains("too complex");
    let id = |i: usize| if i < 64 { json!({ "const": i.to_string() }) } else { json!({ "type": "integer", "maximum": 999 + i }) };
    // It matters for short ones, which take little.
    let mut few = calls(&kinds(|i| json!({ "id": id(i), "a": { "type": "string", "minLength": i % 9 } }))).unwrap();
    XmlCalls::fill_with(&mut few, b'x');
    assert!(too_much(&kinds(|i| json!({ "id": id(i), "a": { "type": "string", "minLength": 60_000 + i } }))));
    let list = format!("[{}1]", "1,".repeat(20_000));
    assert!(too_much(&kinds(|i| if i == 0 {
        json!({ "a": { "const": list } })
    } else {
        json!({ "a": { "type": "array", "maxItems": 60_000 } })
    })));
    // So do strings that hold a closing tag.
    let tagged = format!("{}\n</parameter>\n", "x".repeat(60_000));
    assert!(too_much(&kinds(|i| if i == 0 { json!({ "a": { "const": tagged } }) } else { json!({ "a": { "type": "string" } }) })));
    assert!(started.elapsed().as_secs() < 40, "{:?}", started.elapsed());
}

/// How the rest of a value is written is asked for at every token.
#[test]
fn completions_of_long_strings_of_many_kinds_are_quick() {
    let started = Instant::now();
    // The first kinds need the longest strings, and less besides.
    let text = |n: usize| json!({ "type": "string", "minLength": n });
    for step in [0, 1] {
        let (mut c, _) = in_call(kinds(|i| json!({ "a": text(60_000 - i * step), "b": text(2 * i * step) })));
        c.advance(b"<parameter=a>\n");
        for _ in 0..20 {
            c.advance(b"x");
            let rest = c.completion().unwrap();
            assert!(rest.len() > 59_000 && rest.ends_with(b"</tool_call>"));
        }
        let rest = c.completion().unwrap();
        c.advance(&rest);
        assert!(c.can_end());
    }
    assert!(started.elapsed().as_secs() < 40, "{:?}", started.elapsed());
}

/// [`kinds`] with lists, the items of which fit any of so many schemas.
fn lists(ways: usize, properties: impl Fn(usize, &Value) -> Value) -> Value {
    let mut schema = kinds(|i| properties(i, &json!({ "$ref": "#/$defs/item" })));
    let item: Vec<Value> = (0..ways).map(|i| json!({ "type": "integer", "maximum": 1000 + i })).collect();
    schema["$defs"] = json!({ "item": { "anyOf": item } });
    schema
}

/// The rest of a long list used to be read again by every other kind: four
/// seconds for each completion, optimised.
#[test]
fn completions_of_long_lists_of_many_kinds_are_quick() {
    let list = |least: usize, item: &Value| json!({ "type": "array", "minItems": least, "items": item });
    let text = |i: usize| json!({ "type": "string", "minLength": 10 * i });
    let plain = lists(100, |i, item| json!({ "a": list(1000 - i, item), "b": text(i) }));
    // Here it matters which kinds read it.
    let id = |i: usize| if i % 2 == 0 { json!({ "const": i.to_string() }) } else { json!({ "type": "integer", "maximum": 999 + i }) };
    let contested = lists(20, |i, item| {
        let a = json!({ "type": "object", "properties": { "l": list(15_000 - i, item) } });
        json!({ "a": a, "b": text(i), "id": id(i) })
    });
    let started = Instant::now();
    for (schema, start) in [(plain, "["), (contested, "{\"l\":[")] {
        let (mut c, _) = in_call(schema);
        c.advance(format!("<parameter=a>\n{start}").as_bytes());
        let mut left = usize::MAX;
        for piece in ["0", ",", "0", ",", "0", ","] {
            c.advance(piece.as_bytes());
            let rest = c.completion().unwrap();
            assert!(rest.len() < left && rest.ends_with(b"</tool_call>"));
            left = rest.len();
        }
    }
    assert!(started.elapsed().as_secs() < 20, "{:?}", started.elapsed());
}

/// The tools of an editor or an agent: every kind names an action or a
/// setting of its own, which used to be read by all the others.
#[test]
fn tools_with_many_named_kinds_are_not_too_complex() {
    let value =
        [json!({ "type": "boolean" }), json!({ "enum": ["0", "1", "2"] }), json!({ "type": "integer" }), json!({ "type": "string" })];
    let schema = kinds(|i| {
        let key = format!("workbench.colorCustomizations.option{i}");
        json!({ "key": { "const": key }, "file": { "const": format!("settings/user/{key}.json") }, "value": value[i % 4] })
    });
    let names: Vec<String> = (0..10).map(|i| format!("set{i}")).collect();
    XmlCalls::new(names.iter().map(|name| (name.as_str(), &schema)), &[]).unwrap();
    let setting = |i: usize, value: &str| {
        let key = format!("workbench.colorCustomizations.option{i}");
        let given = arguments(&schema, &[("key", &key), ("file", &format!("settings/user/{key}.json")), ("value", value)])?;
        Some(serde_json::from_str::<Value>(&given).unwrap()["value"].clone())
    };
    assert_eq!([setting(1, "2"), setting(2, "2"), setting(3, "2")], [Some(json!("2")), Some(json!(2)), Some(json!("2"))]);
    assert_eq!([setting(0, "2"), setting(1, "3")], [None, None]);
}

/// Values that schemas name are looked up, with the same result as reading them.
#[test]
fn kinds_read_named_values_as_their_schemas_do() {
    let schemas = [
        json!({ "enum": ["1", "true", " 1", "a\"b\n", "[1]", "\"1\"", ""] }),
        json!({ "enum": [1, true, null, [1], { "a": "\n" }] }),
        json!({ "anyOf": [{ "const": "1" }, { "const": 1 }] }),
        json!({ "type": "string", "minLength": 2, "maxLength": 3 }),
        json!({ "type": ["string", "integer"] }),
        json!({ "type": "array" }),
        json!({}),
    ];
    let mut schema = Schema::any();
    let nodes: Vec<_> = schemas.iter().map(|s| schema.add(&Json::from_value(s), false).unwrap()).collect();
    let schema = Arc::new(schema);
    let work = &mut Work::default();
    let values = Texts::new(&schema, &nodes.iter().enumerate().map(|(k, &node)| (node, 1 << k)).collect(), work).unwrap();
    let far = format!("{}1", " ".repeat(30));
    let texts =
        ["1", " 1", "1 ", &far, "true", "null", "[1]", "[1] ", "\"1\"", "a\"b\n", "", "éé", "x", "{\"a\":\"\\n\"}", "\u{a0}1", "[1"];
    for text in texts {
        let read: Vec<Option<bool>> =
            nodes.iter().map(|&node| Reading::new(&schema, node).whole_within(work, text.as_bytes()).unwrap()).collect();
        let kinds = |json| read.iter().enumerate().filter(|(_, read)| **read == Some(json)).fold(0, |kinds, (k, _)| kinds | 1 << k);
        assert_eq!(values.kinds(text, 0, &schema, work).unwrap(), (kinds(true), kinds(false)), "{text:?}");
    }
}
