//! Recursive and combined schemas: what they accept, that every prefix can
//! be completed, and that their cost is bounded.

use super::*;
use crate::inference::json::Json;

/// The machine of `schema` alone, and of a tool with it as its parameters.
fn both(schema: &Value) -> [(JsonMachine, &'static str, &'static str); 2] {
    let tool = Schema::tool_calls([("f", schema)]).unwrap_or_else(|e| panic!("{e}: {schema}"));
    [(machine(schema), "", ""), (JsonMachine::new(Arc::new(tool)), r#"{"name":"f","arguments":"#, "}")]
}

/// Check that `schema` accepts `texts`, and that from each of their
/// prefixes there is a completion of at most `longest` bytes to a value
/// that it accepts, while the states stay few.
fn check(schema: &Value, texts: &[&str], longest: usize) {
    for (m, open, close) in both(schema) {
        assert!(m.completion().len() <= open.len() + longest + close.len(), "{schema}");
        for text in texts {
            let text = format!("{open}{text}{close}");
            let mut at = m.clone();
            for (n, &b) in text.as_bytes().iter().enumerate() {
                assert!(at.feed(&[b]), "{schema}: {text} at byte {n}");
                assert!(at.states.len() <= MAX_STATES);
                let mut full = text.as_bytes()[..=n].to_vec();
                full.extend(at.completion());
                let full = String::from_utf8(full).unwrap();
                assert!(full.len() <= n + 1 + open.len() + longest + close.len(), "{schema}: {full}");
                serde_json::from_str::<Value>(&full).unwrap_or_else(|e| panic!("{e}: {full}"));
                assert!(complete(&m, &full), "{schema}: {full}");
            }
            assert!(at.is_complete(), "{schema}: {text}");
        }
    }
}

fn accepts(schema: &Value, yes: &[&str], no: &[&str]) {
    for (m, open, close) in both(schema) {
        for (texts, want) in [(yes, true), (no, false)] {
            for text in texts {
                assert_eq!(complete(&m, &format!("{open}{text}{close}")), want, "{schema}: {text}");
            }
        }
    }
}

/// The error of compiling `schema`, the same for tool parameters.
fn refused(schema: &Value) -> String {
    let error = Schema::compile(schema).expect_err(&schema.to_string()).to_string();
    assert_eq!(Schema::tool_calls([("f", schema)]).unwrap_err().to_string(), error);
    error
}

/// `alternatives` in this order and reversed.
fn orders(alternatives: &[Value], wrap: impl Fn(Value) -> Value) -> [Value; 2] {
    let reversed: Vec<Value> = alternatives.iter().rev().cloned().collect();
    [wrap(json!({ "anyOf": alternatives })), wrap(json!({ "anyOf": reversed }))]
}

#[test]
fn self_references_among_alternatives_are_cheap() {
    // Each value start used to try every path of up to 32 references.
    let mut eight = vec![json!({ "$ref": "#" }); 8];
    eight.push(json!({ "type": "null" }));
    for schema in orders(&eight, |s| s) {
        assert_eq!(Schema::compile(&schema).unwrap().nodes.len(), 3, "one node besides the constant ones");
        check(&schema, &["null"], 4);
    }
    for schema in orders(&[json!({ "$ref": "#" }), json!({ "$ref": "#" }), json!({ "type": "string" })], |s| s) {
        check(&schema, &[r#""ab""#], 2);
        accepts(&schema, &[], &["1", "null"]);
    }
    // 2^17 paths to one string.
    let mut defs = serde_json::Map::new();
    for i in 0..17 {
        let next = json!({ "$ref": format!("#/$defs/l{}", i + 1) });
        defs.insert(format!("l{i}"), json!({ "anyOf": [next, next] }));
    }
    defs.insert("l17".into(), json!({ "type": "string" }));
    let chain = json!({ "$defs": defs, "$ref": "#/$defs/l0" });
    assert_eq!(Schema::compile(&chain).unwrap().nodes.len(), 3);
    check(&chain, &[r#""x""#], 2);
}

#[test]
fn ambiguous_alternatives_keep_a_bounded_number_of_states() {
    // Every level could be read in eight ways, all of them different.
    let level: Vec<Value> = (0..8)
        .map(|i| json!({ "type": "object", "properties": { "k": { "$ref": "#" }, (format!("z{i}")): {} }, "additionalProperties": false }))
        .collect();
    let schema = json!({ "anyOf": level });
    check(&schema, &[&(r#"{"k":"#.repeat(6) + "{}" + &"}".repeat(6)), r#"{"k":{"k":{"z7":1}}}"#], 16);
}

#[test]
fn recursive_schemas_complete_with_the_reference_first_or_last() {
    let reference = || json!({ "$ref": "#/$defs/Node" });
    for schema in orders(&[reference(), json!({ "type": "null" })], |next| {
        json!({
            "$defs": { "Node": {
                "type": "object",
                "properties": { "value": { "type": "integer" }, "next": next },
                "required": ["value", "next"],
                "additionalProperties": false,
            } },
            "$ref": "#/$defs/Node",
        })
    }) {
        let list = r#"{"value":1,"next":{"value":2,"next":{"value":3,"next":null}}}"#;
        check(&schema, &[list], 48);
        accepts(&schema, &[], &[r#"{"value":1}"#, r#"{"value":1,"next":{}}"#, r#"{"value":1,"next":3}"#]);
    }
    // One alternative needs itself for ever: only the other one is left.
    let endless = json!({ "type": "object", "properties": { "a": { "$ref": "#/$defs/A" } }, "required": ["a"] });
    for mut schema in orders(&[json!({ "$ref": "#/$defs/A" }), json!({ "type": "object" })], |s| s) {
        schema["$defs"] = json!({ "A": endless });
        check(&schema, &["{}", r#"{"a":{"b":1}}"#], 8);
    }
    // An endless optional property, item or free key can be left out.
    let partly = json!({
        "$defs": { "A": endless },
        "type": "object",
        "properties": { "a": { "$ref": "#/$defs/A" }, "l": { "type": "array", "items": { "$ref": "#/$defs/A" } } },
        "additionalProperties": { "$ref": "#/$defs/A" },
    });
    check(&partly, &[r#"{"l":[]}"#], 8);
    accepts(&partly, &[], &[r#"{"a":{}}"#, r#"{"l":[{}]}"#, r#"{"x":{}}"#]);
}

#[test]
fn schemas_without_a_finite_value_are_refused() {
    let endless = json!({ "type": "object", "properties": { "a": { "$ref": "#" } }, "required": ["a"] });
    for schema in [
        endless,
        json!({ "type": "array", "allOf": [{ "type": "string" }] }),
        json!({ "type": "string", "enum": [1, 2] }),
        json!({ "anyOf": [] }),
        json!(false),
    ] {
        assert!(refused(&schema).contains("no value of at most"), "{schema}");
    }
    assert!(refused(&json!({ "$ref": "#" })).contains("'$ref' leads"));
    assert!(refused(&json!({ "allOf": [{ "$ref": "#" }, { "type": "object" }] })).contains("'allOf' leads"));
    assert!(!refused(&json!({ "$defs": { "N": false }, "anyOf": [{ "$ref": "#/$defs/N" }, { "$ref": "#/$defs/N" }] })).contains("leads"));
    // Where a value is optional, one that cannot exist is left out.
    for never in [json!({ "anyOf": [{ "$ref": "#/$defs/N" }, { "$ref": "#/$defs/N" }] }), json!({ "$ref": "#/$defs/L" })] {
        let schema = json!({
            "$defs": { "N": false, "L": { "$ref": "#/$defs/L" } },
            "type": "object",
            "properties": { "x": never, "l": { "type": "array", "items": never } },
        });
        check(&schema, &["{}", r#"{"l":[]}"#], 8);
        accepts(&schema, &[], &[r#"{"x":null}"#, r#"{"l":[null]}"#]);
    }
    // Through an alternative, a schema may need itself: the others remain.
    let schema = json!({ "anyOf": [{ "allOf": [{ "$ref": "#" }, { "type": "string" }] }, { "type": "null" }] });
    check(&schema, &["null"], 4);
}

#[test]
fn schemas_too_large_to_compile_are_refused() {
    // 2^40 readings: each of 40 members has two alternatives.
    let members: Vec<Value> = (0..40).map(|i| json!({ "anyOf": [{ "type": "string" }, { "type": "null" }], "title": i })).collect();
    assert!(refused(&json!({ "allOf": members })).contains("too complex"));
    let items: Vec<Value> = (0..compile::MAX_NODES).map(|_| json!({ "type": "array", "items": { "type": "null" } })).collect();
    assert!(refused(&json!({ "anyOf": items })).contains("too large"));
    let many = |n: i32| json!({ "anyOf": (0..n).map(|_| json!({ "type": "object" })).collect::<Vec<_>>() });
    assert!(Schema::compile(&many(128)).is_ok());
    assert!(refused(&many(129)).contains("more than 128 alternatives"));
    // Constants are one alternative, however many.
    let constants = json!({ "anyOf": (0..1000).map(|i| json!({ "const": i })).collect::<Vec<_>>() });
    accepts(&constants, &["0", "999"], &["1000"]);
}

#[test]
fn keywords_side_by_side_hold_together() {
    let named = |name: &str| json!({ "properties": { name: { "type": "integer" } }, "required": [name] });
    for schema in orders(&[json!({ "required": ["a"] }), json!({ "required": ["b"] })], |mut s| {
        s["type"] = json!("object");
        s["properties"] = json!({ "a": { "type": "integer" }, "b": { "type": "string" } });
        s["additionalProperties"] = json!(false);
        s
    }) {
        check(&schema, &[r#"{"a":1}"#, r#"{"b":"x","a":1}"#], 10);
        accepts(&schema, &[], &["{}", r#"{"a":1,"x":2}"#, r#"{"a":"1"}"#]);
    }
    // Beside a reference, and in the members of `allOf`.
    let base = json!({ "type": "object", "properties": { "a": { "type": "integer" } }, "required": ["a"] });
    let beside = json!({ "$defs": { "B": base }, "$ref": "#/$defs/B", "additionalProperties": false });
    accepts(&beside, &[r#"{"a":1}"#], &["{}", r#"{"a":1,"x":2}"#]);
    let one = json!({ "allOf": [base], "properties": { "b": { "type": "null" } }, "required": ["b"] });
    accepts(&one, &[r#"{"a":1,"b":null}"#], &[r#"{"a":1}"#, r#"{"a":1,"b":1}"#]);
    let all = json!({ "allOf": [named("a"), named("b"), { "type": ["object", "null"] }] });
    check(&all, &[r#"{"a":1,"b":2}"#], 16);
    // (Without a type, the properties say nothing of `null`.)
    accepts(&all, &["null"], &["1", r#"{"a":1}"#, r#"{"a":1,"b":"2"}"#]);
    // The same property in several members: both of its schemas hold.
    let nested = |inner: Value| json!({ "type": "object", "properties": { "p": inner }, "required": ["p"] });
    let deep = json!({ "allOf": [nested(named("a")), nested(json!({ "properties": { "b": {} }, "additionalProperties": false, "required": ["a"] }))] });
    accepts(&deep, &[r#"{"p":{"a":1}}"#, r#"{"p":{"a":1,"b":[]}}"#], &[r#"{"p":{"b":1}}"#, r#"{"p":{"a":1,"c":1}}"#]);
    let numbers = json!({ "type": "number", "allOf": [{ "type": ["integer", "string"] }] });
    accepts(&numbers, &["12"], &["1.5", r#""1""#]);
    let items = json!({ "allOf": [{ "type": "array", "items": { "type": ["string", "null"] } }, { "items": { "enum": ["a", 1] } }] });
    accepts(&items, &["[]", r#"["a","a"]"#], &["[null]", "[1]", r#"["b"]"#]);
}

#[test]
fn closed_objects_of_ordered_schemas_follow_the_key_order() {
    let schema = r##"{
        "$defs": {"Step": {"type": "object", "properties": {"why": {"type": "string"}, "do": {"type": "string"}, "n": {"type": "integer"}},
                           "required": ["do", "why"], "additionalProperties": false}},
        "type": "object",
        "properties": {"steps": {"type": "array", "items": {"$ref": "#/$defs/Step"}}, "reasoning": {"type": "string"},
                       "open": {"type": "object", "properties": {"z": {}, "a": {}}}, "answer": {"type": "integer"}},
        "required": ["answer", "reasoning", "steps"],
        "additionalProperties": false
    }"##;
    let ordered = JsonMachine::new(Arc::new(Schema::compile_ordered(&Json::parse(schema).unwrap()).unwrap()));
    assert_eq!(String::from_utf8(ordered.completion()).unwrap(), r#"{"steps":[],"reasoning":"","answer":0}"#);
    let steps = r#"[{"why":"w","do":"d"},{"why":"","do":"","n":1}]"#;
    let yes = format!(r#"{{"steps":{steps},"reasoning":"r","open":{{"a":1,"z":2,"b":3}},"answer":4}}"#);
    let swapped = [r#"{"reasoning":"r","steps":[],"answer":4}"#, r#"{"steps":[{"do":"d","why":"w"}],"reasoning":"r","answer":4}"#];
    assert!(complete(&ordered, &yes));
    assert!(swapped.iter().all(|text| !complete(&ordered, text)));
    // Tool parameters may come in any order.
    let free = machine(&serde_json::from_str(schema).unwrap());
    assert!(swapped.iter().all(|text| complete(&free, text)) && complete(&free, &yes));
}

#[test]
fn a_closed_member_forbids_optional_properties_of_the_others() {
    // As written, `b` satisfies the second member but not the first.
    let closed = json!({ "type": "object", "properties": { "a": {} }, "additionalProperties": false });
    let schema = json!({ "allOf": [closed, { "properties": { "b": {} } }] });
    accepts(&schema, &[r#"{"a":1}"#], &[r#"{"b":1}"#]);
    // Required, no object would do: the property is taken to be meant.
    let schema = json!({ "allOf": [closed, { "properties": { "b": {} }, "required": ["b"] }] });
    accepts(&schema, &[r#"{"a":1,"b":1}"#], &["{}", r#"{"b":1,"c":1}"#]);
    // A schema for other keys holds for the properties of other members.
    let schema = json!({ "allOf": [{ "additionalProperties": { "type": "integer" } }, { "properties": { "b": {} } }] });
    accepts(&schema, &[r#"{"b":1,"c":2}"#], &[r#"{"b":"x"}"#, r#"{"c":"x"}"#]);
}

#[test]
fn enums_keep_the_values_that_everything_allows() {
    let schema = json!({ "enum": ["a", "b", 1, null, { "k": 1 }, { "k": "x" }, [1, "y"]], "anyOf": [
        { "type": ["string", "null"], "enum": ["b", "c", null] },
        { "type": "object", "properties": { "k": { "$ref": "#/$defs/s" } } },
        { "items": { "type": "integer" }, "type": "array" },
    ], "$defs": { "s": { "anyOf": [{ "$ref": "#/$defs/s" }, { "type": "string" }] } } });
    accepts(&schema, &[r#""b""#, "null", r#"{"k":"x"}"#], &[r#""a""#, r#""c""#, "1", r#"{"k":1}"#, r#"[1,"y"]"#]);
    let nullable = json!({ "nullable": true, "enum": ["a"], "type": "string" });
    accepts(&nullable, &["null", r#""a""#], &["1"]);
}

#[test]
fn enum_values_are_checked_against_schemas_that_need_each_other() {
    // `B` fails while `A`, which it needs, is still being checked.
    let mut schema = json!({
        "$defs": {
            "A": { "anyOf": [{ "$ref": "#/$defs/B" }, { "type": "string" }] },
            "B": { "anyOf": [{ "$ref": "#/$defs/A" }, { "type": "integer" }] },
        },
        "type": "object",
        "enum": [{ "k": "x" }, { "k": 1 }, { "k": null }],
    });
    for (first, second) in [("A", "B"), ("B", "A")] {
        schema["properties"] =
            json!({ "k": { "allOf": [{ "$ref": format!("#/$defs/{first}") }, { "$ref": format!("#/$defs/{second}") }] } });
        accepts(&schema, &[r#"{"k":"x"}"#, r#"{"k":1}"#], &[r#"{"k":null}"#]);
    }
}

#[test]
fn deep_reference_chains_do_not_recurse() {
    let n = 5000;
    let mut defs = serde_json::Map::new();
    for i in 0..n {
        let next = json!({ "$ref": format!("#/$defs/d{}", i + 1) });
        defs.insert(format!("d{i}"), json!({ "type": "object", "properties": { "": next }, "required": [""] }));
    }
    defs.insert(format!("d{n}"), json!({ "type": "null" }));
    let m = machine(&json!({ "$defs": defs, "$ref": "#/$defs/d0" }));
    assert_eq!(m.completion().len(), 4 + 5 * n);
}

#[test]
fn values_too_long_to_complete_are_not_started() {
    // The shortest value doubles at every level.
    let mut defs = serde_json::Map::new();
    for i in 0..60 {
        let next = json!({ "$ref": format!("#/$defs/d{}", i + 1) });
        defs.insert(format!("d{i}"), json!({ "type": "object", "properties": { "a": next, "b": next }, "required": ["a", "b"] }));
    }
    defs.insert("d60".into(), json!({ "type": "null" }));
    assert!(refused(&json!({ "$defs": defs, "$ref": "#/$defs/d0" })).contains("no value of at most"));
    let optional = json!({ "$defs": defs, "type": "object", "properties": { "x": { "$ref": "#/$defs/d0" } } });
    accepts(&optional, &["{}"], &[r#"{"x":{}}"#]);
    // Nested values whose endings add up stop at the limit.
    let long = "k".repeat(30_000);
    let mut m = machine(&json!({ "type": "object", "properties": { "n": { "$ref": "#" }, (long.clone()): {} }, "required": [long] }));
    assert!(m.feed(br#"{"n":{"#) && !m.accepts(br#""n":{"#) && m.accepts(br#""m":{"#));
}
