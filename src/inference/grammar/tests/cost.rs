//! What a schema and a byte may cost, and that sizes known without writing
//! an ending are those of the endings.

use super::*;
use crate::inference::json::Json;

/// The machine after `text`, and the most states looked at for one byte of
/// it, checking the sizes kept with the states.
fn looks(m: &JsonMachine, text: &str) -> (JsonMachine, usize) {
    let (mut m, mut most) = (m.clone(), 0);
    for &b in text.as_bytes() {
        let mut next = Successors::new(&m.schema);
        for st in m.states {
            m.schema.step(st, b, &mut next);
        }
        most = most.max(next.looks);
        m.states = next.states;
        assert!((1..=MAX_STATES).contains(&m.states.len()), "{text}");
        for st in &m.states {
            assert_eq!(st.size, m.schema.ending(st).len(), "{text}: {}", String::from_utf8_lossy(&m.schema.ending(st)));
        }
    }
    (m, most)
}

/// 120 kinds of arrays of at least `min` of `items`, those with the
/// longest shortest value first.
fn arrays(items: &Value, min: usize) -> Value {
    json!({ "anyOf": (0..120).map(|i| json!({ "type": "array", "items": items, "minItems": min - i, "maxItems": min + i })).collect::<Vec<_>>() })
}

#[test]
fn nested_alternatives_cost_a_bounded_number_of_steps_per_byte() {
    // Not every pair is tried: those that cannot be among the shortest are
    // not started, and sizes are kept, not found by writing the endings.
    let bound = 1000;
    let mut two = arrays(&json!({ "$ref": "#/$defs/in" }), 120);
    two["$defs"] = json!({ "in": arrays(&json!({ "type": "integer" }), 200) });
    let two = machine(&two);
    let (m, most) = looks(&two, "[[1,");
    assert!(most <= bound, "{most}");
    // The shortest ones are kept, and the next to come is no longer than expected.
    assert_eq!(m.completion().len(), "0".len() + 79 * ",0".len() + "]]".len());
    let mut nested = arrays(&json!({ "$ref": "#" }), 120);
    nested["anyOf"].as_array_mut().unwrap().push(json!({ "type": "integer" }));
    assert!(looks(&machine(&nested), "[[[[1,1").1 <= bound);
    // By the keys alone.
    let objects = |value: &Value| {
        let object = |i: usize| {
            let key = |k: usize| format!("{}{k}", "k".repeat(121 - i));
            let others = (0..5).map(|k| (key(k), json!(true)));
            let properties: serde_json::Map<_, _> = others.chain([("a".into(), value.clone())]).collect();
            json!({ "type": "object", "properties": properties, "required": (0..5).map(key).collect::<Vec<_>>() })
        };
        json!({ "anyOf": (0..120).map(object).collect::<Vec<_>>() })
    };
    assert!(looks(&machine(&objects(&objects(&json!(true)))), r#"{"a":{"a":null,"k"#).1 <= bound);
}

#[test]
fn the_shortest_of_too_many_states_are_kept() {
    // The longest alternatives come first; every byte leaves the shortest.
    let schema = json!({ "$defs": { "in": arrays(&json!({ "type": "null" }), 300) }, "anyOf": [
        { "type": "array", "items": { "$ref": "#/$defs/in" }, "minItems": 2 },
        { "type": "array", "items": { "$ref": "#/$defs/in" }, "minItems": 1 },
    ] });
    let mut m = machine(&schema);
    let whole = m.completion();
    assert_eq!(whole.len(), 181 * "null,".len() + "[[]]".len() - 1);
    for at in 0..whole.len() {
        assert_eq!(m.completion().len(), whole.len() - at);
        assert!(m.feed(&whole[at..=at]) && m.states.len() <= MAX_STATES);
    }
    assert!(m.is_complete());
}

#[test]
fn sizes_are_those_of_the_endings() {
    let schema = json!({
        "$defs": { "o": {
            "type": "object",
            "properties": { "long": { "$ref": "#/$defs/o" }, "é": { "type": "string", "minLength": 3 }, "_": {}, "n": { "enum": ["ab", "abc", 12] } },
            "required": ["é", "n"],
        } },
        "type": "object",
        "properties": { "o": { "$ref": "#/$defs/o" }, "l": { "type": "array", "items": { "type": "integer", "minimum": 100 }, "minItems": 3 } },
        "required": ["l", "o"],
        "additionalProperties": false,
    });
    let text = r#"{ "l" : [ 1024 ,100, 200,300 ],"o":{"long":{"\u00e9x":[],"_":true,"__":null,"n":"abc","\ud83d\ude00":-1.5e3,"é":"a\u12a4b"},"é":"___","n":12}}"#;
    for m in [machine(&schema), JsonMachine::new(Arc::new(Schema::compile_ordered(&Json::from_value(&schema)).unwrap()))] {
        assert!(looks(&m, text).0.is_complete());
    }
}

#[test]
fn a_large_definition_is_read_once() {
    // Every use used to search all of its keywords: a quadratic cost.
    let mut large: serde_json::Map<String, Value> = (0..200_000).map(|i| (format!("x{i}"), json!(i))).collect();
    large.insert("type".into(), json!("integer"));
    let uses: serde_json::Map<String, Value> = (0..15_000).map(|i| (format!("p{i}"), json!({ "$ref": "#/$defs/large" }))).collect();
    let m = machine(&json!({ "type": "object", "properties": uses, "$defs": { "large": large } }));
    assert!(complete(&m, r#"{"p14999":1}"#) && !complete(&m, r#"{"p0":"x"}"#));
    // Long names and values that are copied for every use count as work.
    let uses: serde_json::Map<String, Value> = (0..5000).map(|i| (format!("p{i}"), json!({ "$ref": "#/$defs/long" }))).collect();
    let name = "k".repeat(100_000);
    for long in [json!({ "enum": [name] }), json!({ "properties": { (name.clone()): {} } })] {
        let error = Schema::compile(&json!({ "properties": uses, "$defs": { "long": long } })).unwrap_err().to_string();
        assert!(error.contains("too complex"), "{error}");
    }
}

#[test]
fn the_schemas_of_many_tools_share_the_limit_of_work() {
    let member = |i: i32| json!({ "anyOf": [{ "type": "string" }, { "type": "null" }], "title": i });
    let schema = json!({ "allOf": (0..9).map(member).collect::<Vec<_>>() });
    assert!(Schema::compile(&schema).is_ok());
    let names: Vec<String> = (0..1000).map(|i| i.to_string()).collect();
    let error = Schema::tool_calls(names.iter().map(|n| (n.as_str(), &schema))).unwrap_err().to_string();
    assert!(error.contains("too complex"), "{error}");
}

#[test]
fn shortest_values_are_found_in_one_pass_whatever_the_order() {
    // Each definition needs the one before it, compiled just before: every
    // pass over the nodes found the size of one more.
    let n = 7000;
    let mut defs: serde_json::Map<String, Value> = (1..n)
        .map(|i| {
            (
                format!("d{i}"),
                json!({ "type": "object", "properties": { "": { "$ref": format!("#/$defs/d{}", i - 1) } }, "required": [""] }),
            )
        })
        .collect();
    defs.insert("d0".into(), json!({ "type": "null" }));
    let uses = (1..n).rev().map(|i| (format!("q{i:05}"), Json::from_value(&json!({ "$ref": format!("#/$defs/d{i}") }))));
    let schema = Json::Object(vec![
        ("type".into(), Json::String("object".into())),
        ("properties".into(), Json::Object(uses.collect())),
        ("required".into(), Json::Array(vec![Json::String(format!("q{:05}", n - 1))])),
        ("$defs".into(), Json::from_value(&Value::Object(defs))),
    ]);
    let m = JsonMachine::new(Arc::new(Schema::compile_ordered(&schema).unwrap()));
    assert_eq!(m.completion().len(), r#"{"q06999":}"#.len() + 4 + 5 * (n - 1));
}

#[test]
fn optional_properties_in_order_are_found_in_one_scan() {
    let n = 20_000;
    let properties = (0..n).map(|i| (format!("p{i}"), Json::Bool(true)));
    let schema = Json::Object(vec![
        ("properties".into(), Json::Object(properties.collect())),
        ("required".into(), Json::Array(vec![Json::String("p15000".into())])),
        ("additionalProperties".into(), Json::Bool(false)),
    ]);
    let mut m = JsonMachine::new(Arc::new(Schema::compile_ordered(&schema).unwrap()));
    let allowed = |m: &JsonMachine| {
        let state::Frame::Object(o) = m.states[0].top.as_ref().unwrap() else { panic!("in an object") };
        m.schema.allowed(o).map(|(i, _)| i).collect::<Vec<_>>()
    };
    assert!(m.feed(b"{") && allowed(&m) == (0..=15_000).collect::<Vec<_>>());
    assert!((0..100).all(|_| !m.accepts(b"\"z") && !m.accepts(b"\"p15001\"")));
    assert!(m.feed(br#""p7":"""#) && allowed(&m) == (8..=15_000).collect::<Vec<_>>());
    assert!(m.feed(br#","p15000":"""#) && allowed(&m) == (15_001..n).collect::<Vec<_>>());
}
