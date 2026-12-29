mod combined;
mod cost;
mod limits;

use super::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::json;
use serde_json::Value;

fn machine(schema: &Value) -> JsonMachine {
    JsonMachine::new(Arc::new(Schema::compile(schema).unwrap()))
}

/// Whether `text` is accepted as a complete value.
fn complete(m: &JsonMachine, text: &str) -> bool {
    let mut m = m.clone();
    m.feed(text.as_bytes()) && m.is_complete()
}

fn random_value(rng: &mut StdRng, depth: u32) -> Value {
    let pick = rng.gen_range(0..if depth > 3 { 5 } else { 7 });
    let chars = ["a", "é", "\"", "\\", "\n", "😀", "\u{1}", "/", " ", "z", "\u{7f}", "中"];
    match pick {
        0 => Value::Null,
        1 => Value::Bool(rng.gen()),
        2 => json!(rng.gen_range(-1000i64..1000)),
        3 => json!(rng.gen_range(-1e6f64..1e6) * 10f64.powi(rng.gen_range(-20..20))),
        4 => Value::String((0..rng.gen_range(0..6)).map(|_| chars[rng.gen_range(0..chars.len())]).collect()),
        5 => Value::Array((0..rng.gen_range(0..4)).map(|_| random_value(rng, depth + 1)).collect()),
        _ => Value::Object((0..rng.gen_range(0..4)).map(|i| (format!("k{i}{}", chars[i % 3]), random_value(rng, depth + 1))).collect()),
    }
}

/// Feed `text` in random pieces (which may split UTF-8 characters).
fn feed_in_pieces(m: &mut JsonMachine, text: &[u8], rng: &mut StdRng) -> bool {
    let mut i = 0;
    while i < text.len() {
        let n = rng.gen_range(1..=5).min(text.len() - i);
        if !m.accepts(&text[i..i + n]) || !m.feed(&text[i..i + n]) {
            return false;
        }
        i += n;
    }
    true
}

#[test]
fn accepts_random_valid_json_in_random_pieces() {
    let mut rng = StdRng::seed_from_u64(1);
    let any = machine(&json!(true));
    for _ in 0..500 {
        let v = random_value(&mut rng, 0);
        for text in [serde_json::to_string(&v).unwrap(), serde_json::to_string_pretty(&v).unwrap()] {
            let mut m = any.clone();
            assert!(feed_in_pieces(&mut m, text.as_bytes(), &mut rng), "{text}");
            assert!(m.is_complete(), "{text}");
            // Python-style escapes are valid too.
            let escaped = text.replace('😀', "\\ud83d\\ude00").replace('é', "\\u00e9");
            assert!(complete(&any, &escaped), "{escaped}");
        }
    }
}

/// Random walks over accepted bytes: every complete text and every
/// completion must parse (and pass `check`).
fn walk(m0: &JsonMachine, seed: u64, check: impl Fn(&Value)) {
    let mut rng = StdRng::seed_from_u64(seed);
    let alphabet: Vec<u8> =
        b"{}[]\",: \n0123456789.eE+-tfnrulasx\\/bu".iter().copied().chain([0xC3, 0xA9, 0xE4, 0xB8, 0xAD, 0xF0, 0x9F]).collect();
    let parse =
        |text: &[u8]| -> Value { serde_json::from_slice(text).unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(text))) };
    for _ in 0..300 {
        let mut m = m0.clone();
        let mut text = Vec::new();
        for _ in 0..rng.gen_range(0..60) {
            let options: Vec<u8> = alphabet.iter().copied().filter(|&b| m.accepts(&[b])).collect();
            if options.is_empty() {
                break;
            }
            let b = options[rng.gen_range(0..options.len())];
            assert!(m.feed(&[b]));
            text.push(b);
            if m.is_complete() {
                check(&parse(&text));
            }
        }
        let tail = m.completion();
        text.extend(&tail);
        check(&parse(&text));
    }
}

#[test]
fn everything_accepted_completes_to_valid_json() {
    walk(&machine(&json!({})), 2, |_| {});
    walk(&JsonMachine::new(Arc::new(Schema::any_object())), 3, |v| assert!(v.is_object()));
}

fn weather() -> Value {
    json!({
        "type": "object",
        "properties": {
            "city": { "type": "string" },
            "unit": { "enum": ["celsius", "fahrenheit"] },
            "days": { "type": "integer" },
            "tags": { "type": "array", "items": { "type": ["string", "null"] } },
            "geo": { "anyOf": [
                { "type": "null" },
                { "type": "object", "properties": { "lat": { "type": "number" } }, "required": ["lat"], "additionalProperties": false },
            ] },
        },
        "required": ["city", "unit"],
        "additionalProperties": false,
    })
}

/// The JSON Schema validation that `weather()` needs.
fn valid_weather(v: &Value) {
    let o = v.as_object().expect("object");
    assert!(o["city"].is_string() && ["celsius", "fahrenheit"].contains(&o["unit"].as_str().unwrap()), "{v}");
    assert!(o.keys().all(|k| ["city", "unit", "days", "tags", "geo"].contains(&k.as_str())), "{v}");
    assert!(o.get("days").is_none_or(|d| d.is_i64() || d.is_u64()), "{v}");
    assert!(o.get("tags").is_none_or(|t| t.as_array().unwrap().iter().all(|x| x.is_string() || x.is_null())), "{v}");
    assert!(o.get("geo").is_none_or(|g| g.is_null() || (g["lat"].is_number() && g.as_object().unwrap().len() == 1)), "{v}");
}

#[test]
fn schema_walks_stay_valid() {
    walk(&machine(&weather()), 4, valid_weather);
}

#[test]
fn schema_keywords() {
    let m = machine(&weather());
    assert!(complete(&m, r#"{"city": "Paris", "unit": "celsius"}"#));
    assert!(complete(&m, r#"{ "unit":"fahrenheit" , "city":"", "days": -3, "tags": ["a", null], "geo": {"lat": 1.5e3} }"#));
    for bad in [
        r#"{"city": "Paris"}"#,
        r#"{"city": "Paris", "unit": "kelvin"}"#,
        r#"{"city": "Paris", "unit": "celsius", "x": 1}"#,
        r#"{"city": "Paris", "unit": "celsius", "days": 1.5}"#,
        r#"{"city": "Paris", "city": "Rome", "unit": "celsius"}"#,
        r#"{"city": 3, "unit": "celsius"}"#,
        r#"{"city": "a", "unit": "celsius", "geo": {}}"#,
        r#"[]"#,
    ] {
        assert!(!complete(&m, bad), "{bad}");
    }
    // Rejection happens at the first impossible byte.
    assert!(!m.accepts(br#"{"cix"#));
    assert!(m.accepts(br#"{"city": "Paris", "unit": "cel"#));
    assert!(!m.accepts(br#"{"city": "Paris", "unit": "celx"#));
    assert!(!m.accepts(br#"{"city": "Paris"}"#));

    let nullable = machine(&json!({ "type": "string", "nullable": true }));
    assert!(complete(&nullable, "null") && complete(&nullable, "\"x\"") && !complete(&nullable, "1"));
    let numbers = machine(&json!({ "enum": [10, 1, "a"] }));
    assert!(complete(&numbers, "1") && complete(&numbers, "10") && complete(&numbers, "\"a\"") && !complete(&numbers, "100"));
    let in_array = machine(&json!({ "type": "array", "items": { "enum": [10, 1] } }));
    assert!(complete(&in_array, "[1, 10, 1]"));
    let constant = machine(&json!({ "const": { "a": [1] } }));
    assert!(complete(&constant, r#"{"a":[1]}"#) && !complete(&constant, r#"{"a":[2]}"#));
    let free = machine(&json!({ "type": "object", "additionalProperties": { "type": "integer" } }));
    assert!(complete(&free, r#"{"x": 1, "y": 2}"#) && !complete(&free, r#"{"x": "1"}"#) && !complete(&free, r#"{"x": 1, "x": 2}"#));
    let integer = machine(&json!({ "type": "integer" }));
    assert!(complete(&integer, "-0") && !integer.accepts(b"01") && !integer.accepts(b"1."));
    assert!(Schema::compile(&json!({ "$ref": "#/$defs/missing" })).is_err());
    assert!(Schema::compile(&json!(3)).is_err());
    assert!(complete(&machine(&json!({ "type": "custom" })), "[1]"), "unknown types accept anything");
    assert!(Schema::compile(&json!(false)).is_err(), "no value fits");
}

#[test]
fn recursive_refs() {
    let tree = json!({
        "$defs": { "node": {
            "type": "object",
            "properties": { "v": { "type": "integer" }, "kids": { "type": "array", "items": { "$ref": "#/$defs/node" } } },
            "required": ["v"],
            "additionalProperties": false,
        } },
        "allOf": [{ "$ref": "#/$defs/node" }],
    });
    let m = machine(&tree);
    assert!(complete(&m, r#"{"v": 1, "kids": [{"v": 2, "kids": []}, {"v": 3}]}"#));
    assert!(!complete(&m, r#"{"v": 1, "kids": [{"kids": []}]}"#));
    let mut deep = m.clone();
    assert!(deep.feed(br#"{"v": 1, "kids": [{"v": 2, "kids": [{"#));
    assert_eq!(String::from_utf8(deep.completion()).unwrap(), r#""v":0}]}]}"#);
}

#[test]
fn completions_spell_any_property_name() {
    for key in ["é", "город", "q\"k", "a\\b", "tab\t", "😀", "city"] {
        let schema =
            json!({ "type": "object", "properties": { key: { "type": "string" } }, "required": [key], "additionalProperties": false });
        let doc = serde_json::to_vec(&json!({ key: "x" })).unwrap();
        let tool = JsonMachine::new(Arc::new(Schema::tool_calls([("f", &schema)]).unwrap()));
        for (m, open) in [(machine(&schema), "{"), (tool, r#"{"name":"f","arguments":{"#)] {
            // From every prefix of the key, also inside a character or an escape.
            for n in 0..doc.len() - 2 {
                let mut text = [open.as_bytes(), &doc[1..1 + n]].concat();
                let mut m = m.clone();
                assert!(m.feed(&text), "{key}: {}", String::from_utf8_lossy(&text));
                text.extend(m.completion());
                let v: Value = serde_json::from_slice(&text).unwrap();
                let args = if open.len() > 1 { &v["arguments"] } else { &v };
                assert_eq!(args.as_object().unwrap().keys().collect::<Vec<_>>(), [key], "{v}");
            }
        }
    }
}

#[test]
fn completions_find_new_free_keys() {
    let free = machine(&json!({ "type": "object", "properties": { "a": {} }, "additionalProperties": { "type": "integer" } }));
    for text in [r#"{"a":1,"a"#, r#"{"b":1,"b"#, r#"{"b":1,"b_":2,"b"#, r#"{"a":1,"é"#] {
        let mut m = free.clone();
        assert!(m.feed(text.as_bytes()), "{text}");
        let full = format!("{text}{}", String::from_utf8(m.completion()).unwrap());
        let v: Value = serde_json::from_str(&full).unwrap_or_else(|e| panic!("{e}: {full}"));
        assert!(complete(&free, &full) && v.as_object().unwrap().len() == full.matches(':').count(), "{full}");
    }
}

#[test]
fn completions_fill_strings_with_the_character_asked_for() {
    let mut m = machine(&json!({ "type": "object", "properties": { "a": { "type": "string", "minLength": 3 } }, "required": ["a"] }));
    let completed = |m: &JsonMachine| String::from_utf8(m.completion()).unwrap();
    assert_eq!(completed(&m), r#"{"a":"___"}"#);
    m.fill_with(b'x');
    assert_eq!(completed(&m), r#"{"a":"xxx"}"#);
    // Also keys, which must be new.
    assert!(m.feed(br#"{"a":"abc","b":1,"b"#));
    assert_eq!(completed(&m), r#"x":0}"#);
}

#[test]
fn tool_call_objects() {
    let weather = weather();
    let empty = json!({ "type": "object", "properties": {} });
    let m = JsonMachine::new(Arc::new(Schema::tool_calls([("get_weather", &weather), ("now", &empty)]).unwrap()));
    assert!(complete(&m, r#"{"name": "now", "arguments": {}}"#));
    assert!(complete(&m, "\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\", \"unit\": \"celsius\"}}"));
    assert!(!complete(&m, r#"{"name": "get_weather", "arguments": {}}"#));
    assert!(!m.accepts(br#"{"arguments""#), "the name comes first");
    assert!(!m.accepts(br#"{"name": "other"#));
    let mut started = m.clone();
    assert!(started.feed(br#"{"name": "get_"#));
    assert_eq!(String::from_utf8(started.completion()).unwrap(), r#"weather","arguments":{"city":"","unit":"celsius"}}"#);
    // The shortest call, whichever tool comes first.
    assert_eq!(String::from_utf8(m.completion()).unwrap(), r#"{"name":"now","arguments":{}}"#);
}

#[test]
fn whitespace_numbers_and_strings_are_checked() {
    let m = machine(&json!({}));
    assert!(m.accepts(" ".repeat(MAX_WS as usize).as_bytes()));
    assert!(!m.accepts(" ".repeat(MAX_WS as usize + 1).as_bytes()));
    assert!(!m.accepts("1".repeat(MAX_NUMBER as usize + 1).as_bytes()));
    // A complete number may still grow or end.
    let mut n = m.clone();
    assert!(n.feed(b"12") && n.is_complete() && n.accepts(b"3") && !n.accepts(b" "));
    assert!(!m.accepts(b"\"\\ud800\"") && m.accepts(b"\"\\ud800\\udc00\"") && !m.accepts(b"\"\\udc"));
    assert!(!m.accepts(b"\"\xC3\x28") && !m.accepts(b"\"\xED\xA0") && !m.accepts(b"\"\x01"));
}
