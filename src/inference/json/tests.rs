use super::*;

#[test]
fn keeps_key_order_and_writes_python_style() {
    let text = r#"{"type":"function","function":{"name":"f","parameters":{"z":1,"a":[true,null,"é\n\"x\u0001"]}}}"#;
    let v = Json::parse(text).unwrap();
    assert_eq!(v.python(), r#"{"type": "function", "function": {"name": "f", "parameters": {"z": 1, "a": [true, null, "é\n\"x\u0001"]}}}"#);
    assert_eq!(v.compact(), text);
    assert_eq!(v.get("type").and_then(Json::as_str), Some("function"));
    assert_eq!(v.to_value(), serde_json::from_str::<Value>(text).unwrap());
    assert_eq!(Json::parse("{}").unwrap().python(), "{}");
    assert_eq!(Json::parse(" [ ] ").unwrap().python(), "[]");
    // Python dicts keep the first position and the last value of a repeated key.
    assert_eq!(Json::parse(r#"{"a":1,"b":2,"a":3}"#).unwrap().python(), r#"{"a": 3, "b": 2}"#);
}

#[test]
fn numbers_as_python_prints_them() {
    let cases = [
        ("0", "0"),
        ("-0", "0"),
        ("123456789012345678901234567890", "123456789012345678901234567890"),
        ("1.0", "1.0"),
        ("1.50", "1.5"),
        ("-0.0", "-0.0"),
        ("1e2", "100.0"),
        ("1E-5", "1e-05"),
        ("0.0001", "0.0001"),
        ("1e15", "1000000000000000.0"),
        ("1e16", "1e+16"),
        ("1.5e300", "1.5e+300"),
        ("123.456", "123.456"),
        ("0.1", "0.1"),
        ("2.5e-7", "2.5e-07"),
    ];
    for (raw, python) in cases {
        assert_eq!(python_number(raw), python, "{raw}");
    }
}

#[test]
fn strings_and_errors() {
    assert_eq!(Json::parse(r#""\ud83d\ude00 \u00e9 \/""#).unwrap(), Json::String("😀 é /".into()));
    for bad in ["", "{", "[1,]", "{\"a\" 1}", "01x", "\"\\ud800\"", "\"a\u{1}\"", "1 2", "nul", "-", "1.", "1e"] {
        assert!(Json::parse(bad).is_err(), "{bad:?}");
    }
    // `u32::from_str_radix` takes a sign; a `\u` escape takes four hex digits.
    for bad in [r#""\u+041""#, r#""\uD83D\u+DE0""#, r#"{"\u+061": 1}"#] {
        assert!(Json::parse(bad).is_err(), "{bad:?}");
    }
    let deep = "[".repeat(200) + &"]".repeat(200);
    assert!(Json::parse(&deep).is_err());
}

#[test]
fn converts_values_and_follows_pointers() {
    let text = r#"{"b":[{"a/b":1,"m~n":[true,2.5]}],"":"x"}"#;
    let value: Value = serde_json::from_str(text).unwrap();
    let v = Json::from_value(&value);
    assert_eq!(v.to_value(), value);
    for at in ["", "/b", "/b/0", "/b/0/a~1b", "/b/0/m~0n/1", "/", "/b/1", "/b/00", "/b/+0", "/b/x", "/none", "b"] {
        assert_eq!(v.pointer(at, Json::get).map(Json::to_value).as_ref(), value.pointer(at), "{at:?}");
    }
    // A repeated key keeps its first position and its last value.
    let repeated = Json::parse(r#"{"a":1,"b":2,"a":3}"#).unwrap();
    assert_eq!(repeated.members(), [("a", &Json::Number("3".into())), ("b", &Json::Number("2".into()))]);
    assert!(Json::Null.members().is_empty());
}
