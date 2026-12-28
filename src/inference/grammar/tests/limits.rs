//! Sizes of arrays and strings, and bounds of integers.

use super::*;

/// Whether a schema accepts exactly those of `texts` that `valid` finds
/// valid, and can complete whatever it accepts to a valid value.
fn check(schema: Value, texts: impl IntoIterator<Item = String>, valid: impl Fn(&Value) -> bool) {
    let m = machine(&schema);
    for text in texts {
        let value: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(complete(&m, &text), valid(&value), "{schema}: {text}");
    }
    walk(&m, 7, |v| assert!(valid(v), "{schema}: {v}"));
}

#[test]
fn integers_keep_to_their_bounds() {
    let texts = || (-1200..1200).map(|n| n.to_string()).chain(["-0".into()]);
    for (min, max) in [(1, 5), (0, 0), (-3, 7), (9, 10), (37, 215), (-205, -31), (-1, 0), (99, 1000), (-1000, 999)] {
        let fits = |v: &Value| v.as_i64().or(v.as_f64().map(|x| x as i64)).is_some_and(|n| (min..=max).contains(&n));
        check(json!({ "type": "integer", "minimum": min, "maximum": max }), texts(), fits);
        check(json!({ "type": "integer", "exclusiveMinimum": min - 1, "exclusiveMaximum": max + 1 }), texts(), fits);
        // The bounds of draft 4, and fractions.
        let older = json!({ "type": "integer", "minimum": min - 1, "exclusiveMinimum": true, "maximum": f64::from(max as i32) + 0.5 });
        check(older, texts(), fits);
    }
    check(json!({ "type": "integer", "minimum": 42 }), texts(), |v| v.as_f64().unwrap() >= 42.0);
    check(json!({ "type": "integer", "maximum": -7.5 }), texts(), |v| v.as_f64().unwrap() <= -8.0);
    let huge = machine(&json!({ "type": "integer", "minimum": 1e30, "maximum": 1e300 }));
    assert_eq!(huge.completion().len(), 31);
    // Other numbers have no bounds.
    assert!(complete(&machine(&json!({ "type": "number", "minimum": 1 })), "0.5"));
}

#[test]
fn arrays_and_strings_keep_to_their_sizes() {
    let arrays = || (0..8).map(|n| serde_json::to_string(&vec![7; n]).unwrap());
    let items = |v: &Value| v.as_array().unwrap().len();
    let schema = |min: usize, max: usize| json!({ "type": "array", "items": { "type": "integer" }, "minItems": min, "maxItems": max });
    for (min, max) in [(0, 3), (2, 4), (5, 5), (0, 0)] {
        check(schema(min, max), arrays(), |v| (min..=max).contains(&items(v)));
    }
    check(json!({ "type": "array", "items": { "type": "null" }, "minItems": 3 }), [], |v| items(v) >= 3);

    // Characters are counted, not bytes: escapes and surrogate pairs are one.
    let m = machine(&json!({ "type": "string", "minLength": 2, "maxLength": 3 }));
    for (text, fits) in
        [("a", false), ("ab", true), ("é😀", true), ("中文字", true), ("abcd", false), (r"\n\u00e9\ud83d\ude00", true), ("", false)]
    {
        assert_eq!(complete(&m, &format!("\"{text}\"")), fits, "{text}");
    }
    for (start, whole) in [("\"", r#""__""#), ("\"é", "\"é_\""), ("\"abc", r#""abc""#), ("\"a\\", r#""a\n""#)] {
        let mut m = m.clone();
        assert!(m.feed(start.as_bytes()));
        assert_eq!([start.as_bytes(), &m.completion()].concat(), whole.as_bytes());
    }
    walk(&m, 8, |v| assert!((2..=3).contains(&v.as_str().unwrap().chars().count()), "{v}"));
}

#[test]
fn limits_hold_together_and_pick_among_enum_values() {
    let both = json!({ "allOf": [{ "type": "integer", "minimum": 3 }, { "maximum": 9 }], "minimum": 5 });
    check(both, (0..20).map(|n| n.to_string()), |v| (5..=9).contains(&v.as_i64().unwrap()));
    let schema = json!({ "enum": [1, 5, 1.5, "a", "abc", [], [1]], "minimum": 2, "minLength": 2, "minItems": 1 });
    let m = machine(&schema);
    for (text, fits) in [("1", false), ("5", true), ("\"a\"", false), ("\"abc\"", true), ("[]", false), ("[1]", true)] {
        assert_eq!(complete(&m, text), fits, "{text}");
    }
    for empty in [
        json!({ "type": "integer", "minimum": 3, "maximum": 2 }),
        json!({ "type": "string", "minLength": 3, "maxLength": 2 }),
        json!({ "type": "array", "items": { "type": "string", "maxLength": 0, "minLength": 1 }, "minItems": 1 }),
        json!({ "type": "string", "minLength": MAX_COMPLETION }),
    ] {
        assert!(Schema::compile(&empty).is_err(), "{empty}");
        // A type without a value leaves the others.
        assert!(complete(&machine(&json!({ "anyOf": [empty, { "type": "null" }] })), "null"));
    }
}
