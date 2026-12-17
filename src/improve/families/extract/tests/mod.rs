//! Verdicts on `extract` replies (generation is tested in `notes`).

mod notes;

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::json;

use super::answer::fields;
use super::fields::Normal;
use super::*;
use crate::inference::tools::{ParsedReply, ReplyParser};
use crate::inference::{ChatTemplate, JsonMachine, ReasoningSplitter, Schema, Thinking};

fn gold(task: &Task) -> Gold {
    Gold::deserialize(&task.gold).unwrap()
}

fn verdict(task: &Task, reply: &str) -> Verdict {
    Extract.verify(task, reply)
}

/// `n` tasks of each level.
fn tasks(n: u64) -> impl Iterator<Item = Task> {
    Extract.levels().flat_map(move |l| (0..n).map(move |i| Extract.task(l, 11, i)))
}

/// The members of the gold object, each as a reply writes it.
fn entries(task: &Task) -> Vec<(String, String)> {
    match gold(task).object() {
        Json::Object(members) => members.into_iter().map(|(k, v)| (k, v.python())).collect(),
        _ => unreachable!(),
    }
}

/// An object of these members, written as given.
fn object(entries: &[(String, String)]) -> String {
    let members: Vec<String> = entries.iter().map(|(k, v)| format!("\"{k}\": {v}")).collect();
    format!("{{{}}}", members.join(", "))
}

/// A reply giving `object` in the task's form.
fn reply(task: &Task, object: &str) -> String {
    let gold = gold(task);
    match gold.form {
        Form::Json => object.to_string(),
        Form::Call => call(&gold.tool, object),
    }
}

fn call(tool: &str, arguments: &str) -> String {
    format!("<tool_call>\n{{\"name\": \"{tool}\", \"arguments\": {arguments}}}\n</tool_call>")
}

/// The gold members with `key`'s value replaced.
fn with(entries: &[(String, String)], key: &str, value: &str) -> Vec<(String, String)> {
    entries.iter().map(|(k, v)| (k.clone(), if k == key { value.to_string() } else { v.clone() })).collect()
}

/// A value of `kind` other than any gold value of the tasks used here.
fn guess(kind: &FieldKind) -> String {
    match kind {
        FieldKind::Text => "\"Somebody Else\"".into(),
        FieldKind::Code => "\"X-1\"".into(),
        FieldKind::Integer => "1000".into(),
        FieldKind::Amount => "0.5".into(),
        FieldKind::Date => "\"2030-01-01\"".into(),
        FieldKind::Time => "\"23:59\"".into(),
        FieldKind::Bool => "true".into(),
        FieldKind::Choice(options) => format!("\"{}\"", options[0]),
    }
}

/// A value of the wrong JSON type for `kind`.
fn wrong_type(kind: &FieldKind) -> String {
    match kind {
        FieldKind::Integer | FieldKind::Amount | FieldKind::Bool => "\"12\"".into(),
        _ => "12".into(),
    }
}

#[test]
fn reference_replies_pass() {
    for task in tasks(30) {
        let (gold, entries) = (gold(&task), entries(&task));
        let reference = Extract.reference_reply(&task).unwrap();
        let v = verdict(&task, &reference);
        assert!(v.passed && v.well_formed && v.lenient, "{reference}");
        let pretty = format!("{{\n  {}\n}}", entries.iter().map(|(k, v)| format!("\"{k}\": {v}")).collect::<Vec<_>>().join(",\n  "));
        let permuted: Vec<_> = entries.iter().rev().cloned().collect();
        for object in [pretty, object(&permuted)] {
            assert!(verdict(&task, &reply(&task, &object)).passed, "{object}");
        }
        match gold.form {
            Form::Json => {
                for fenced in [format!("```json\n{reference}\n```"), format!("```\n{reference}\n```\n")] {
                    assert!(verdict(&task, &fenced).passed, "{fenced}");
                }
            }
            Form::Call => {
                let body = format!("{{\"name\": \"{}\", \"arguments\": {}}}", gold.tool, object(&entries));
                assert!(verdict(&task, &format!("<tool_call>\n\n  {body}  \n</tool_call>")).passed);
                let as_string = format!("{{\"name\": \"{}\", \"arguments\": {}}}", gold.tool, json!(object(&entries)));
                let arguments_first = format!("{{\"arguments\": {}, \"name\": \"{}\"}}", object(&entries), gold.tool);
                for body in [as_string, arguments_first] {
                    let v = verdict(&task, &format!("<tool_call>\n{body}\n</tool_call>"));
                    assert!(!v.well_formed && !v.passed && v.lenient, "{body}");
                }
            }
        }
    }
}

#[test]
fn call_replies_parse_as_serve_parses_them() {
    for task in tasks(30).filter(|t| gold(t).form == Form::Call) {
        let gold = gold(&task);
        let reference = Extract.reference_reply(&task).unwrap();
        let parsed = ParsedReply::parse(ReplyParser::new(ReasoningSplitter::new(false), true), &reference);
        assert_eq!(parsed.calls.len(), 1, "{reference}");
        assert_eq!(parsed.calls[0].1, gold.tool);
        assert!(parsed.content.trim().is_empty(), "{:?}", parsed.content);
        let arguments = Json::parse(&parsed.calls[0].2).unwrap();
        assert_eq!(arguments.to_value(), gold.object().to_value());
        assert!(fields(&gold, &arguments).is_some());
    }
}

/// `text` with its last character, an ASCII one, written `\u+0XX`: a sign
/// `u32::from_str_radix` takes, but no JSON reader.
fn plus_escaped(text: &str) -> String {
    let (head, last) = text.split_at(text.len() - 1);
    format!("{head}\\u+0{:02x}", last.as_bytes()[0])
}

/// Whether a machine over `schema` reads all of `text` as one whole value.
fn decodes(schema: Schema, text: &str) -> bool {
    let mut machine = JsonMachine::new(Arc::new(schema));
    machine.feed(text.as_bytes()) && machine.is_complete()
}

/// The JSON Schema of the asked object, without descriptions.
fn parameters(gold: &Gold) -> Json {
    super::fields::parameters(gold.fields.iter().map(|f| (f.key.as_str(), &f.kind, None)), gold.nullable)
}

#[test]
fn validator_agrees_with_constrained_decoding() {
    for level in Extract.levels() {
        for i in 0..20 {
            let task = Extract.task(level, 12, i);
            let (gold, entries) = (gold(&task), entries(&task));
            let mut corpus = vec![object(&entries), object(&entries.iter().rev().cloned().collect::<Vec<_>>())];
            let mut extra = entries.clone();
            extra.push(("notes".into(), "\"none\"".into()));
            corpus.push(object(&extra));
            corpus.push(object(&entries[1..]));
            corpus.push(object(&[entries.clone(), vec![entries[0].clone()]].concat()));
            for f in &gold.fields {
                corpus.push(object(&with(&entries, &f.key, &wrong_type(&f.kind))));
                corpus.push(object(&with(&entries, &f.key, "null")));
                corpus.push(object(&with(&entries, &f.key, "[1]")));
                if let FieldKind::Choice(_) = f.kind {
                    corpus.push(object(&with(&entries, &f.key, "\"JPY\"")));
                }
            }
            let mut escaped = entries.clone();
            escaped[0].0 = plus_escaped(&entries[0].0);
            corpus.push(object(&escaped));
            let text = entries.iter().find(|(_, v)| v.len() > 2 && v.starts_with('"') && v.as_bytes()[v.len() - 2].is_ascii_alphanumeric());
            if let Some((key, value)) = text {
                corpus.push(object(&with(&entries, key, &format!("\"{}\"", plus_escaped(&value[1..value.len() - 1])))));
            }
            let parameters = parameters(&gold).to_value();
            for text in &corpus {
                let (decoded, body) = match gold.form {
                    Form::Json => (decodes(Schema::compile(&parameters).unwrap(), text), text.clone()),
                    Form::Call => {
                        let body = format!("{{\"name\": \"{}\", \"arguments\": {text}}}", gold.tool);
                        (decodes(Schema::tool_calls([(gold.tool.as_str(), &parameters)]).unwrap(), &body), body)
                    }
                };
                assert_eq!(verdict(&task, &reply(&task, text)).well_formed, decoded, "{body}");
            }
            assert!(decodes(Schema::compile(&parameters).unwrap(), &corpus[0]));
        }
    }
}

/// A JSON-level task with these fields, written by hand.
fn hand_task(fields: &[(&str, FieldKind, Value)], nullable: bool) -> Task {
    let fields = fields.iter().map(|(k, kind, v)| GoldField { key: k.to_string(), kind: kind.clone(), value: v.clone() }).collect();
    let gold = Gold { form: Form::Json, tool: "record_order".into(), nullable, fields, distractors: Vec::new() };
    Task { id: 0, family: Extract::NAME.into(), level: 1, messages: Vec::new(), gold: serde_json::to_value(gold).unwrap() }
}

#[test]
fn values_are_compared_by_meaning() {
    let task = hand_task(
        &[
            ("customer", FieldKind::Text, json!("Anna Petrova")),
            ("unit_price", FieldKind::Amount, json!("14.50")),
            ("order_id", FieldKind::Code, json!("ORD-12345")),
            ("start", FieldKind::Time, json!("09:05")),
            ("date", FieldKind::Date, json!("2025-03-21")),
            ("quantity", FieldKind::Integer, json!(12)),
        ],
        false,
    );
    let right = r#"{"customer": " ANNA  petrova", "unit_price": 14.5, "order_id": "ord-12345 ", "start": "9:05", "date": "2025-03-21", "quantity": 12}"#;
    assert!(verdict(&task, right).passed);
    for price in ["14.50", "1.45e1", "1450E-2"] {
        assert!(verdict(&task, &right.replace("14.5,", &format!("{price},"))).passed, "{price}");
    }
    for (from, to) in [("14.5,", "14.499999,"), ("\"2025-03-21\"", "\"2025-3-21\""), ("\"2025-03-21\"", "\"21 March 2025\"")] {
        let v = verdict(&task, &right.replace(from, to));
        assert!(v.well_formed && !v.passed, "{to}");
    }
    assert!(!verdict(&task, &right.replace(": 12}", ": 12.0}")).well_formed);
    for task in tasks(100) {
        for f in gold(&task).fields {
            assert!(matches!(f.kind.expected(&f.value), Normal::Null | Normal::Value(_)), "{f:?}");
        }
    }
}

#[test]
fn distractor_values_fail() {
    let mut seen = 0;
    for task in tasks(50) {
        let (gold, entries) = (gold(&task), entries(&task));
        for d in &gold.distractors {
            let kind = &gold.fields.iter().find(|f| f.key == d.key).unwrap().kind;
            let text = reply(&task, &object(&with(&entries, &d.key, &as_json(kind, &d.value).python())));
            let v = verdict(&task, &text);
            assert!(v.well_formed && !v.passed, "{text}");
            seen += 1;
        }
    }
    assert!(seen > 300, "{seen}");
}

/// The whole prompt of `task` as a chat template lays it out.
fn rendered(task: &Task) -> String {
    ChatTemplate::ChatMl { think: Thinking::Skip }.render(&task.messages)
}

#[test]
fn echoing_the_note_fails() {
    for task in tasks(10) {
        let note = task.question().split_once("Note: ").unwrap().1.to_string();
        for echo in [note, task.question().to_string(), rendered(&task)] {
            let v = verdict(&task, &echo);
            assert!(!v.passed && !v.well_formed && !v.lenient, "{echo}");
        }
    }
}

#[test]
fn extra_missing_and_duplicate_keys_are_malformed() {
    for task in tasks(10) {
        let entries = entries(&task);
        let mut extra = entries.clone();
        extra.push(("notes".into(), "\"none\"".into()));
        let v = verdict(&task, &reply(&task, &object(&extra)));
        assert!(!v.well_formed && v.lenient);
        let v = verdict(&task, &reply(&task, &object(&entries[1..])));
        assert!(!v.well_formed && !v.lenient);
        let (key, value) = &entries[0];
        let other = guess(&gold(&task).fields[0].kind);
        let escaped = format!("{}\\u{:04x}", &key[..key.len() - 1], key.as_bytes()[key.len() - 1]);
        for (first, second) in [(value.clone(), other.clone()), (other.clone(), value.clone())] {
            let twice = [vec![(key.clone(), first)], with(&entries, key, &second)].concat();
            assert!(!verdict(&task, &reply(&task, &object(&twice))).well_formed);
        }
        let hidden = [entries.clone(), vec![(escaped, other)]].concat();
        assert!(!verdict(&task, &reply(&task, &object(&hidden))).well_formed);
    }
}

#[test]
fn wrong_types_are_malformed() {
    for task in tasks(10) {
        let (gold, entries) = (gold(&task), entries(&task));
        for f in &gold.fields {
            if matches!(f.kind, FieldKind::Integer | FieldKind::Amount | FieldKind::Bool) && !f.value.is_null() {
                let quoted = format!("\"{}\"", as_json(&f.kind, &f.value).python());
                let v = verdict(&task, &reply(&task, &object(&with(&entries, &f.key, &quoted))));
                assert!(!v.well_formed && v.lenient, "{quoted}");
            }
            for value in ["[\"a\", \"b\"]", "{\"value\": 1}", &wrong_type(&f.kind)] {
                assert!(!verdict(&task, &reply(&task, &object(&with(&entries, &f.key, value)))).well_formed, "{value}");
            }
            if !gold.nullable {
                assert!(!verdict(&task, &reply(&task, &object(&with(&entries, &f.key, "null")))).well_formed);
            }
        }
    }
}

#[test]
fn one_object_or_one_call_alone() {
    for task in tasks(10) {
        let (gold, entries) = (gold(&task), entries(&task));
        let (reference, object) = (Extract.reference_reply(&task).unwrap(), object(&entries));
        let mut replies = vec![
            format!("Here it is: {reference}"),
            format!("{reference}\nDone."),
            format!("{reference}\n{reference}"),
            format!("```json\n{object}\n```\nThat is all."),
        ];
        match gold.form {
            Form::Json => replies.push(call(&gold.tool, &object)),
            Form::Call => replies.extend([
                object.clone(),
                call("other_tool", &object),
                format!("<tool_call>\n{{\"name\": \"{}\", \"arguments\": {object}}}", gold.tool),
            ]),
        }
        for text in replies {
            assert!(!verdict(&task, &text).well_formed, "{text}");
        }
    }
}

#[test]
fn absent_fields_are_null() {
    let mut seen = HashMap::new();
    for level in [4, 8] {
        for i in 0..60 {
            let task = Extract.task(level, 13, i);
            let (gold, entries) = (gold(&task), entries(&task));
            let all_null: Vec<_> = entries.iter().map(|(k, _)| (k.clone(), "null".to_string())).collect();
            assert!(!verdict(&task, &reply(&task, &object(&all_null))).passed);
            let Some(absent) = gold.fields.iter().find(|f| f.value.is_null()) else { continue };
            *seen.entry(level).or_insert(0) += 1;
            assert!(verdict(&task, &Extract.reference_reply(&task).unwrap()).passed);
            let guessed = verdict(&task, &reply(&task, &object(&with(&entries, &absent.key, &guess(&absent.kind)))));
            assert!(guessed.well_formed && !guessed.passed);
            if let FieldKind::Text | FieldKind::Code | FieldKind::Date | FieldKind::Time = absent.kind {
                let null = verdict(&task, &Extract.reference_reply(&task).unwrap());
                let string = verdict(&task, &reply(&task, &object(&with(&entries, &absent.key, "\"null\""))));
                assert!(string.well_formed && !string.passed && string.answer != null.answer);
            }
        }
    }
    assert!([4, 8].iter().all(|level| seen.get(level).is_some_and(|&n| n > 15)), "{seen:?}");
}

#[test]
fn answers_group_replies_by_meaning() {
    let task = hand_task(&[("customer", FieldKind::Text, json!("Anna Petrova")), ("quantity", FieldKind::Integer, json!(12))], false);
    let answer = |reply: &str| verdict(&task, reply).answer.unwrap();
    assert_eq!(answer(r#"{"customer": "Anna Petrova", "quantity": 12}"#), answer(r#"{"quantity": 12, "customer": "anna  petrova"}"#));
    assert_ne!(answer(r#"{"customer": "Anna Petrova", "quantity": 12}"#), answer(r#"{"customer": "Anna Petrova", "quantity": 13}"#));
    let forged = answer(r#"{"customer": "x\"],[\"quantity\",\"12", "quantity": 13}"#);
    assert_ne!(forged, answer(r#"{"customer": "x", "quantity": 12}"#));
    assert_ne!(answer(r#"{"customer": "a; quantity=12", "quantity": 13}"#), answer(r#"{"customer": "a", "quantity": 12}"#));
    for task in tasks(10) {
        let (gold, entries) = (gold(&task), entries(&task));
        let mut by_answer: HashMap<String, bool> = HashMap::new();
        let mut replies = vec![Extract.reference_reply(&task).unwrap()];
        for f in &gold.fields {
            for value in [guess(&f.kind), "null".into(), format!("\"{}\"", "x".repeat(3))] {
                replies.push(reply(&task, &object(&with(&entries, &f.key, &value))));
            }
        }
        for d in &gold.distractors {
            let kind = &gold.fields.iter().find(|f| f.key == d.key).unwrap().kind;
            replies.push(reply(&task, &object(&with(&entries, &d.key, &as_json(kind, &d.value).python()))));
        }
        for text in replies {
            let v = verdict(&task, &text);
            if let Some(answer) = v.answer {
                assert_eq!(*by_answer.entry(answer).or_insert(v.passed), v.passed, "{text}");
            }
        }
    }
}
