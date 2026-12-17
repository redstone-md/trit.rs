//! Verdicts on `extract` replies: the object or the call alone, its keys
//! exactly the asked ones, its values of their kinds and compared by
//! meaning.

use serde_json::Value;

use super::fields::Normal;
use super::{Form, Gold};
use crate::improve::Verdict;
use crate::inference::json::Json;
use crate::inference::{TOOL_CALL_CLOSE, TOOL_CALL_OPEN};

/// The verdict on `reply`: well-formed when it is the object (or the call
/// whose arguments are the object) with exactly the asked keys, each once
/// and of its kind; passed when every value is the gold's.
pub(super) fn judge(gold: &Gold, reply: &str) -> Verdict {
    let object = object(gold, reply);
    let normals: Option<Vec<Normal>> =
        object.as_ref().and_then(|o| fields(gold, o)).map(|values| gold.fields.iter().zip(values).map(|(f, v)| f.kind.normal(v)).collect());
    let passed = normals.as_ref().is_some_and(|ns| ns.iter().zip(&gold.fields).all(|(n, f)| n.matches(&f.kind.expected(&f.value))));
    Verdict { passed, well_formed: normals.is_some(), lenient: passed || lenient(gold, reply), answer: normals.map(|ns| answer(gold, &ns)) }
}

/// The object a reply gives: the whole reply, fenced or not, at a JSON
/// level; the arguments of the call that is the whole reply at a call level.
fn object(gold: &Gold, reply: &str) -> Option<Json> {
    match gold.form {
        Form::Json => Json::parse(unfenced(reply.trim())).ok().filter(|o| matches!(o, Json::Object(_))),
        Form::Call => call_arguments(gold, &Json::parse(call_body(reply)?).ok()?),
    }
}

/// `text` without one fence around it all (```` ``` ```` or ```` ```json ````,
/// then a newline, and ```` ``` ```` at the end); as it is otherwise.
fn unfenced(text: &str) -> &str {
    let inner = text.strip_prefix("```").map(|rest| rest.strip_prefix("json").unwrap_or(rest));
    match inner.and_then(|rest| rest.strip_prefix('\n')).and_then(|rest| rest.strip_suffix("```")) {
        Some(body) => body.trim(),
        None => text,
    }
}

/// The text between the call tags of a reply that is one call alone, trimmed.
fn call_body(reply: &str) -> Option<&str> {
    let body = reply.trim().strip_prefix(TOOL_CALL_OPEN)?.strip_suffix(TOOL_CALL_CLOSE)?;
    (!body.contains(TOOL_CALL_OPEN) && !body.contains(TOOL_CALL_CLOSE)).then(|| body.trim())
}

/// The arguments of a call body whose members are exactly `"name"`, the
/// offered tool, then `"arguments"`, an object.
fn call_arguments(gold: &Gold, body: &Json) -> Option<Json> {
    let Json::Object(members) = body else { return None };
    match members.as_slice() {
        [(name_key, Json::String(name)), (arguments_key, arguments @ Json::Object(_))]
            if name_key == "name" && arguments_key == "arguments" && *name == gold.tool =>
        {
            Some(arguments.clone())
        }
        _ => None,
    }
}

/// The values of the asked fields, in gold order, when `object` has every
/// asked key once, no other key, and values of the fields' kinds.
pub(super) fn fields<'j>(gold: &Gold, object: &'j Json) -> Option<Vec<&'j Json>> {
    let Json::Object(members) = object else { return None };
    let mut values = vec![None; gold.fields.len()];
    for (key, value) in members {
        let at = gold.fields.iter().position(|f| f.key == *key)?;
        if values[at].is_some() || !gold.fields[at].kind.admits(value, gold.nullable) {
            return None;
        }
        values[at] = Some(value);
    }
    values.into_iter().collect()
}

/// What a well-formed reply comes to, for majority votes: the compact JSON
/// array of `[key, normal]` in gold order, a normal being `null`, a string
/// or `{"unread": raw}`.
fn answer(gold: &Gold, normals: &[Normal]) -> String {
    let entries = gold.fields.iter().zip(normals).map(|(f, n)| Value::Array(vec![Value::String(f.key.clone()), n.to_answer()]));
    Value::Array(entries.collect()).to_string()
}

/// Whether the last JSON object anywhere in `reply` (the arguments, if it
/// is a call, decoded when sent as a string) has every asked field right,
/// read leniently, whatever other keys it has.
fn lenient(gold: &Gold, reply: &str) -> bool {
    let Some(mut object) = last_object(reply) else { return false };
    if let Some(arguments) = object.get("arguments") {
        object = match arguments {
            Json::String(text) => match Json::parse(text) {
                Ok(decoded) => decoded,
                Err(_) => return false,
            },
            other => other.clone(),
        };
    }
    gold.fields.iter().all(|f| object.get(&f.key).is_some_and(|v| f.kind.lenient(v).matches(&f.kind.expected(&f.value))))
}

/// The last outermost `{…}` of `text` that is a JSON object, found by a
/// scan of braces that skips those inside strings.
fn last_object(text: &str) -> Option<Json> {
    let (mut depth, mut start, mut in_string, mut escaped) = (0usize, 0, false, false);
    let mut last = None;
    for (at, c) in text.char_indices() {
        if in_string {
            match (escaped, c) {
                (true, _) => escaped = false,
                (false, '\\') => escaped = true,
                (false, '"') => in_string = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' if depth > 0 => in_string = true,
            '{' => {
                if depth == 0 {
                    start = at;
                }
                depth += 1;
            }
            '}' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    if let Ok(object @ Json::Object(_)) = Json::parse(&text[start..=at]) {
                        last = Some(object);
                    }
                }
            }
            _ => {}
        }
    }
    last
}
