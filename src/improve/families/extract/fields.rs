//! The kinds of fields `extract` asks for: the JSON types a reply may give
//! them, their JSON Schema, and the normal forms that values are compared in.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::inference::json::Json;

/// What a field holds, which says how its values are written and compared.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum FieldKind {
    /// Text compared ignoring case and spacing (names, places, products).
    Text,
    /// A reference compared ignoring case (`ORD-12345`).
    Code,
    /// A whole number.
    Integer,
    /// A number compared by its exact value (gold: an exact decimal string).
    Amount,
    /// A date written `YYYY-MM-DD`.
    Date,
    /// A time of day written `HH:MM` on a 24-hour clock.
    Time,
    Bool,
    /// One of these strings.
    Choice(Vec<String>),
}

/// A value in the form it is compared in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Normal {
    /// JSON `null`: the note does not give the field.
    Null,
    Value(String),
    /// A value of the right type that does not read as one of its kind
    /// (`"21 March 2025"` for a date), as written: it equals nothing.
    Unread(String),
}

impl Normal {
    /// Whether this reply value is the gold value `gold`.
    pub(super) fn matches(&self, gold: &Normal) -> bool {
        match (self, gold) {
            (Self::Null, Self::Null) => true,
            (Self::Value(a), Self::Value(b)) => a == b,
            _ => false,
        }
    }

    /// As an entry of a verdict's answer: `null`, the string, or `{"unread": raw}`.
    pub(super) fn to_answer(&self) -> Value {
        match self {
            Self::Null => Value::Null,
            Self::Value(s) => Value::String(s.clone()),
            Self::Unread(raw) => serde_json::json!({ "unread": raw }),
        }
    }
}

impl FieldKind {
    /// The JSON Schema of one property of this kind, described by `about`.
    pub(super) fn schema(&self, nullable: bool, about: Option<&str>) -> Json {
        let name = match self {
            Self::Text | Self::Code | Self::Date | Self::Time | Self::Choice(_) => "string",
            Self::Integer => "integer",
            Self::Amount => "number",
            Self::Bool => "boolean",
        };
        let text = |s: &str| Json::String(s.to_string());
        let mut members = vec![("type".to_string(), if nullable { Json::Array(vec![text(name), text("null")]) } else { text(name) })];
        if let Self::Choice(options) = self {
            let null = nullable.then_some(Json::Null);
            members.push(("enum".into(), Json::Array(options.iter().map(|o| text(o)).chain(null).collect())));
        }
        if let Some(about) = about {
            members.push(("description".into(), text(about)));
        }
        Json::Object(members)
    }

    /// How the type is named in a prompt's list of fields.
    pub(super) fn label(&self, nullable: bool) -> String {
        let name = match self {
            Self::Text | Self::Code | Self::Date | Self::Time => "string".to_string(),
            Self::Integer => "integer".to_string(),
            Self::Amount => "number".to_string(),
            Self::Bool => "true or false".to_string(),
            Self::Choice(options) => format!("one of {}", options.join(", ")),
        };
        if nullable {
            format!("{name} or null")
        } else {
            name
        }
    }

    /// Whether a reply may give `value` for a field of this kind: a string,
    /// a number (whole for an integer), `true` or `false`, one of the
    /// choices, and `null` only where a field may be absent.
    pub(super) fn admits(&self, value: &Json, nullable: bool) -> bool {
        match (self, value) {
            (_, Json::Null) => nullable,
            (Self::Text | Self::Code | Self::Date | Self::Time, Json::String(_)) => true,
            (Self::Integer, Json::Number(raw)) => !raw.contains(['.', 'e', 'E']),
            (Self::Amount, Json::Number(_)) => true,
            (Self::Bool, Json::Bool(_)) => true,
            (Self::Choice(options), Json::String(s)) => options.contains(s),
            _ => false,
        }
    }

    /// The normal form of a reply value this kind admits.
    pub(super) fn normal(&self, value: &Json) -> Normal {
        let unread = || Normal::Unread(value.python());
        let read = |v: Option<String>| v.map_or_else(unread, Normal::Value);
        match (self, value) {
            (_, Json::Null) => Normal::Null,
            (Self::Text, Json::String(s)) => Normal::Value(s.split_whitespace().collect::<Vec<_>>().join(" ").to_ascii_lowercase()),
            (Self::Code, Json::String(s)) => Normal::Value(s.trim().to_ascii_uppercase()),
            (Self::Integer, Json::Number(raw)) => read(exact_decimal(raw).and_then(|d| whole(&d))),
            (Self::Amount, Json::Number(raw)) => read(exact_decimal(raw)),
            (Self::Date, Json::String(s)) => read(iso_date(s).map(str::to_string)),
            (Self::Time, Json::String(s)) => read(clock(s)),
            (Self::Bool, Json::Bool(b)) => Normal::Value(b.to_string()),
            (Self::Choice(_), Json::String(s)) => Normal::Value(s.clone()),
            _ => unread(),
        }
    }

    /// The normal form of a gold value: amounts are exact decimal strings.
    pub(super) fn expected(&self, gold: &Value) -> Normal {
        match (self, gold) {
            (Self::Amount, Value::String(s)) => self.normal(&Json::Number(s.clone())),
            _ => Json::parse(&gold.to_string()).map_or_else(|_| Normal::Unread(gold.to_string()), |v| self.normal(&v)),
        }
    }

    /// The normal form of a reply value read leniently: numbers and
    /// booleans written as strings count, and so do numbers for integers
    /// that are whole (`12.0`).
    pub(super) fn lenient(&self, value: &Json) -> Normal {
        match (self, value) {
            (Self::Integer | Self::Amount, Json::String(s)) if exact_decimal(s.trim()).is_some() => {
                self.lenient(&Json::Number(s.trim().to_string()))
            }
            (Self::Integer, Json::Number(raw)) => {
                exact_decimal(raw).and_then(|d| whole(&d)).map_or(Normal::Unread(raw.clone()), Normal::Value)
            }
            (Self::Bool, Json::String(s)) if matches!(s.trim(), "true" | "false") => Normal::Value(s.trim().to_string()),
            _ => self.normal(value),
        }
    }
}

/// The JSON Schema of an object with exactly these properties (key, kind
/// and description), all of them required.
pub(super) fn parameters<'a>(props: impl Iterator<Item = (&'a str, &'a FieldKind, Option<&'a str>)>, nullable: bool) -> Json {
    let (mut properties, mut required) = (Vec::new(), Vec::new());
    for (key, kind, about) in props {
        properties.push((key.to_string(), kind.schema(nullable, about)));
        required.push(Json::String(key.to_string()));
    }
    Json::Object(vec![
        ("type".into(), Json::String("object".into())),
        ("properties".into(), Json::Object(properties)),
        ("required".into(), Json::Array(required)),
        ("additionalProperties".into(), Json::Bool(false)),
    ])
}

/// Largest exponent, either way, of a number compared by value.
const MAX_EXPONENT: i64 = 64;

/// The exact value of a JSON number's text as `<digits>e<exponent>`, its
/// digits without zeros at either end (`14.50` and `1.45e1` are `145e-1`,
/// `-0` is `0e0`); `None` for text that is no JSON number or whose
/// exponent goes beyond [`MAX_EXPONENT`].
fn exact_decimal(raw: &str) -> Option<String> {
    let digits_only = |s: &str| s.bytes().all(|b| b.is_ascii_digit());
    let (negative, body) = raw.strip_prefix('-').map_or((false, raw), |rest| (true, rest));
    let (mantissa, exponent) = match body.split_once(['e', 'E']) {
        Some((m, e)) => {
            let (sign, digits) = e.strip_prefix('-').map_or((1, e.strip_prefix('+').unwrap_or(e)), |d| (-1, d));
            if digits.is_empty() || !digits_only(digits) {
                return None;
            }
            (m, sign * digits.parse::<i64>().ok()?)
        }
        None => (body, 0),
    };
    let (int, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let int_ok = int == "0" || (!int.is_empty() && !int.starts_with('0'));
    if !int_ok || !digits_only(int) || !digits_only(frac) || (mantissa.contains('.') && frac.is_empty()) || exponent.abs() > MAX_EXPONENT {
        return None;
    }
    let all = format!("{int}{frac}");
    let trimmed = all.trim_start_matches('0');
    let significant = trimmed.trim_end_matches('0');
    if significant.is_empty() {
        return Some("0e0".into());
    }
    let shift = (trimmed.len() - significant.len()) as i64 - frac.len() as i64;
    Some(format!("{}{significant}e{}", if negative { "-" } else { "" }, exponent + shift))
}

/// The whole number an [`exact_decimal`] value is, written plainly; `None`
/// for a fraction.
fn whole(decimal: &str) -> Option<String> {
    let (digits, exponent) = decimal.split_once('e')?;
    let exponent: usize = exponent.parse().ok()?;
    Some(if digits == "0" { "0".into() } else { format!("{digits}{}", "0".repeat(exponent)) })
}

/// `text` if it is a date `YYYY-MM-DD` with a month 1-12 and a day 1-31.
fn iso_date(text: &str) -> Option<&str> {
    let b = text.as_bytes();
    // Digits only, so the range lies on character boundaries.
    let number = |r: std::ops::Range<usize>| if b[r.clone()].iter().all(u8::is_ascii_digit) { text[r].parse::<u32>().ok() } else { None };
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let (_, month, day) = (number(0..4)?, number(5..7)?, number(8..10)?);
    ((1..=12).contains(&month) && (1..=31).contains(&day)).then_some(text)
}

/// `H:MM` or `HH:MM`, hour 0-23 and minute 0-59, as `HH:MM`.
fn clock(text: &str) -> Option<String> {
    let (h, m) = text.split_once(':')?;
    let digits = |s: &str, n: std::ops::RangeInclusive<usize>| n.contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(h, 1..=2) || !digits(m, 2..=2) {
        return None;
    }
    let (h, m): (u32, u32) = (h.parse().ok()?, m.parse().ok()?);
    (h < 24 && m < 60).then(|| format!("{h:02}:{m:02}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimals_compare_by_value() {
        let d = |raw: &str| exact_decimal(raw);
        for (raw, value) in [
            ("14.5", "145e-1"),
            ("14.50", "145e-1"),
            ("1.45e1", "145e-1"),
            ("1450E-2", "145e-1"),
            ("1250.00", "125e1"),
            ("1250", "125e1"),
            ("0.05", "5e-2"),
            ("-3", "-3e0"),
            ("0", "0e0"),
            ("-0", "0e0"),
            ("0.000", "0e0"),
            ("7e+2", "7e2"),
            ("1e64", "1e64"),
        ] {
            assert_eq!(d(raw).as_deref(), Some(value), "{raw}");
        }
        for bad in [
            "",
            "-",
            "01",
            "1.",
            ".5",
            "1e",
            "1e+-5",
            "1e++5",
            "1e65",
            "1e-65",
            "1e99999999999999999999",
            "+1",
            "1.2.3",
            "0x10",
            "1_000",
            " 1",
        ] {
            assert_eq!(d(bad), None, "{bad:?}");
        }
        assert_ne!(d("14.989999"), d("14.99"));
        assert_eq!(
            [whole("125e1"), whole("0e0"), whole("-3e0"), whole("145e-1")],
            [Some("1250".into()), Some("0".into()), Some("-3".into()), None]
        );
    }

    #[test]
    fn dates_and_times_are_read_strictly() {
        for good in ["2025-03-21", "2024-12-31", "2026-01-01"] {
            assert_eq!(iso_date(good), Some(good));
        }
        for bad in [
            "2025-3-21",
            "2025-13-01",
            "2025-00-10",
            "2025-01-32",
            "2025-01-00",
            "21 March 2025",
            "2025/03/21",
            "2025-03-21 ",
            "２025-03-21",
        ] {
            assert_eq!(iso_date(bad), None, "{bad:?}");
        }
        for (good, time) in [("9:05", "09:05"), ("09:05", "09:05"), ("0:00", "00:00"), ("23:59", "23:59")] {
            assert_eq!(clock(good).as_deref(), Some(time));
        }
        for bad in ["24:00", "12:60", "9:5", "123:00", "9.05", "9:05 pm", "", ":30", "09:05:00"] {
            assert_eq!(clock(bad), None, "{bad:?}");
        }
    }
}
