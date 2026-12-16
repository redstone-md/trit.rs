//! Verdicts on replies, and the strict `Answer: <integer>` format.
//!
//! A reply passes only when it is well-formed: its last line (trailing
//! whitespace aside) is `Answer: <integer>`, the marker appears nowhere else,
//! and the integer is written plainly (`-1601250`) or with correct groups of
//! thousands (`1,601,250`), with nothing after it — not even a full stop.
//! Replies cut short by the token limit fail whatever they say. The lenient
//! check (the last integer anywhere in the reply is right) is only reported,
//! to tell a model that knows the answer from one that also follows the format.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Marker that introduces the final answer, on the last line of a reply.
pub const ANSWER_MARKER: &str = "Answer:";

/// The outcome of checking one reply.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Verdict {
    /// Well-formed and right: the only signal selection and gating use.
    pub passed: bool,
    /// The reply ends in the requested format, right or wrong.
    pub well_formed: bool,
    /// The answer is right under a lenient reading (a metric only).
    pub lenient: bool,
    /// Canonical form of the strictly parsed answer, if well-formed
    /// (majority votes group replies by it).
    pub answer: Option<String>,
}

impl Verdict {
    /// This verdict for a reply that was cut short (by the token limit or a
    /// full context): neither passed nor well-formed, whatever it says. The
    /// lenient reading is kept as a metric.
    pub fn truncated(self) -> Self {
        Self { passed: false, well_formed: false, answer: None, ..self }
    }
}

/// Check `reply` against the integer `gold` (a JSON number or a string
/// holding an integer): strictly for passing, leniently as a metric.
pub fn verify_integer(reply: &str, gold: &Value) -> Verdict {
    let gold = match gold {
        Value::Number(n) => parse_integer(&n.to_string()),
        Value::String(s) => parse_integer(s),
        _ => None,
    };
    let answer = answer_line(reply).and_then(parse_integer);
    let right = |a: &Option<String>| a.is_some() && *a == gold;
    Verdict { passed: right(&answer), well_formed: answer.is_some(), lenient: right(&last_integer(reply)), answer }
}

/// The text after [`ANSWER_MARKER`] (surrounding whitespace removed) when the
/// last line of `reply` starts with it and it appears nowhere else.
pub fn answer_line(reply: &str) -> Option<&str> {
    let reply = reply.trim_end();
    if reply.matches(ANSWER_MARKER).count() != 1 {
        return None;
    }
    reply.lines().next_back()?.trim_start().strip_prefix(ANSWER_MARKER).map(str::trim)
}

/// Canonical form (`-1601250`, `0`) of an integer written plainly or with
/// correct groups of thousands; `None` for anything else: leading zeros,
/// misplaced commas, a sign other than a leading `-`, any other character.
pub fn parse_integer(text: &str) -> Option<String> {
    let (negative, digits) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let mut groups = digits.split(',');
    let head = groups.next()?;
    let tail: Vec<&str> = groups.collect();
    let all_digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let head_ok = all_digits(head) && (head == "0" || !head.starts_with('0'));
    let grouped_ok = tail.is_empty() || (head.len() <= 3 && head != "0" && tail.iter().all(|g| g.len() == 3 && all_digits(g)));
    if !head_ok || !grouped_ok {
        return None;
    }
    Some(canonical(negative, &digits.replace(',', "")))
}

/// Canonical form of the last integer in `text` (digits with any commas
/// between them; a `-` right before counts unless it follows a letter or
/// digit, as in `3-2`). Leading zeros are dropped.
pub fn last_integer(text: &str) -> Option<String> {
    let b = text.as_bytes();
    let end = b.iter().rposition(u8::is_ascii_digit)? + 1;
    let mut start = end;
    while start > 0 && (b[start - 1].is_ascii_digit() || b[start - 1] == b',') {
        start -= 1;
    }
    while b[start] == b',' {
        start += 1;
    }
    let negative = start > 0 && b[start - 1] == b'-' && (start < 2 || !b[start - 2].is_ascii_alphanumeric());
    Some(canonical(negative, &text[start..end].replace(',', "")))
}

/// `digits` without leading zeros, with a `-` when `negative` and not zero.
fn canonical(negative: bool, digits: &str) -> String {
    let digits = digits.trim_start_matches('0');
    match (digits.is_empty(), negative) {
        (true, _) => "0".to_string(),
        (false, true) => format!("-{digits}"),
        (false, false) => digits.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn check(reply: &str, gold: i64) -> Verdict {
        verify_integer(reply, &json!(gold))
    }

    fn assert_verdict(reply: &str, gold: i64, passed: bool, well_formed: bool, lenient: bool) {
        let v = check(reply, gold);
        assert_eq!((v.passed, v.well_formed, v.lenient), (passed, well_formed, lenient), "{reply:?} vs {gold}: {v:?}");
    }

    #[test]
    fn right_answer_passes() {
        let reply = "Step 1: 431 * 3 = 1293\nStep 2: 1293 * 10 = 12930\n\nAnswer: 12930";
        let v = check(reply, 12930);
        assert_eq!(v, Verdict { passed: true, well_formed: true, lenient: true, answer: Some("12930".into()) });
        assert_verdict("Answer: 12930\n\n  ", 12930, true, true, true);
        assert_verdict("work\r\nAnswer:12930", 12930, true, true, true);
        assert_verdict("work\n   Answer:   12930  ", 12930, true, true, true);
        assert_verdict("Answer: -42", -42, true, true, true);
        assert_verdict("Answer: 0", 0, true, true, true);
        assert!(verify_integer("Answer: 1,601,250", &json!("1601250")).passed, "gold given as a string");
    }

    #[test]
    fn wrong_answer_fails_but_is_well_formed() {
        assert_verdict("12930 is close.\nAnswer: 12931", 12930, false, true, false);
        assert_verdict("Answer: 42", -42, false, true, false);
        assert_eq!(check("Answer: 12,931", 12930).answer.as_deref(), Some("12931"));
    }

    #[test]
    fn several_answers_fail() {
        // The marker must appear exactly once.
        assert_verdict("Answer: 12930\nAnswer: 12930", 12930, false, false, true);
        assert_verdict("Answer: 5\nWait.\nAnswer: 12930", 12930, false, false, true);
        assert_verdict("Answer: Answer: 12930", 12930, false, false, true);
        // A spray of candidates on the answer line.
        assert_verdict("Answer: 46, 504 * 90 = 45, 46, 504 * 4 = 2,016.", 47376, false, false, false);
        assert_verdict("Answer: 12930 or 12931", 12930, false, false, false);
        assert_verdict("Answer: 12930, 12931", 12930, false, false, false);
        assert_verdict("Answer: 12930 12931", 12930, false, false, false);
    }

    #[test]
    fn answer_must_be_the_last_line() {
        assert_verdict("Answer: 12930\nThat is the product.", 12930, false, false, true);
        assert_verdict("So the result is Answer: 12930", 12930, false, false, true);
        assert_verdict("**Answer:** 12930", 12930, false, false, true);
        assert_verdict("answer: 12930", 12930, false, false, true);
        assert_verdict("The product is 12930.", 12930, false, false, true);
        assert_verdict("", 12930, false, false, false);
    }

    #[test]
    fn thousands_separators_must_be_correct_groups() {
        assert_verdict("Answer: 1,601,250", 1601250, true, true, true);
        assert_verdict("Answer: 12,528", 12528, true, true, true);
        assert_verdict("Answer: -1,000", -1000, true, true, true);
        for bad in ["16,01,250", "1,6012,50", "1601,250", "1,601,25", ",601,250", "1,601,", "0,250", "1,,601", "1 601 250", "1.601.250"] {
            let v = check(&format!("Answer: {bad}"), 1601250);
            assert!(!v.passed && !v.well_formed, "{bad:?}: {v:?}");
        }
        // Read leniently, misplaced commas still give the right digits.
        assert_verdict("Answer: 16,01,250", 1601250, false, false, true);
    }

    #[test]
    fn any_tail_after_the_number_fails() {
        for tail in [".", "!", " (approximately)", " * 2", "x", " = 12930", "**", "\u{a0}units"] {
            let v = check(&format!("Answer: 12930{tail}"), 12930);
            assert!(!v.passed && !v.well_formed, "{tail:?}: {v:?}");
        }
        assert_verdict("Answer: 12930.", 12930, false, false, true);
        assert_verdict("Answer: 12,930.", 12930, false, false, true);
    }

    #[test]
    fn malformed_numbers_fail() {
        for bad in ["", "-", "+12930", "012930", "00", "-0012", "12930.0", "1.2e4", "twelve", "−12930", "１２９３０"] {
            assert_eq!(parse_integer(bad), None, "{bad:?}");
            assert!(!check(&format!("Answer: {bad}"), 12930).well_formed, "{bad:?}");
        }
        assert_eq!(parse_integer("-0").as_deref(), Some("0"));
    }

    #[test]
    fn truncated_replies_fail_and_keep_the_lenient_reading() {
        let v = check("Step 1: 431 * 3 = 1293\nAnswer: 12930", 12930).truncated();
        assert_eq!(v, Verdict { passed: false, well_formed: false, lenient: true, answer: None });
    }

    #[test]
    fn lenient_reading_takes_the_last_integer() {
        assert_eq!(last_integer("Answer: 12,528.").as_deref(), Some("12528"));
        assert_eq!(last_integer("1,601,250 and then 7").as_deref(), Some("7"));
        assert_eq!(last_integer("x = -5").as_deref(), Some("-5"));
        assert_eq!(last_integer("3-2").as_deref(), Some("2"));
        assert_eq!(last_integer("value 007,").as_deref(), Some("7"));
        assert_eq!(last_integer("3.25").as_deref(), Some("25"));
        assert_eq!(last_integer("no digits"), None);
        assert_verdict("The product is 12,930.", 12930, false, false, true);
    }

    #[test]
    fn non_integer_gold_never_passes() {
        for gold in [json!(null), json!(1.5), json!("abc"), json!([1])] {
            let v = verify_integer("Answer: 1", &gold);
            assert!(!v.passed && v.well_formed && !v.lenient, "{gold}: {v:?}");
        }
    }
}
