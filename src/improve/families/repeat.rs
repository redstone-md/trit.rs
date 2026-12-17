//! `repeat`: writing back a string of random digits.

use std::ops::RangeInclusive;

use rand::rngs::StdRng;
use rand::Rng;
use serde_json::Value;

use crate::improve::{Problem, Task, TaskFamily, Verdict};

/// Repeating a string of random digits, level `n` holding `n` digits (1 to
/// [`Repeat::MAX_DIGITS`]). The reply must be the digits alone (surrounding
/// whitespace aside). A toy family: small models learn it in seconds, so
/// the self-improvement loop can be tested on them end to end.
#[derive(Debug, Clone, Copy, Default)]
pub struct Repeat;

impl Repeat {
    /// Name of the family in specs.
    pub const NAME: &'static str = "repeat";
    /// Digits of the hardest level.
    pub const MAX_DIGITS: u32 = 12;

    /// The question asking to repeat `digits`.
    pub fn question(digits: &str) -> String {
        format!("Repeat exactly: {digits}")
    }
}

impl TaskFamily for Repeat {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn levels(&self) -> RangeInclusive<u32> {
        1..=Self::MAX_DIGITS
    }

    fn generate(&self, rng: &mut StdRng, level: u32) -> Problem {
        let digits: String = (0..level).map(|_| char::from(b'0' + rng.gen_range(0..10u8))).collect();
        Problem::user(Self::question(&digits), Value::String(digits))
    }

    fn verify(&self, task: &Task, reply: &str) -> Verdict {
        let gold = task.gold.as_str().unwrap_or_default();
        let reply = reply.trim();
        let well_formed = !reply.is_empty() && reply.bytes().all(|b| b.is_ascii_digit());
        Verdict {
            passed: well_formed && !gold.is_empty() && reply == gold,
            well_formed,
            lenient: !gold.is_empty() && reply.contains(gold),
            answer: well_formed.then(|| reply.to_string()),
        }
    }

    fn reference_reply(&self, task: &Task) -> Option<String> {
        task.gold.as_str().map(str::to_string)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_hold_their_number_of_digits() {
        for level in Repeat.levels() {
            let task = Repeat.task(level, 3, 0);
            let digits = task.gold.as_str().unwrap();
            assert_eq!(digits.len(), level as usize);
            assert!(digits.bytes().all(|b| b.is_ascii_digit()));
            assert_eq!(task.question(), Repeat::question(digits));
        }
        assert_ne!(Repeat.task(6, 3, 0).gold, Repeat.task(6, 3, 1).gold);
    }

    #[test]
    fn only_the_digits_alone_pass() {
        let task = Repeat.task(4, 1, 0);
        let gold = task.gold.as_str().unwrap().to_string();
        let v = Repeat.verify(&task, &format!(" {gold}\n"));
        assert_eq!(v, Verdict { passed: true, well_formed: true, lenient: true, answer: Some(gold.clone()) });
        let other = if gold.starts_with('1') { "2" } else { "1" };
        let wrong = format!("{other}{}", &gold[1..]);
        let v = Repeat.verify(&task, &wrong);
        assert!(!v.passed && v.well_formed && !v.lenient, "{v:?}");
        for reply in [format!("{gold}."), format!("It is {gold}"), format!("{gold} {gold}"), String::new()] {
            let v = Repeat.verify(&task, &reply);
            assert!(!v.passed && !v.well_formed && v.answer.is_none(), "{reply:?}: {v:?}");
            assert_eq!(v.lenient, !reply.is_empty(), "{reply:?}");
        }
        assert!(!Repeat.verify(&task, &format!("{gold}0")).passed);
    }
}
