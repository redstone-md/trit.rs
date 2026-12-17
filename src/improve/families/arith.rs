//! `arith`: multiplying two random integers of a level's digit counts.

use std::ops::RangeInclusive;

use rand::rngs::StdRng;
use rand::Rng;
use serde_json::json;

use crate::improve::{verify_integer, Problem, Task, TaskFamily, Verdict};

/// Multiplication of an `a`-digit by a `b`-digit integer, level by level
/// from 2×1 to 5×5 digits (named `2x1` … `5x5`), with the reasoning briefly
/// written out and the product on a last line `Answer: <number>`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Arith;

/// Digit counts of the factors, level 1 first.
const LEVELS: [(u32, u32); 8] = [(2, 1), (2, 2), (3, 2), (3, 3), (4, 3), (4, 4), (5, 4), (5, 5)];

impl Arith {
    /// Name of the family in specs.
    pub const NAME: &'static str = "arith";

    /// Digit counts of the two factors at `level` (clamped to the levels).
    pub fn digits(level: u32) -> (u32, u32) {
        LEVELS[(level.clamp(1, LEVELS.len() as u32) - 1) as usize]
    }

    /// The question asking for `a * b`.
    pub fn question(a: u64, b: u64) -> String {
        format!("What is {a} * {b}? Think step by step briefly, then give the final answer on the last line as 'Answer: <number>'.")
    }
}

/// A uniformly random integer with exactly `digits` digits.
fn random_digits(rng: &mut StdRng, digits: u32) -> u64 {
    rng.gen_range(10u64.pow(digits - 1)..10u64.pow(digits))
}

impl TaskFamily for Arith {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn levels(&self) -> RangeInclusive<u32> {
        1..=LEVELS.len() as u32
    }

    fn level_name(&self, level: u32) -> String {
        let (a, b) = Self::digits(level);
        format!("{a}x{b}")
    }

    fn generate(&self, rng: &mut StdRng, level: u32) -> Problem {
        let (da, db) = Self::digits(level);
        let (a, b) = (random_digits(rng, da), random_digits(rng, db));
        Problem::user(Self::question(a, b), json!(a * b))
    }

    fn verify(&self, task: &Task, reply: &str) -> Verdict {
        verify_integer(reply, &task.gold)
    }

    fn reference_reply(&self, task: &Task) -> Option<String> {
        Some(format!("Answer: {}", task.gold))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two factors of a task's question.
    fn factors(task: &Task) -> (u64, u64) {
        let q = task.question().strip_prefix("What is ").unwrap();
        let (a, rest) = q.split_once(" * ").unwrap();
        (a.parse().unwrap(), rest.split_once('?').unwrap().0.parse().unwrap())
    }

    #[test]
    fn levels_have_their_digit_counts_and_the_product_as_gold() {
        for level in Arith.levels() {
            let (da, db) = Arith::digits(level);
            assert_eq!(Arith.parse_level(&Arith.level_name(level)), Some(level));
            for i in 0..50 {
                let task = Arith.task(level, 5, i);
                let (a, b) = factors(&task);
                assert_eq!((a.to_string().len() as u32, b.to_string().len() as u32), (da, db), "{}", task.question());
                assert_eq!(task.gold, json!(a * b));
                assert!(Arith.verify(&task, &format!("Answer: {}", a * b)).passed);
                assert!(!Arith.verify(&task, &format!("Answer: {}", a * b + 1)).passed);
            }
        }
        assert_eq!(Arith.level_name(5), "4x3");
        assert_eq!(Arith.task(99, 1, 0).level, 8, "levels are clamped");
    }

    #[test]
    fn task_sets_are_pinned() {
        // Changing these silently would change every task set and its seeds.
        let task = Arith.task(3, 1, 0);
        assert_eq!(task.id, 7_587_988_794_113_933_971);
        assert_eq!(factors(&task), (315, 22));
        assert_eq!(factors(&Arith.task(3, 1, 1)), (323, 80));
    }

    #[test]
    fn grouped_products_pass() {
        let task = Arith.task(8, 1, 0);
        let gold = task.gold.as_u64().unwrap();
        let grouped = gold.to_string().as_bytes().rchunks(3).rev().map(|c| std::str::from_utf8(c).unwrap()).collect::<Vec<_>>().join(",");
        assert!(grouped.contains(','));
        assert!(Arith.verify(&task, &format!("Work.\nAnswer: {grouped}")).passed);
    }
}
