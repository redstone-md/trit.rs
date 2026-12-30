//! The steps programs are asked for: operations on a list of integers.

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::Rng;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// An operation on a list of integers. The last four give one number, the
/// others a list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Op {
    Even,
    Odd,
    Above,
    Below,
    Multiple,
    Add,
    Times,
    Square,
    Negate,
    Remainder,
    Reverse,
    Ascending,
    Descending,
    Unique,
    First,
    Last,
    Skip,
    Totals,
    Gaps,
    Sum,
    Count,
    Largest,
    Smallest,
}

/// What an [`Op`] is called and how it is explained.
pub(super) struct Rule {
    pub(super) op: Op,
    /// Smallest and largest number the operation is given, if it takes one.
    pub(super) arg: Option<(i64, i64)>,
    /// What a task asks for (`{k}`: the number).
    pub(super) request: &'static str,
    /// What a manual says of it, in other words (`{k}`: the number).
    pub(super) entry: &'static str,
    /// A line of Python that does it to the list `xs`.
    pub(super) python: &'static str,
}

const fn rule(op: Op, arg: Option<(i64, i64)>, request: &'static str, entry: &'static str, python: &'static str) -> Rule {
    Rule { op, arg, request, entry, python }
}

/// Every operation, in the order of [`Op`].
pub(super) const RULES: [Rule; 23] = [
    rule(Op::Even, None, "keep only the even numbers", "drops every value that two does not divide", "xs = [x for x in xs if x % 2 == 0]"),
    rule(Op::Odd, None, "keep only the odd numbers", "drops every value that two divides", "xs = [x for x in xs if x % 2 != 0]"),
    rule(
        Op::Above,
        Some((0, 20)),
        "keep only the numbers greater than {k}",
        "drops every value up to and including {k}",
        "xs = [x for x in xs if x > {k}]",
    ),
    rule(
        Op::Below,
        Some((5, 30)),
        "keep only the numbers less than {k}",
        "drops every value from {k} upwards",
        "xs = [x for x in xs if x < {k}]",
    ),
    rule(
        Op::Multiple,
        Some((3, 7)),
        "keep only the multiples of {k}",
        "drops every value that {k} does not divide",
        "xs = [x for x in xs if x % {k} == 0]",
    ),
    rule(Op::Add, Some((2, 20)), "add {k} to every number", "raises each value by {k}", "xs = [x + {k} for x in xs]"),
    rule(Op::Times, Some((2, 9)), "multiply every number by {k}", "makes each value {k} times as large", "xs = [x * {k} for x in xs]"),
    rule(Op::Square, None, "square every number", "multiplies each value by itself", "xs = [x * x for x in xs]"),
    rule(Op::Negate, None, "change the sign of every number", "turns each value into its opposite", "xs = [-x for x in xs]"),
    rule(
        Op::Remainder,
        Some((3, 9)),
        "replace every number by its remainder modulo {k} (from 0 to {k} - 1)",
        "leaves of each value what remains after division by {k}, never below zero",
        "xs = [x % {k} for x in xs]",
    ),
    rule(Op::Reverse, None, "reverse the list", "turns the list around: the last value comes first", "xs = xs[::-1]"),
    rule(Op::Ascending, None, "sort the numbers from smallest to largest", "puts the values in rising order", "xs = sorted(xs)"),
    rule(
        Op::Descending,
        None,
        "sort the numbers from largest to smallest",
        "puts the values in falling order",
        "xs = sorted(xs, reverse=True)",
    ),
    rule(
        Op::Unique,
        None,
        "remove duplicates, keeping the first occurrence of each number",
        "drops a value that already came earlier in the list",
        "xs = list(dict.fromkeys(xs))",
    ),
    rule(Op::First, Some((2, 5)), "keep only the first {k} numbers", "cuts the list off after {k} values", "xs = xs[:{k}]"),
    rule(Op::Last, Some((2, 5)), "keep only the last {k} numbers", "drops everything but the final {k} values", "xs = xs[-{k}:]"),
    rule(Op::Skip, Some((1, 3)), "remove the first {k} numbers", "leaves out the opening {k} values", "xs = xs[{k}:]"),
    rule(
        Op::Totals,
        None,
        "replace every number by the sum of all numbers up to and including it",
        "gives the running total at each place",
        "xs = [sum(xs[:i + 1]) for i in range(len(xs))]",
    ),
    rule(
        Op::Gaps,
        None,
        "replace the list by the differences between neighbours (each number minus the one before it)",
        "gives how much each value rose over the previous one, so one value fewer",
        "xs = [b - a for a, b in zip(xs, xs[1:])]",
    ),
    rule(
        Op::Sum,
        None,
        "return the sum of the numbers (0 if there are none)",
        "gives all values added up, 0 for an empty list",
        "xs = sum(xs)",
    ),
    rule(Op::Count, None, "return how many numbers are left", "gives the length of the list", "xs = len(xs)"),
    rule(
        Op::Largest,
        None,
        "return the largest number (0 if there are none)",
        "gives the highest value, 0 for an empty list",
        "xs = max(xs, default=0)",
    ),
    rule(
        Op::Smallest,
        None,
        "return the smallest number (0 if there are none)",
        "gives the lowest value, 0 for an empty list",
        "xs = min(xs, default=0)",
    ),
];

impl Op {
    pub(super) fn rule(self) -> &'static Rule {
        &RULES[self as usize]
    }

    /// It gives one number, so that nothing can follow.
    pub(super) fn folds(self) -> bool {
        self as usize >= Op::Sum as usize
    }
}

/// An operation and the number it is given (0 if it takes none).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Step {
    pub(super) op: Op,
    #[serde(default)]
    pub(super) k: i64,
}

/// What a step gives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Data {
    List(Vec<i64>),
    Number(i64),
}

impl Data {
    pub(super) fn json(&self) -> Value {
        match self {
            Self::List(xs) => json!(xs),
            Self::Number(n) => json!(n),
        }
    }
}

impl Step {
    fn draw(rng: &mut StdRng, op: Op) -> Self {
        Self { op, k: op.rule().arg.map_or(0, |(from, to)| rng.gen_range(from..=to)) }
    }

    /// `text` with the step's number in place of `{k}`.
    pub(super) fn fill(&self, text: &str) -> String {
        text.replace("{k}", &self.k.to_string())
    }

    /// The step done to `xs`; `None` if a number grows out of range.
    pub(super) fn apply(&self, xs: &[i64]) -> Option<Data> {
        let k = self.k;
        let keep = |test: &dyn Fn(i64) -> bool| Some(xs.iter().copied().filter(|&x| test(x)).collect());
        let map = |change: &dyn Fn(i64) -> Option<i64>| xs.iter().map(|&x| change(x)).collect::<Option<Vec<i64>>>();
        let sum = |xs: &[i64]| xs.iter().try_fold(0i64, |a, &x| a.checked_add(x));
        let count = usize::try_from(k).unwrap_or(0).min(xs.len());
        let list = match self.op {
            Op::Even => keep(&|x| x % 2 == 0),
            Op::Odd => keep(&|x| x % 2 != 0),
            Op::Above => keep(&|x| x > k),
            Op::Below => keep(&|x| x < k),
            Op::Multiple => keep(&|x| x.checked_rem(k) == Some(0)),
            Op::Add => map(&|x| x.checked_add(k)),
            Op::Times => map(&|x| x.checked_mul(k)),
            Op::Square => map(&|x| x.checked_mul(x)),
            Op::Negate => map(&|x| x.checked_neg()),
            Op::Remainder => map(&|x| x.checked_rem_euclid(k)),
            Op::Reverse => Some(xs.iter().rev().copied().collect()),
            Op::Ascending | Op::Descending => {
                let mut sorted = xs.to_vec();
                sorted.sort_unstable();
                if self.op == Op::Descending {
                    sorted.reverse();
                }
                Some(sorted)
            }
            Op::Unique => Some(xs.iter().enumerate().filter(|(i, x)| !xs[..*i].contains(x)).map(|(_, &x)| x).collect()),
            Op::First => Some(xs[..count].to_vec()),
            Op::Last => Some(xs[xs.len() - count..].to_vec()),
            Op::Skip => Some(xs[count..].to_vec()),
            Op::Totals => (1..=xs.len()).map(|n| sum(&xs[..n])).collect(),
            Op::Gaps => xs.windows(2).map(|w| w[1].checked_sub(w[0])).collect(),
            Op::Sum => return sum(xs).map(Data::Number),
            Op::Count => return Some(Data::Number(xs.len() as i64)),
            Op::Largest => return Some(Data::Number(xs.iter().copied().max().unwrap_or(0))),
            Op::Smallest => return Some(Data::Number(xs.iter().copied().min().unwrap_or(0))),
        };
        list.map(Data::List)
    }
}

/// `steps` done to `xs` in order; `None` if a step follows one that gives a
/// number, or a number grows out of range.
pub(super) fn run(steps: &[Step], xs: &[i64]) -> Option<Data> {
    steps.iter().try_fold(Data::List(xs.to_vec()), |data, step| match data {
        Data::List(xs) => step.apply(&xs),
        Data::Number(_) => None,
    })
}

/// A list a program is run on, and what must come out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Case {
    pub(super) input: Vec<i64>,
    pub(super) output: Value,
}

/// Steps to program, and the cases that check a program.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Job {
    pub(super) steps: Vec<Step>,
    pub(super) cases: Vec<Case>,
}

/// Lists a program is run on, besides the empty one.
const CASES: usize = 7;

impl Job {
    /// `n` different steps that give a list, half of the time followed by one
    /// that gives a number. Every step changes what comes out of some case,
    /// so that a program without it fails.
    pub(super) fn draw(rng: &mut StdRng, n: usize) -> Self {
        let (folds, lists): (Vec<Op>, Vec<Op>) = RULES.iter().map(|r| r.op).partition(|op| op.folds());
        loop {
            let mut ops: Vec<Op> = lists.choose_multiple(rng, n).copied().collect();
            if rng.gen_bool(0.5) {
                ops.extend(folds.choose(rng));
            }
            let steps: Vec<Step> = ops.into_iter().map(|op| Step::draw(rng, op)).collect();
            let inputs = (0..CASES).map(|_| draw_list(rng)).chain([Vec::new()]);
            let cases: Option<Vec<Case>> = inputs.map(|input| run(&steps, &input).map(|out| Case { input, output: out.json() })).collect();
            let Some(cases) = cases else { continue };
            let job = Self { steps, cases };
            let without = |i: usize| job.steps.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, s)| *s).collect::<Vec<_>>();
            if (0..job.steps.len()).all(|i| !job.passes(|xs| run(&without(i), xs))) {
                return job;
            }
        }
    }

    /// Whether `program` gives the right output in every case.
    pub(super) fn passes(&self, program: impl Fn(&[i64]) -> Option<Data>) -> bool {
        self.cases.iter().all(|c| program(&c.input).is_some_and(|out| out.json() == c.output))
    }

    /// The steps as a numbered list, and an example.
    pub(super) fn request(&self) -> String {
        let mut out = String::new();
        for (i, step) in self.steps.iter().enumerate() {
            out += &format!("{}. {}\n", i + 1, step.fill(step.op.rule().request));
        }
        let shown = &self.cases[0];
        out + &format!("For example, {} becomes {}.", json!(shown.input), shown.output)
    }
}

/// A list of 6 to 10 numbers from -20 to 50, some of them equal.
fn draw_list(rng: &mut StdRng) -> Vec<i64> {
    let mut xs: Vec<i64> = (0..rng.gen_range(5..=8)).map(|_| rng.gen_range(-20..=50)).collect();
    for _ in 0..rng.gen_range(1..=2) {
        let again = xs[rng.gen_range(0..xs.len())];
        xs.insert(rng.gen_range(0..=xs.len()), again);
    }
    xs
}

/// The contents of the fenced code blocks of `reply`. A block that is not
/// closed is none.
pub(super) fn code_blocks(reply: &str) -> Vec<String> {
    let (mut blocks, mut open) = (Vec::new(), None::<String>);
    for line in reply.lines() {
        let fence = line.trim_start().starts_with("```");
        match (&mut open, fence) {
            (None, true) => open = Some(String::new()),
            (None, false) => {}
            (Some(_), true) => blocks.extend(open.take()),
            (Some(code), false) => {
                code.push_str(line);
                code.push('\n');
            }
        }
    }
    blocks
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;

    use super::*;

    fn apply(op: Op, k: i64, xs: &[i64]) -> Value {
        Step { op, k }.apply(xs).unwrap().json()
    }

    #[test]
    fn rules_are_in_the_order_of_the_operations() {
        for (i, rule) in RULES.iter().enumerate() {
            assert_eq!(rule.op as usize, i);
            for text in [rule.request, rule.entry, rule.python] {
                assert_eq!(text.contains("{k}"), rule.arg.is_some(), "{text}");
            }
        }
    }

    #[test]
    fn steps_do_what_they_say() {
        let xs = [4, -3, 7, 4, 10];
        for (op, k, want) in [
            (Op::Even, 0, json!([4, 4, 10])),
            (Op::Odd, 0, json!([-3, 7])),
            (Op::Above, 4, json!([7, 10])),
            (Op::Below, 4, json!([-3])),
            (Op::Multiple, 3, json!([-3])),
            (Op::Add, 2, json!([6, -1, 9, 6, 12])),
            (Op::Times, 2, json!([8, -6, 14, 8, 20])),
            (Op::Square, 0, json!([16, 9, 49, 16, 100])),
            (Op::Negate, 0, json!([-4, 3, -7, -4, -10])),
            (Op::Remainder, 5, json!([4, 2, 2, 4, 0])),
            (Op::Reverse, 0, json!([10, 4, 7, -3, 4])),
            (Op::Ascending, 0, json!([-3, 4, 4, 7, 10])),
            (Op::Descending, 0, json!([10, 7, 4, 4, -3])),
            (Op::Unique, 0, json!([4, -3, 7, 10])),
            (Op::First, 2, json!([4, -3])),
            (Op::Last, 2, json!([4, 10])),
            (Op::Skip, 3, json!([4, 10])),
            (Op::Totals, 0, json!([4, 1, 8, 12, 22])),
            (Op::Gaps, 0, json!([-7, 10, -3, 6])),
            (Op::Sum, 0, json!(22)),
            (Op::Count, 0, json!(5)),
            (Op::Largest, 0, json!(10)),
            (Op::Smallest, 0, json!(-3)),
        ] {
            assert_eq!(apply(op, k, &xs), want, "{op:?}");
        }
        assert_eq!(apply(Op::First, 9, &xs), json!(xs));
        assert_eq!(apply(Op::Largest, 0, &[]), json!(0));
        assert_eq!(Step { op: Op::Square, k: 0 }.apply(&[i64::MAX]), None);
        assert_eq!(Step { op: Op::Remainder, k: 0 }.apply(&[1]), None);
    }

    #[test]
    fn every_step_of_a_job_matters() {
        let mut rng = StdRng::seed_from_u64(1);
        for n in 1..=4 {
            for _ in 0..50 {
                let job = Job::draw(&mut rng, n);
                assert!(job.passes(|xs| run(&job.steps, xs)));
                assert!(!job.passes(|xs| Some(Data::List(xs.to_vec()))));
                assert!(!job.passes(|xs| run(&job.steps[1..], xs)));
                assert!(job.steps.len() == n || (job.steps.len() == n + 1 && job.steps[n].op.folds()));
            }
        }
    }

    #[test]
    fn nothing_follows_a_number() {
        let (sum, even) = (Step { op: Op::Sum, k: 0 }, Step { op: Op::Even, k: 0 });
        assert_eq!(run(&[sum, even], &[1, 2]), None);
        assert_eq!(run(&[even, sum], &[1, 2]), Some(Data::Number(2)));
    }

    #[test]
    fn code_blocks_are_the_closed_fences() {
        assert_eq!(code_blocks("Here:\n```python\na\n  b\n```\nDone."), ["a\n  b\n"]);
        assert_eq!(code_blocks("```\na\n```\n```\nb\n```"), ["a\n", "b\n"]);
        assert!(code_blocks("no code").is_empty() && code_blocks("```\ncut").is_empty());
    }
}
