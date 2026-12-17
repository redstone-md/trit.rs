//! `countdown`: reaching a target from given numbers, each used once.

mod expr;
#[cfg(test)]
mod solve;
#[cfg(test)]
mod tests;

use std::ops::RangeInclusive;

use rand::rngs::StdRng;
use rand::Rng;
use serde::Deserialize;
use serde_json::json;

use self::expr::{is_expression_char, parse_claim, Claim, EvalError, Expr, Op, Ratio};
use crate::improve::{answer_line, Problem, Task, TaskFamily, Verdict};

/// Writing an expression that equals a target, using each of the given
/// numbers exactly once with `+`, `-`, `*`, `/` and parentheses (also `−`,
/// `×`, `÷`), evaluated exactly: fractions along the way are fine. Level
/// `n` gives `n` numbers (see [`Countdown::rules`]); every task has a
/// solution, built before its target is picked. The expression goes on a
/// last line `Answer: <expression>` and may be followed by `= <number>`,
/// which must then be the target.
#[derive(Debug, Clone, Copy, Default)]
pub struct Countdown;

/// A level: how many numbers, the largest of them, and the targets.
struct Level {
    count: usize,
    max: u32,
    targets: RangeInclusive<u32>,
}

/// The levels, numbered by their count of numbers from [`FIRST`].
const LEVELS: [Level; 3] = [
    Level { count: 2, max: 100, targets: 10..=200 },
    Level { count: 3, max: 25, targets: 10..=100 },
    Level { count: 4, max: 25, targets: 10..=100 },
];
/// Number of the first level.
const FIRST: u32 = 2;
/// Random expressions tried on one draw of numbers for a target in range.
const TRIES: usize = 64;
/// Draws of numbers before giving up on a target in range.
const REDRAWS: usize = 16;

impl Countdown {
    /// Name of the family in specs.
    pub const NAME: &'static str = "countdown";

    /// How many numbers `level` (clamped to the levels) gives, the largest
    /// of them and the range of its targets.
    pub fn rules(level: u32) -> (usize, u32, RangeInclusive<u32>) {
        let l = &LEVELS[(level.clamp(FIRST, FIRST + LEVELS.len() as u32 - 1) - FIRST) as usize];
        (l.count, l.max, l.targets.clone())
    }

    /// The question asking for `target` from `numbers`, listed as given.
    pub fn question(numbers: &[u32], target: u32) -> String {
        let list: Vec<String> = numbers.iter().map(u32::to_string).collect();
        format!(
            "Write an expression that equals {target} using each of the numbers {} exactly once, with +, -, *, / and \
             parentheses. Think step by step briefly. The last line of your reply must be 'Answer: ' followed by the \
             expression alone, in plain text: no bold, no result, no period.",
            list.join(", ")
        )
    }
}

impl TaskFamily for Countdown {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn levels(&self) -> RangeInclusive<u32> {
        FIRST..=FIRST + LEVELS.len() as u32 - 1
    }

    fn generate(&self, rng: &mut StdRng, level: u32) -> Problem {
        let (count, max, targets) = Self::rules(level);
        let mut numbers = Vec::new();
        for _ in 0..REDRAWS {
            // Ascending, so that two orders of the same numbers are one prompt.
            numbers = (0..count).map(|_| rng.gen_range(1..=max)).collect();
            numbers.sort_unstable();
            for _ in 0..TRIES {
                let witness = Witness::combine(rng, &numbers);
                if let Some(target) = u32::try_from(witness.value).ok().filter(|t| targets.contains(t)) {
                    return problem(&numbers, target, &witness.text);
                }
            }
        }
        // Never seen in practice: the sum of the numbers drawn last.
        let sum = numbers.iter().map(|&n| Witness::number(n)).reduce(|a, b| Witness::apply(a, Op::Add, b)).expect("numbers");
        problem(&numbers, sum.value as u32, &sum.text)
    }

    fn verify(&self, task: &Task, reply: &str) -> Verdict {
        match Gold::deserialize(&task.gold) {
            Ok(gold) => gold.judge(reply),
            Err(_) => Verdict::default(),
        }
    }

    fn reference_reply(&self, task: &Task) -> Option<String> {
        task.gold.get("solution")?.as_str().map(|s| format!("Answer: {s}"))
    }
}

/// The task asking for `target` from `numbers`, `solution` one way there.
fn problem(numbers: &[u32], target: u32, solution: &str) -> Problem {
    Problem::user(Countdown::question(numbers, target), json!({"numbers": numbers, "target": target, "solution": solution}))
}

/// Precedence of a lone number: it never needs parentheses.
const ATOM: u8 = 3;

/// An expression built while generating a task, its value a positive
/// integer all along.
struct Witness {
    value: u64,
    text: String,
    precedence: u8,
}

impl Witness {
    fn number(n: u32) -> Self {
        Self { value: n.into(), text: n.to_string(), precedence: ATOM }
    }

    /// `a op b`, with the parentheses its operands need.
    fn apply(a: Self, op: Op, b: Self) -> Self {
        let value = match op {
            Op::Add => a.value + b.value,
            Op::Sub => a.value - b.value,
            Op::Mul => a.value * b.value,
            Op::Div => a.value / b.value,
        };
        let p = op.precedence();
        let wrap = |w: Self, parens: bool| if parens { format!("({})", w.text) } else { w.text };
        let (left, right) = (a.precedence < p, b.precedence < p || (b.precedence == p && matches!(op, Op::Sub | Op::Div)));
        let text = format!("{} {} {}", wrap(a, left), op.symbol(), wrap(b, right));
        Self { value, text, precedence: p }
    }

    /// A random expression using each of `numbers` once: two entries of
    /// the pool, the larger first, are replaced by one of the operations
    /// that keeps the value a positive integer, until one entry is left.
    fn combine(rng: &mut StdRng, numbers: &[u32]) -> Self {
        let mut pool: Vec<Self> = numbers.iter().map(|&n| Self::number(n)).collect();
        while pool.len() > 1 {
            // `u32` ranges: a `usize` one would draw differently on 32-bit targets.
            let len = pool.len() as u32;
            let i = rng.gen_range(0..len);
            let j = rng.gen_range(0..len - 1);
            let j = if j >= i { j + 1 } else { j };
            let (later, earlier) = (pool.remove(i.max(j) as usize), pool.remove(i.min(j) as usize));
            let (x, y) = if i > j { (later, earlier) } else { (earlier, later) };
            let (a, b) = if x.value >= y.value { (x, y) } else { (y, x) };
            let mut ops = vec![Op::Add];
            if a.value != b.value {
                ops.push(Op::Sub);
            }
            ops.push(Op::Mul);
            if b.value > 1 && a.value % b.value == 0 {
                ops.push(Op::Div);
            }
            let op = ops[rng.gen_range(0..ops.len() as u32) as usize];
            pool.push(Self::apply(a, op, b));
        }
        pool.pop().expect("at least one number")
    }
}

/// What a reply is checked against (other fields of the gold are ignored).
#[derive(Deserialize)]
struct Gold {
    numbers: Vec<u64>,
    target: u64,
}

impl Gold {
    /// Whether `expr` uses exactly the numbers and equals the target.
    fn solved_by(&self, expr: &Expr) -> bool {
        let mut numbers = self.numbers.clone();
        numbers.sort_unstable();
        expr.numbers() == numbers && expr.value() == Ok(Ratio::integer(self.target.into()))
    }

    /// The verdict on `reply`: well-formed when its answer line is an
    /// expression (with any stated result), passed when that solves the
    /// task and states the target or nothing.
    fn judge(&self, reply: &str) -> Verdict {
        let claim = answer_line(reply).and_then(parse_claim);
        let passed =
            claim.as_ref().is_some_and(|c| self.solved_by(&c.expr) && c.stated.is_none_or(|s| u64::try_from(s) == Ok(self.target)));
        Verdict { passed, well_formed: claim.is_some(), lenient: self.lenient(reply), answer: claim.as_ref().map(answer) }
    }

    /// Whether the last expression of `reply` solves the task, whatever
    /// surrounds it and whatever it states: that of the last line holding
    /// one, where a line's expression is that of its longest run of
    /// expression characters holding one (the later of two as long), bold
    /// markers (`**`) read as spaces.
    fn lenient(&self, reply: &str) -> bool {
        let line_expression = |line: &str| {
            let line = line.replace("**", " ");
            let runs = line.split(|c| !is_expression_char(c)).filter_map(|run| Some((run.chars().count(), run_expression(run)?)));
            runs.max_by_key(|(len, _)| *len).map(|(_, claim)| claim)
        };
        reply.lines().rev().find_map(line_expression).is_some_and(|claim| self.solved_by(&claim.expr))
    }
}

/// The longest end of `run` that starts at a digit or `(` and is a claim
/// of two numbers or more: `44 = (20 - 8) * 3 + 8` gives the part after `=`.
fn run_expression(run: &str) -> Option<Claim> {
    let starts = run.char_indices().filter(|&(_, c)| c.is_ascii_digit() || c == '(');
    starts.filter_map(|(at, _)| parse_claim(&run[at..])).find(|claim| claim.expr.numbers().len() >= 2)
}

/// What a claim comes to, for majority votes: its value and the numbers
/// it uses (`44 from 3 8 8 20`), and a stated result unless it is the
/// value (`45 from 3 8 8 20 = 44`). Every right claim gives the same.
fn answer(claim: &Claim) -> String {
    let value = claim.expr.value();
    let shown = match value {
        Ok(v) => v.to_string(),
        Err(EvalError::DivisionByZero) => "undefined".into(),
        Err(EvalError::Overflow) => "overflow".into(),
    };
    let numbers: Vec<String> = claim.expr.numbers().iter().map(u64::to_string).collect();
    let mut out = format!("{shown} from {}", numbers.join(" "));
    if let Some(stated) = claim.stated.filter(|&s| value != Ok(Ratio::integer(s.into()))) {
        out.push_str(&format!(" = {stated}"));
    }
    out
}
