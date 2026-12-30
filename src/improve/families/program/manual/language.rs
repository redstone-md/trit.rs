//! The made-up languages, their manuals and their programs.

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::super::steps::{Op, Step, RULES};

/// What stands between two instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Between {
    Line,
    Bar,
    Arrow,
}

/// How an instruction is given its number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Number {
    After,
    Before,
    Brackets,
    Colon,
}

/// A language: a word for every operation, and how words are put together.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Language {
    name: String,
    /// The word of each [`Op`], in their order.
    words: Vec<String>,
    between: Between,
    number: Number,
}

const STARTS: [&str; 20] = ["b", "br", "d", "dr", "f", "fl", "g", "gr", "k", "kl", "l", "m", "n", "p", "pl", "r", "sk", "t", "v", "z"];
const VOWELS: [&str; 5] = ["a", "e", "i", "o", "u"];
const ENDS: [&str; 8] = ["k", "l", "m", "n", "p", "r", "sh", "x"];

/// The chapters of a manual on instructions: title, first and last operation.
const CHAPTERS: [(&str, Op, Op); 5] = [
    ("Choosing values", Op::Even, Op::Multiple),
    ("Changing values", Op::Add, Op::Remainder),
    ("Order and parts of the list", Op::Reverse, Op::Skip),
    ("Neighbours", Op::Totals, Op::Gaps),
    ("Ending with one number", Op::Sum, Op::Smallest),
];
/// The list and the number that the manual's examples use.
const SHOWN: ([i64; 7], i64) = ([7, 4, 7, -2, 9, 3, 6], 3);

/// A word that means nothing: `flomak`, `zerush`.
fn draw_word(rng: &mut StdRng) -> String {
    let mut pick = |parts: &[&'static str]| *parts.choose(rng).expect("not empty");
    [pick(&STARTS), pick(&VOWELS), pick(&STARTS), pick(&VOWELS), pick(&ENDS)].concat()
}

/// `xs` as a manual writes a list.
fn list(xs: &serde_json::Value) -> String {
    xs.to_string().replace(',', ", ")
}

impl Language {
    pub(super) fn draw(rng: &mut StdRng) -> Self {
        let mut words: Vec<String> = Vec::new();
        while words.len() <= RULES.len() {
            let word = draw_word(rng);
            if !words.contains(&word) {
                words.push(word);
            }
        }
        let name = words.pop().expect("one more than the operations");
        Self {
            name: name[..1].to_uppercase() + &name[1..],
            words,
            between: *[Between::Line, Between::Bar, Between::Arrow].choose(rng).expect("not empty"),
            number: *[Number::After, Number::Before, Number::Brackets, Number::Colon].choose(rng).expect("not empty"),
        }
    }

    pub(super) fn name(&self) -> &str {
        &self.name
    }

    /// The instruction for `op`, given `number` if it takes one.
    fn instruction(&self, op: Op, number: &str) -> String {
        let word = &self.words[op as usize];
        match (op.rule().arg, self.number) {
            (None, _) => word.clone(),
            (_, Number::After) => format!("{word} {number}"),
            (_, Number::Before) => format!("{number} {word}"),
            (_, Number::Brackets) => format!("{word}({number})"),
            (_, Number::Colon) => format!("{word}:{number}"),
        }
    }

    /// The program that does `steps`.
    pub(super) fn write(&self, steps: &[Step]) -> String {
        let instructions: Vec<String> = steps.iter().map(|s| self.instruction(s.op, &s.k.to_string())).collect();
        instructions.join(match self.between {
            Between::Line => "\n",
            Between::Bar => " | ",
            Between::Arrow => " -> ",
        })
    }

    /// The steps of `program`; `None` if it is not written in this language.
    pub(super) fn parse(&self, program: &str) -> Option<Vec<Step>> {
        let program = program.trim();
        let instructions: Vec<&str> = match self.between {
            Between::Line => program.lines().filter(|l| !l.trim().is_empty()).collect(),
            Between::Bar => program.split('|').collect(),
            Between::Arrow => program.split("->").collect(),
        };
        let steps: Option<Vec<Step>> = instructions.into_iter().map(|text| self.parse_instruction(text.trim())).collect();
        steps.filter(|s| !s.is_empty())
    }

    fn parse_instruction(&self, text: &str) -> Option<Step> {
        let (word, number) = match self.number {
            _ if self.words.iter().any(|w| w == text) => (text, None),
            Number::After => text.split_once(char::is_whitespace).map(|(w, n)| (w, Some(n)))?,
            Number::Before => text.rsplit_once(char::is_whitespace).map(|(n, w)| (w, Some(n)))?,
            Number::Brackets => text.strip_suffix(')')?.split_once('(').map(|(w, n)| (w, Some(n)))?,
            Number::Colon => text.split_once(':').map(|(w, n)| (w, Some(n)))?,
        };
        let op = RULES[self.words.iter().position(|w| w == word.trim_end())?].op;
        let k = number.map(|n| n.trim().parse().ok()).unwrap_or(Some(0))?;
        (op.rule().arg.is_some() == number.is_some()).then_some(Step { op, k })
    }

    /// What the manual says of `op`: its instruction, what that does, and an
    /// example.
    pub(super) fn entry(&self, op: Op) -> String {
        let (shown, k) = SHOWN;
        let step = Step { op, k };
        let out = step.apply(&shown).expect("small numbers").json();
        format!(
            "- `{}` {}. `{}` makes {} of {}.\n",
            self.instruction(op, "n"),
            op.rule().entry.replace("{k}", "n"),
            self.instruction(op, &k.to_string()),
            list(&out),
            list(&json!(shown)),
        )
    }

    /// The manual: how programs are written, then the instructions that
    /// `explained` picks.
    pub(super) fn manual(&self, explained: impl Fn(Op) -> bool) -> String {
        let name = &self.name;
        let between = match self.between {
            Between::Line => "Each instruction stands on a line of its own.",
            Between::Bar => "Instructions are separated by a bar, `|`.",
            Between::Arrow => "Instructions are separated by an arrow, `->`.",
        };
        let number = match self.number {
            Number::After => "after its word, separated by a space",
            Number::Before => "before its word, separated by a space",
            Number::Brackets => "after its word, in round brackets",
            Number::Colon => "after its word and a colon, without a space",
        };
        let example = Self { words: vec!["WORD".into(); RULES.len()], ..self.clone() };
        let mut text = format!(
            "# The {name} language\n\n## How programs are written\n\nA {name} program is a chain of instructions. The first one \
             works on the list that the program is given, every other one on what the instruction before it gave. What the last \
             one gives is the result. {between} An instruction is one word; some take a number, written {number}. A program holds \
             nothing else: the list is not written in it.\n\nA program of two instructions, the first of them with the number 2, looks like this, with the words of the instructions in place of WORD:\n\n```\n{}\n```\n",
            example.write(&[Step { op: Op::Times, k: 2 }, Step { op: Op::Reverse, k: 0 }]),
        );
        for (title, first, last) in CHAPTERS {
            let entries: String =
                RULES[first as usize..=last as usize].iter().filter(|r| explained(r.op)).map(|r| self.entry(r.op)).collect();
            if !entries.is_empty() {
                text += &format!("\n## {title}\n\n{entries}");
            }
        }
        text
    }
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;

    use super::*;

    const SKIP: Step = Step { op: Op::Skip, k: 2 };
    const SUM: Step = Step { op: Op::Sum, k: 0 };

    /// A language with this syntax.
    fn language(between: Between, number: Number) -> Language {
        Language { between, number, ..Language::draw(&mut StdRng::seed_from_u64(1)) }
    }

    #[test]
    fn programs_are_read_back_in_every_syntax() {
        for between in [Between::Line, Between::Bar, Between::Arrow] {
            for number in [Number::After, Number::Before, Number::Brackets, Number::Colon] {
                let l = language(between, number);
                let steps: Vec<Step> = RULES.iter().map(|r| Step { op: r.op, k: r.arg.map_or(0, |(_, to)| to) }).collect();
                assert_eq!(l.parse(&l.write(&steps)), Some(steps), "{between:?} {number:?}");
            }
        }
    }

    #[test]
    fn programs_in_another_syntax_are_refused() {
        let l = language(Between::Bar, Number::Brackets);
        let (skip, sum) = (&l.words[Op::Skip as usize], &l.words[Op::Sum as usize]);
        assert_eq!(l.parse(&format!("{skip}(2)|\n {sum}")), Some(vec![SKIP, SUM]));
        for bad in
            ["", "|", &format!("{skip}(2)\n{sum}"), &format!("{skip} 2"), skip, &format!("{sum}(2)"), &format!("{skip}(x)"), "nonsense"]
        {
            assert_eq!(l.parse(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn the_chapters_hold_every_operation_once() {
        let l = language(Between::Line, Number::After);
        let book = l.manual(|_| true);
        assert!(RULES.iter().all(|r| book.matches(&l.entry(r.op)).count() == 1), "{book}");
    }

    #[test]
    fn words_differ() {
        for seed in 0..50 {
            let l = Language::draw(&mut StdRng::seed_from_u64(seed));
            let unique: std::collections::HashSet<&String> = l.words.iter().collect();
            assert_eq!(unique.len(), RULES.len());
        }
    }
}
