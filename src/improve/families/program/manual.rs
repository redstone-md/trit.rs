//! `manual`: programming in a language known only from the prompt's manual.

mod language;

use std::ops::RangeInclusive;

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use self::language::Language;
use super::judge;
use super::steps::{run, Job, Op, RULES};
use crate::improve::{derive_seed, name_hash, Problem, Task, TaskFamily, Verdict};

/// Writing a program in a small language made up for the task: its words
/// and its syntax are drawn at random, so that only the manual in the prompt
/// tells them. What is learned from such tasks is to work from a manual, not
/// a language. Levels `page1` to `page3` ask for 1 to 3 steps (and maybe a
/// final number) and give the syntax with the instructions needed, among a
/// few others; `book1` to `book3` ask for the same programs and give the
/// whole manual; `bare2` gives none, to show what guessing is worth. Programs
/// are run by an interpreter built into trit.
#[derive(Debug, Clone, Copy, Default)]
pub struct Manual;

/// How much of the manual a prompt holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Given {
    Nothing,
    Page,
    Book,
}

/// The levels, numbered from 1: name, steps and what is given.
const LEVELS: [(&str, usize, Given); 7] = [
    ("bare2", 2, Given::Nothing),
    ("page1", 1, Given::Page),
    ("page2", 2, Given::Page),
    ("page3", 3, Given::Page),
    ("book1", 1, Given::Book),
    ("book2", 2, Given::Book),
    ("book3", 3, Given::Book),
];
/// Instructions a page explains besides those needed.
const OTHERS: usize = 3;

/// What a reply is checked against.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Gold {
    language: Language,
    job: Job,
}

impl Manual {
    /// Name of the family in specs.
    pub const NAME: &'static str = "manual";
}

/// The level numbered `level`, clamped to the levels.
fn level_of(level: u32) -> (&'static str, usize, Given) {
    LEVELS[(level.clamp(1, LEVELS.len() as u32) - 1) as usize]
}

impl TaskFamily for Manual {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn levels(&self) -> RangeInclusive<u32> {
        1..=LEVELS.len() as u32
    }

    fn level_name(&self, level: u32) -> String {
        level_of(level).0.to_string()
    }

    /// Names only: `manual:2` would read as "2 steps" but be `page1`.
    fn parse_level(&self, name: &str) -> Option<u32> {
        self.levels().find(|&l| self.level_name(l) == name)
    }

    fn generate(&self, rng: &mut StdRng, level: u32) -> Problem {
        let (_, steps, given) = level_of(level);
        let (language, job) = (Language::draw(rng), Job::draw(rng, steps));
        let manual = match given {
            Given::Nothing => String::new(),
            Given::Page => {
                let needed = |op: Op| job.steps.iter().any(|s| s.op == op);
                let others: Vec<Op> = RULES.iter().map(|r| r.op).filter(|&op| !needed(op)).collect();
                let others: Vec<Op> = others.choose_multiple(rng, OTHERS).copied().collect();
                language.manual(|op| needed(op) || others.contains(&op)) + "\n---\n\n"
            }
            Given::Book => language.manual(|_| true) + "\n---\n\n",
        };
        let question = format!(
            "{manual}Write a program in the {} language that takes a list of integers and does this, in order:\n{}\n\
             Reply with the program alone, in one Markdown code block.",
            language.name(),
            job.request()
        );
        Problem::user(question, serde_json::to_value(Gold { language, job }).expect("a gold value serializes"))
    }

    /// Levels of as many steps ask for the same programs in the same
    /// languages, so that what the manual is worth can be compared.
    fn task(&self, level: u32, seed: u64, index: u64) -> Task {
        let level = level.clamp(*self.levels().start(), *self.levels().end());
        let id = derive_seed(seed, &[name_hash(Self::NAME), level.into(), index]);
        let drawn = derive_seed(seed, &[name_hash("manual program"), level_of(level).1 as u64, index]);
        let problem = self.generate(&mut StdRng::seed_from_u64(drawn), level);
        Task { id, family: Self::NAME.to_string(), level, messages: problem.messages, gold: problem.gold }
    }

    fn verify(&self, task: &Task, reply: &str) -> Verdict {
        let Ok(Gold { language, job }) = Gold::deserialize(&task.gold) else { return Verdict::default() };
        let outputs = |program: &str| {
            let steps = language.parse(program);
            Ok(steps.map(|steps| job.cases.iter().map(|c| run(&steps, &c.input).map_or(Value::Null, |out| out.json())).collect()))
        };
        judge(&job, reply, outputs).unwrap_or_default()
    }

    fn reference_reply(&self, task: &Task) -> Option<String> {
        let Gold { language, job } = Gold::deserialize(&task.gold).ok()?;
        Some(format!("```\n{}\n```", language.write(&job.steps)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gold(task: &Task) -> Gold {
        Gold::deserialize(&task.gold).unwrap()
    }

    fn level(name: &str) -> u32 {
        Manual.parse_level(name).unwrap()
    }

    #[test]
    fn levels_of_as_many_steps_ask_for_the_same_programs() {
        for index in 0..20 {
            let [bare, page, book] = ["bare2", "page2", "book2"].map(|name| Manual.task(level(name), 4, index));
            assert_eq!((gold(&bare), gold(&page)), (gold(&page), gold(&book)));
            assert!(bare.question().len() < page.question().len() && page.question().len() < book.question().len());
            assert!(page.question().ends_with(bare.question()) && book.question().ends_with(bare.question()));
        }
        assert_ne!(gold(&Manual.task(level("page2"), 4, 0)).language, gold(&Manual.task(level("page2"), 4, 1)).language);
    }

    #[test]
    fn a_page_explains_what_is_needed_and_a_book_everything() {
        for index in 0..20 {
            let page = Manual.task(level("page3"), 4, index);
            let Gold { language, job } = gold(&page);
            let explained = |task: &Task| RULES.iter().filter(|r| task.question().contains(&language.entry(r.op))).count();
            assert_eq!(explained(&page), job.steps.len() + OTHERS);
            assert!(job.steps.iter().all(|s| page.question().contains(&language.entry(s.op))));
            assert_eq!(explained(&Manual.task(level("book3"), 4, index)), RULES.len());
        }
    }

    #[test]
    fn other_programs_that_do_the_same_pass() {
        let task = Manual.task(level("page1"), 4, 0);
        let Gold { language, job } = gold(&task);
        let negate = super::super::steps::Step { op: Op::Negate, k: 0 };
        let program = [&[negate, negate][..], &job.steps[..]].concat();
        let v = Manual.verify(&task, &format!("```\n{}\n```", language.write(&program)));
        assert!(v.passed, "{v:?}");
        let v = Manual.verify(&task, &format!("```\n{}\n```", language.write(&[negate])));
        assert!(!v.passed && v.well_formed, "{v:?}");
        assert_eq!(Manual.verify(&task, "```python\ndef solve(xs): return xs\n```"), Verdict::default());
    }
}
