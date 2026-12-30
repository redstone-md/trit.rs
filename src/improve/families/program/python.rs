//! `python`: writing a function, checked by running it.

use std::ops::RangeInclusive;

use rand::rngs::StdRng;
use serde::Deserialize;

use super::judge;
use super::sandbox::Sandbox;
use super::steps::Job;
use crate::improve::{Problem, Task, TaskFamily, Verdict};
use crate::Result;

/// Writing a Python function `solve(xs)` that does level-many steps to a
/// list of integers, half of the time ending in one number. The function is
/// run on eight lists in a container ([`TaskFamily::check`] fails if there
/// is no container engine); a reply passes when it holds one code block and
/// every result is right.
#[derive(Debug, Clone, Default)]
pub struct Python {
    sandbox: Sandbox,
}

impl Python {
    /// Name of the family in specs.
    pub const NAME: &'static str = "python";
}

impl TaskFamily for Python {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn levels(&self) -> RangeInclusive<u32> {
        1..=4
    }

    fn generate(&self, rng: &mut StdRng, level: u32) -> Problem {
        let job = Job::draw(rng, level as usize);
        let question = format!(
            "Write a Python function `solve(xs)` that takes a list of integers and does this, in order:\n{}\n\
             Without a step that returns a number, it returns the resulting list. Reply with the function alone, in one \
             Markdown code block.",
            job.request()
        );
        Problem::user(question, serde_json::to_value(&job).expect("a job serializes"))
    }

    /// [`TaskFamily::check`], a failed verdict where that is an error.
    fn verify(&self, task: &Task, reply: &str) -> Verdict {
        self.check(task, reply).unwrap_or_default()
    }

    fn check(&self, task: &Task, reply: &str) -> Result<Verdict> {
        let job = Job::deserialize(&task.gold)?;
        let inputs: Vec<&[i64]> = job.cases.iter().map(|c| c.input.as_slice()).collect();
        judge(&job, reply, |code| self.sandbox.solve(code, &inputs))
    }

    fn ready(&self) -> Result<()> {
        self.sandbox.ready()
    }

    fn reference_reply(&self, task: &Task) -> Option<String> {
        let job = Job::deserialize(&task.gold).ok()?;
        let body: String = job.steps.iter().map(|s| format!("    {}\n", s.fill(s.op.rule().python))).collect();
        Some(format!("```python\ndef solve(xs):\n{body}    return xs\n```"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_question_gives_the_steps_and_an_example() {
        let task = Python::default().task(3, 5, 0);
        let job = Job::deserialize(&task.gold).unwrap();
        for step in &job.steps {
            assert!(task.question().contains(&step.fill(step.op.rule().request)), "{}", task.question());
        }
        assert!(task.question().contains(&format!("becomes {}.", job.cases[0].output)));
    }

    #[test]
    fn replies_need_one_block_and_right_results() {
        let family = Python::default();
        let task = family.task(2, 5, 0);
        let right = family.reference_reply(&task).unwrap();
        let Ok(v) = family.check(&task, &format!("Here it is:\n{right}\nDone.")) else { return };
        assert!(v.passed && v.well_formed, "{v:?}");
        let v = family.check(&task, "```python\ndef solve(xs):\n    return xs\n```").unwrap();
        assert!(!v.passed && v.well_formed && !v.lenient, "{v:?}");
        let v = family.check(&task, &format!("```\nfirst try\n```\n{right}")).unwrap();
        assert!(!v.passed && !v.well_formed && v.lenient, "{v:?}");
        let v = family.check(&task, "I cannot.").unwrap();
        assert_eq!(v, Verdict::default());
    }
}
