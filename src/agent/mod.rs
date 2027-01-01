//! An agent: a model that works on a project with tools, step by step, until
//! the task is done ([`Agent::run`]; `trit agent`).
//!
//! Every step is a reply of the model ([`Voice`]). The calls in it are made
//! ([`Toolbox`]: files of the project, and commands in containers without
//! network), and their results start the next step. A reply without calls
//! ends the task, unless the command that checks it fails: then its output
//! is the next message, and the work goes on.

mod memory;
mod shell;
mod tools;
mod voice;
mod workspace;

pub use shell::{Ran, Shell};
pub use tools::Toolbox;
pub use voice::{Input, ModelVoice, Reply, ReplyEvent, Voice};
pub use workspace::Workspace;

use crate::inference::GenerationStats;
use crate::Result;

/// What the model is told before the task.
pub const SYSTEM: &str =
    "You are a coding agent. You work on a project with the given tools, step by step: look at the files that matter, \
change them, and run the tests or the program to see that it works. Commands run in the project's directory, without network. Paths are \
relative to it. Files in /tmp stay between commands and are not part of the project: try things out there. Make the smallest change that does what is asked. When the task is done and checked, answer with a short summary and no \
tool call.";

/// How often the same call may give the same result before the task is given up.
const REPEATS: usize = 4;

/// How a task ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    /// The model said that it is done, and the check passed if there is one.
    Done,
    /// The steps were used up.
    Steps,
    /// The context was full.
    Context,
    /// The model made the same call over and over.
    Stuck,
    /// The observer stopped it.
    Stopped,
}

/// What came of a task.
#[derive(Debug, Clone)]
pub struct Outcome {
    pub end: End,
    /// The model's last words.
    pub answer: String,
    /// Replies of the model.
    pub steps: usize,
    pub stats: GenerationStats,
}

/// What an observer of [`Agent::run`] is told.
#[derive(Debug)]
pub enum Event<'e> {
    /// A part of a reply, as the model writes it.
    Reply(&'e ReplyEvent),
    /// A reply is complete.
    Replied(&'e Reply),
    /// What a call gave.
    Result(&'e str),
    /// What the command that checks the task did.
    Checked(&'e Ran),
}

/// A model at work on a project.
pub struct Agent<V> {
    pub voice: V,
    pub toolbox: Toolbox,
    /// Most replies for a task.
    pub max_steps: usize,
    /// A command that succeeds once a task is done.
    pub check: Option<String>,
}

impl<V: Voice> Agent<V> {
    /// Work on `task`, telling `observe` of every event; it may return
    /// `false` to stop. Fails if the model does, or no command can run.
    pub fn run(&mut self, task: &str, mut observe: impl FnMut(Event<'_>) -> bool) -> Result<Outcome> {
        // Told at once, so that the work fits what will check it.
        let checked = self.check.as_ref().map(|check| format!("\n\nThe task is done once `{check}` succeeds."));
        let mut input = Input::User(format!("{}{}", task.trim_end(), checked.unwrap_or_default()));
        let mut outcome = Outcome { end: End::Steps, answer: String::new(), steps: 0, stats: GenerationStats::default() };
        let mut last = (Vec::new(), 0);
        while outcome.steps < self.max_steps {
            let mut more = true;
            let reply = self.voice.reply(&input, &mut |e| {
                more = more && observe(Event::Reply(e));
                more
            })?;
            let Some(reply) = reply else { return Ok(Outcome { end: End::Context, ..outcome }) };
            outcome.steps += 1;
            outcome.stats = GenerationStats::total([&outcome.stats, &reply.stats]);
            outcome.answer.clone_from(&reply.parsed.content);
            if !(observe(Event::Replied(&reply)) && more) {
                return Ok(Outcome { end: End::Stopped, ..outcome });
            }
            if reply.parsed.calls.is_empty() {
                if reply.cut_short {
                    input = Input::User("Your reply was cut off: it was too long. Go on in smaller steps.".into());
                    continue;
                }
                let Some(check) = &self.check else { return Ok(Outcome { end: End::Done, ..outcome }) };
                let ran = self.toolbox.shell.run(check)?;
                let go_on = observe(Event::Checked(&ran));
                if ran.succeeded() {
                    return Ok(Outcome { end: End::Done, ..outcome });
                }
                if !go_on {
                    return Ok(Outcome { end: End::Stopped, ..outcome });
                }
                input = Input::User(format!("The task is not done: `{check}` fails.\n{}", ran.describe()));
                continue;
            }
            let mut results = Vec::new();
            for (_, name, arguments) in &reply.parsed.calls {
                let result = self.toolbox.call(name, arguments)?;
                if !observe(Event::Result(&result)) {
                    return Ok(Outcome { end: End::Stopped, ..outcome });
                }
                results.push(result);
            }
            let step: Vec<_> = reply.parsed.calls.into_iter().map(|(_, name, arguments)| (name, arguments)).zip(results.clone()).collect();
            last = if last.0 == step { (step, last.1 + 1) } else { (step, 1) };
            match last.1 {
                REPEATS => return Ok(Outcome { end: End::Stuck, ..outcome }),
                1 => {}
                _ => results.iter_mut().for_each(|r| r.push_str("\n(The same call gave the same result before. Try something else.)")),
            }
            if let (Some(note), Some(last)) = (self.remaining(outcome.steps), results.last_mut()) {
                last.push_str(&note);
            }
            input = Input::Results(results);
        }
        Ok(outcome)
    }

    /// What to tell the model of the steps left after `steps`, halfway and near the end.
    fn remaining(&self, steps: usize) -> Option<String> {
        let left = self.max_steps - steps;
        let advice = match left {
            0 => return None,
            1..=3 => "Finish now, and leave the project in working order.",
            _ if steps == self.max_steps / 2 || steps == self.max_steps * 3 / 4 => {
                "If you have not changed the project yet, make the change now and refine it after."
            }
            _ => return None,
        };
        Some(format!("\n(Steps left: {left} of {}. {advice})", self.max_steps))
    }
}

#[cfg(all(test, unix))]
mod tests;
