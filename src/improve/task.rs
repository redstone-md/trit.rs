//! Tasks, the families that generate and verify them, and task set specs.

use std::ops::RangeInclusive;

use rand::rngs::StdRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::families;
use super::seed::{derive_seed, name_hash};
use super::verify::Verdict;
use crate::inference::{ChatMessage, Role};
use crate::{bail, Result};

/// A generated problem: the conversation to answer and its gold answer.
#[derive(Debug, Clone, PartialEq)]
pub struct Problem {
    /// The conversation to answer (system and user messages).
    pub messages: Vec<ChatMessage>,
    /// The right answer, as the family's verifier reads it.
    pub gold: Value,
}

impl Problem {
    /// A problem posed as a single user message.
    pub fn user(question: impl Into<String>, gold: Value) -> Self {
        Self { messages: vec![ChatMessage::new(Role::User, question)], gold }
    }

    /// A problem posed as a system message and a user message.
    pub fn with_system(system: impl Into<String>, question: impl Into<String>, gold: Value) -> Self {
        Self { messages: vec![ChatMessage::new(Role::System, system), ChatMessage::new(Role::User, question)], gold }
    }
}

/// A problem of a family's difficulty level, identified by the seed it was drawn from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Task {
    /// Seed the problem was drawn from (see [`TaskFamily::task`]).
    pub id: u64,
    /// [`TaskFamily::name`] of the family that verifies replies.
    pub family: String,
    /// Difficulty level (see [`TaskFamily::levels`]).
    pub level: u32,
    /// The conversation to answer (system and user messages).
    #[serde(with = "messages")]
    pub messages: Vec<ChatMessage>,
    /// The right answer, as the family's verifier reads it.
    pub gold: Value,
}

impl Task {
    /// Text of the last message: the question itself.
    pub fn question(&self) -> &str {
        self.messages.last().map_or("", |m| m.content.as_str())
    }

    /// The task answered with `reply` as a line of a supervised data set
    /// (`trit finetune --sft`): `{"messages": [...]}`.
    pub fn example(&self, reply: &str) -> Result<String> {
        #[derive(Serialize)]
        struct Example {
            #[serde(with = "messages")]
            messages: Vec<ChatMessage>,
        }
        let answer = ChatMessage::new(Role::Assistant, reply);
        let messages = self.messages.iter().cloned().chain([answer]).collect();
        Ok(serde_json::to_string(&Example { messages })?)
    }
}

/// A family of generated problems whose replies a deterministic verifier
/// checks, at difficulty levels numbered from [`TaskFamily::levels`].
pub trait TaskFamily: Send + Sync {
    /// Name used in specs (`arith:4x3`) and recorded in tasks.
    fn name(&self) -> &str;

    /// Difficulty levels, easiest first (a family of several forms may
    /// list a ladder per form).
    fn levels(&self) -> RangeInclusive<u32>;

    /// Draw a problem of `level` (clamped to [`TaskFamily::levels`]) from `rng`.
    fn generate(&self, rng: &mut StdRng, level: u32) -> Problem;

    /// Check a reply (the visible answer, without reasoning) to `task`.
    fn verify(&self, task: &Task, reply: &str) -> Verdict;

    /// [`TaskFamily::verify`], or an error where replies cannot be checked:
    /// for families that need something outside of trit. The
    /// self-improvement loop stops at one, as a reply not checked is not a
    /// wrong reply.
    fn check(&self, task: &Task, reply: &str) -> Result<Verdict> {
        Ok(self.verify(task, reply))
    }

    /// Fails if [`TaskFamily::check`] would for every reply: asked before a
    /// run, so that it does not end at its first reply.
    fn ready(&self) -> Result<()> {
        Ok(())
    }

    /// A reply to `task` that passes, if the family can write one: for
    /// tests and examples. The self-improvement loop never uses it.
    fn reference_reply(&self, task: &Task) -> Option<String> {
        let _ = task;
        None
    }

    /// Version of the family's tasks and verdicts. Raise it with any change
    /// that changes a generated task (a prompt byte or a gold value) or a
    /// verdict: a run initialised before then refuses to continue (its
    /// `base_eval.json` records the version, see [`BaseEval`](super::BaseEval)).
    fn version(&self) -> u32 {
        0
    }

    /// Name of `level` in specs and reports (default: its number).
    fn level_name(&self, level: u32) -> String {
        level.to_string()
    }

    /// The level named `name` ([`TaskFamily::level_name`]) or numbered `name`.
    fn parse_level(&self, name: &str) -> Option<u32> {
        self.levels().find(|&l| self.level_name(l) == name).or_else(|| name.parse().ok().filter(|l| self.levels().contains(l)))
    }

    /// Task `index` of `level` in the set drawn with `seed`: the same
    /// arguments always give the same task, with an id that is unique in
    /// practice across families, levels and indices.
    fn task(&self, level: u32, seed: u64, index: u64) -> Task {
        let level = level.clamp(*self.levels().start(), *self.levels().end());
        let id = derive_seed(seed, &[name_hash(self.name()), level.into(), index]);
        let problem = self.generate(&mut StdRng::seed_from_u64(id), level);
        Task { id, family: self.name().to_string(), level, messages: problem.messages, gold: problem.gold }
    }
}

/// A family and the levels to draw tasks from, written `name` (every level),
/// `name:level`, `name:from-to` or several of those joined by `+`
/// (`arith:2x2+4x3-5x4`), each level by name or number.
pub struct TaskSpec {
    /// The family to draw from.
    pub family: Box<dyn TaskFamily>,
    /// Its levels to draw from, in order, without repeats.
    pub levels: Vec<u32>,
}

impl TaskSpec {
    /// Parse a spec of a family known to [`families::by_name`].
    pub fn parse(spec: &str) -> Result<Self> {
        let (name, levels) = spec.split_once(':').map_or((spec, None), |(n, l)| (n, Some(l)));
        let Some(family) = families::by_name(name.trim()) else {
            bail!(Config, "unknown task family '{name}' (known: {})", families::names().join(", "))
        };
        let levels = match levels {
            None => family.levels().collect(),
            Some(text) => parse_levels(&*family, text)?,
        };
        Ok(Self { family, levels })
    }

    /// `n` tasks of each level, drawn with `seed` (level by level).
    pub fn tasks(&self, n: usize, seed: u64) -> Vec<Task> {
        self.levels.iter().flat_map(|&level| self.level_tasks(level, n, seed)).collect()
    }

    /// The first `n` tasks of `level` drawn with `seed`.
    pub fn level_tasks(&self, level: u32, n: usize, seed: u64) -> impl Iterator<Item = Task> + '_ {
        (0..n as u64).map(move |i| self.family.task(level, seed, i))
    }

    /// `family:level` label of one of the levels.
    pub fn label(&self, level: u32) -> String {
        format!("{}:{}", self.family.name(), self.family.level_name(level))
    }
}

/// The label of `family`'s `level` (e.g. `arith:3x2`) as the spec of
/// `family` among `specs` names it; by number for a family they lack.
pub fn level_label(specs: &[TaskSpec], family: &str, level: u32) -> String {
    match specs.iter().find(|s| s.family.name() == family) {
        Some(spec) => spec.label(level),
        None => format!("{family}:{level}"),
    }
}

/// Levels of `family` listed in `text` (see [`TaskSpec`]), in order, without repeats.
fn parse_levels(family: &dyn TaskFamily, text: &str) -> Result<Vec<u32>> {
    let level = |name: &str| {
        family.parse_level(name.trim()).ok_or_else(|| {
            let known: Vec<String> = family.levels().map(|l| family.level_name(l)).collect();
            crate::TritError::config(format!("{} has no level '{name}' (levels: {})", family.name(), known.join(", ")))
        })
    };
    let mut out = Vec::new();
    for part in text.split('+') {
        let range = match part.split_once('-') {
            Some((from, to)) => level(from)?..=level(to)?,
            None => level(part)?..=level(part)?,
        };
        if range.is_empty() {
            bail!(Config, "empty level range '{part}' of {}", family.name());
        }
        out.extend(range.filter(|l| !out.contains(l)).collect::<Vec<_>>());
    }
    Ok(out)
}

/// Messages as `[{"role": …, "content": …}]`.
mod messages {
    use serde::de::Error;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use crate::inference::{ChatMessage, Role};

    #[derive(Serialize, Deserialize)]
    struct Message {
        role: String,
        content: String,
    }

    pub fn serialize<S: Serializer>(messages: &[ChatMessage], s: S) -> Result<S::Ok, S::Error> {
        let plain: Vec<Message> =
            messages.iter().map(|m| Message { role: m.role.name().to_string(), content: m.content.clone() }).collect();
        plain.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<ChatMessage>, D::Error> {
        Vec::<Message>::deserialize(d)?
            .into_iter()
            .map(|m| match Role::parse(&m.role) {
                Some(role) => Ok(ChatMessage::new(role, m.content)),
                None => Err(D::Error::custom(format!("unknown role '{}'", m.role))),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::improve::families::Arith;

    #[test]
    fn levels_are_labelled_by_name() {
        let specs = [TaskSpec::parse("arith:3x2").unwrap()];
        assert_eq!(level_label(&specs, "arith", 4), "arith:3x3");
        assert_eq!(level_label(&specs, "repeat", 4), "repeat:4");
    }

    #[test]
    fn tasks_depend_only_on_seed_level_and_index() {
        let a = TaskSpec::parse("arith:3x2").unwrap().tasks(5, 11);
        assert_eq!(a, TaskSpec::parse("arith:3x2").unwrap().tasks(5, 11));
        assert_eq!(a.len(), 5);
        // A longer set starts with the same tasks; another seed gives others.
        assert_eq!(a[..], TaskSpec::parse("arith:3x2").unwrap().tasks(8, 11)[..5]);
        let b = TaskSpec::parse("arith:3x2").unwrap().tasks(5, 12);
        assert!(a.iter().zip(&b).all(|(x, y)| x.id != y.id));
        let ids: std::collections::HashSet<u64> = a.iter().map(|t| t.id).collect();
        assert_eq!(ids.len(), 5);
        assert!(a.iter().all(|t| t.family == "arith" && t.level == 3 && t.question().contains('*')));
    }

    #[test]
    fn specs_select_levels() {
        let all = TaskSpec::parse("arith").unwrap();
        assert_eq!(all.levels, Arith.levels().collect::<Vec<_>>());
        assert_eq!(TaskSpec::parse("arith:4x3").unwrap().levels, [5]);
        assert_eq!(TaskSpec::parse("arith:5").unwrap().levels, [5]);
        assert_eq!(TaskSpec::parse("arith:2x2-3x3").unwrap().levels, [2, 3, 4]);
        assert_eq!(TaskSpec::parse("arith:4x3+2x2-3x2+3x2").unwrap().levels, [5, 2, 3]);
        assert_eq!(TaskSpec::parse("arith:4x3").unwrap().label(5), "arith:4x3");
        for bad in ["nope", "arith:9x9", "arith:0", "arith:", "arith:3x3-2x2", "arith:2x2-"] {
            assert!(TaskSpec::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn tasks_roundtrip_through_json() {
        let mut task = Arith.task(2, 3, 4);
        task.messages.insert(0, ChatMessage::new(Role::System, "Be brief."));
        let json = serde_json::to_value(&task).unwrap();
        assert_eq!(json["messages"][0], serde_json::json!({"role": "system", "content": "Be brief."}));
        assert_eq!(json["messages"][1]["role"], "user");
        assert_eq!(serde_json::from_value::<Task>(json.clone()).unwrap(), task);
        let mut bad = json;
        bad["messages"][0]["role"] = "robot".into();
        assert!(serde_json::from_value::<Task>(bad).is_err());
        for role in [Role::System, Role::User, Role::Assistant, Role::Tool] {
            assert_eq!(Role::parse(role.name()), Some(role));
        }
    }
}
