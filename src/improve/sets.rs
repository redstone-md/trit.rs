//! The task sets of a run, each drawn with its own seed from the run seed:
//! the gate set, the sealed test set, the confirm set of every round, and
//! every round's training tasks, which never repeat a prompt of the others.

use std::collections::HashSet;

use super::curriculum::LevelQuota;
use super::seed::derive_seed;
use super::task::{Task, TaskSpec};
use crate::{bail, Result};

/// What a seed is derived for, mixed into it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Purpose {
    /// The gate set G.
    Gate,
    /// The sealed test set T.
    Test,
    /// The confirm set of a round.
    Confirm(usize),
    /// The training tasks of a round.
    Train(usize),
    /// The samples of a round.
    Samples(usize),
    /// Choices of a round: selection, replay, training order.
    Choices(usize),
    /// The base model's samples on the gate set.
    BaseSamples,
    /// Samples of a final evaluation.
    FinalSamples,
    /// A confirm-sized set for `trit improve eval`, never used by a gate.
    Fresh,
}

impl Purpose {
    /// The seed of this purpose in the run seeded with `seed`.
    pub fn seed(self, seed: u64) -> u64 {
        let parts: &[u64] = match self {
            Self::Gate => &[1],
            Self::Test => &[2],
            Self::Confirm(r) => &[3, r as u64],
            Self::Train(r) => &[4, r as u64],
            Self::Samples(r) => &[5, r as u64],
            Self::Choices(r) => &[6, r as u64],
            Self::BaseSamples => &[7],
            Self::FinalSamples => &[8],
            Self::Fresh => &[9],
        };
        derive_seed(seed, parts)
    }
}

/// Draws the task sets of a run.
pub struct TaskSets<'a> {
    specs: &'a [TaskSpec],
    seed: u64,
}

impl<'a> TaskSets<'a> {
    /// The sets of the families `specs` in the run seeded with `seed`.
    pub fn new(specs: &'a [TaskSpec], seed: u64) -> Self {
        Self { specs, seed }
    }

    /// `n` tasks per family for `purpose`, spread over each family's levels in turn.
    pub fn spread(&self, purpose: Purpose, n: usize) -> Vec<Task> {
        let seed = purpose.seed(self.seed);
        self.specs
            .iter()
            .flat_map(|spec| (0..n).map(move |i| spec.family.task(spec.levels[i % spec.levels.len()], seed, i as u64)))
            .collect()
    }

    /// The training tasks of `round`: `quotas` tasks per level, none whose
    /// prompt is in `exclude` (see [`task_key`]) or repeated. Fails when a
    /// level has too few distinct prompts left.
    pub fn train(&self, round: usize, quotas: &[LevelQuota], exclude: &HashSet<String>) -> Result<Vec<Task>> {
        let seed = Purpose::Train(round).seed(self.seed);
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for q in quotas {
            let Some(spec) = self.specs.iter().find(|s| s.family.name() == q.family) else {
                bail!(Config, "no task family '{}' in this run", q.family);
            };
            // Every level has many more prompts than a round needs, or few
            // enough to run out: then give up after a fixed number of tries.
            let tries = q.tasks.saturating_mul(50).saturating_add(1000) as u64;
            let mut drawn = 0;
            for i in 0..tries {
                let task = spec.family.task(q.level, seed, i);
                let key = task_key(&task);
                if exclude.contains(&key) || !seen.insert(key) {
                    continue;
                }
                out.push(task);
                drawn += 1;
                if drawn == q.tasks {
                    break;
                }
            }
            if drawn < q.tasks {
                bail!(Config, "{}: only {drawn} of {} new prompts outside the evaluation sets", spec.label(q.level), q.tasks);
            }
        }
        Ok(out)
    }
}

/// The text of a task's prompt, for spotting repeats across sets.
pub fn task_key(task: &Task) -> String {
    task.messages.iter().map(|m| format!("{}\u{1}{}", m.role.name(), m.content)).collect::<Vec<_>>().join("\u{2}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::improve::families::Repeat;
    use crate::improve::TaskFamily;
    use crate::inference::{ChatMessage, Role};

    fn specs(spec: &str) -> Vec<TaskSpec> {
        vec![TaskSpec::parse(spec).unwrap()]
    }

    fn quota(level: u32, tasks: usize) -> LevelQuota {
        LevelQuota { family: "repeat".into(), level, tasks }
    }

    #[test]
    fn sets_are_spread_over_levels_and_differ_by_purpose() {
        let specs = [TaskSpec::parse("repeat:4-5").unwrap(), TaskSpec::parse("arith:2x1").unwrap()];
        let sets = TaskSets::new(&specs, 3);
        let gate = sets.spread(Purpose::Gate, 4);
        assert_eq!(
            gate.iter().map(|t| (t.family.as_str(), t.level)).collect::<Vec<_>>(),
            [("repeat", 4), ("repeat", 5), ("repeat", 4), ("repeat", 5), ("arith", 1), ("arith", 1), ("arith", 1), ("arith", 1)]
        );
        assert_eq!(gate, sets.spread(Purpose::Gate, 4), "reproducible");
        let test = sets.spread(Purpose::Test, 4);
        assert!(gate.iter().zip(&test).all(|(g, t)| g.id != t.id));
        assert_ne!(sets.spread(Purpose::Confirm(1), 4), sets.spread(Purpose::Confirm(2), 4));
        let seeds: HashSet<u64> =
            [Purpose::Gate, Purpose::Test, Purpose::Confirm(1), Purpose::Train(1), Purpose::Samples(1), Purpose::Fresh]
                .iter()
                .map(|p| p.seed(3))
                .collect();
        assert_eq!(seeds.len(), 6);
    }

    #[test]
    fn training_tasks_avoid_evaluation_prompts() {
        let specs = specs("repeat:1-2");
        let sets = TaskSets::new(&specs, 5);
        // Single digits: ten prompts. Exclude seven of them.
        let key = |digits: String| {
            let messages = vec![ChatMessage::new(Role::User, Repeat::question(&digits))];
            task_key(&Task { messages, ..Repeat.task(1, 0, 0) })
        };
        let exclude: HashSet<String> = (0..7).map(|d| key(d.to_string())).collect();
        let tasks = sets.train(1, &[quota(1, 3), quota(2, 20)], &exclude).unwrap();
        assert_eq!(tasks.len(), 23);
        let ones: HashSet<&str> = tasks[..3].iter().map(|t| t.gold.as_str().unwrap()).collect();
        assert_eq!(ones, HashSet::from(["7", "8", "9"]));
        let keys: HashSet<String> = tasks.iter().map(task_key).collect();
        assert_eq!(keys.len(), 23, "no prompt repeats");
        assert_eq!(tasks, sets.train(1, &[quota(1, 3), quota(2, 20)], &exclude).unwrap());
        let err = sets.train(1, &[quota(1, 4)], &exclude).unwrap_err().to_string();
        assert!(err.contains("repeat:1: only 3 of 4 new prompts"), "{err}");
        assert!(sets.train(1, &[LevelQuota { family: "arith".into(), level: 1, tasks: 1 }], &exclude).is_err());
    }
}
