//! Evaluating a model on task sets: metrics per level and every reply.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::metrics::Metrics;
use super::rollout::{RolloutConfig, RolloutSampler, TaskRollouts, Throughput};
use super::task::TaskSpec;
use crate::Result;

/// A task set: `tasks_per_level` tasks of every level of every spec, drawn
/// with `seed`.
pub struct Evaluation {
    /// Families and their levels, evaluated in this order.
    pub specs: Vec<TaskSpec>,
    /// Tasks of every level.
    pub tasks_per_level: usize,
    /// Seed of the tasks (see [`TaskFamily::task`](super::TaskFamily::task)).
    pub seed: u64,
}

/// How an evaluation was run, recorded in its report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalSettings {
    /// Tasks of every level.
    pub tasks_per_level: usize,
    /// Seed of the tasks.
    pub seed: u64,
    /// How the tasks were answered.
    pub rollout: RolloutConfig,
    /// The chat template replies were prompted with.
    pub template: String,
}

/// Metrics of one level of one family.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LevelReport {
    /// `family:level` (e.g. `arith:4x3`).
    pub label: String,
    /// Name of the family.
    pub family: String,
    /// Number of the level.
    pub level: u32,
    /// Metrics of the level's tasks.
    pub metrics: Metrics,
}

/// Everything an evaluation measured.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    /// How the evaluation was run.
    pub settings: EvalSettings,
    /// Metrics of every level, in the order evaluated.
    pub levels: Vec<LevelReport>,
    /// Metrics over all tasks.
    pub overall: Metrics,
    /// Tokens processed and the time it took.
    pub throughput: Throughput,
    /// Wall-clock time.
    pub secs: f64,
    /// Every task with its replies and verdicts.
    pub tasks: Vec<TaskRollouts>,
}

impl Evaluation {
    /// Tasks in the set, or `None` if there are more than `usize::MAX`.
    pub fn checked_len(&self) -> Option<usize> {
        let levels = self.specs.iter().try_fold(0usize, |n, s| n.checked_add(s.levels.len()))?;
        levels.checked_mul(self.tasks_per_level)
    }

    /// Tasks in the set (`usize::MAX` if there are more).
    pub fn len(&self) -> usize {
        self.checked_len().unwrap_or(usize::MAX)
    }

    /// Whether the set has no tasks.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Answer every task with `sampler`, level by level; `on_task` sees each
    /// task's replies as soon as they are verified, with the task's index and
    /// the `family:level` label of its level.
    pub fn run(&self, sampler: &mut RolloutSampler<'_>, mut on_task: impl FnMut(usize, &str, &TaskRollouts)) -> Result<EvalReport> {
        let (t0, before) = (Instant::now(), sampler.throughput().clone());
        // Nothing is reserved up front: a set can be larger than memory,
        // and answering a task takes far longer than growing the list.
        let (mut levels, mut tasks) = (Vec::new(), Vec::new());
        for spec in &self.specs {
            for &level in &spec.levels {
                let (first, label) = (tasks.len(), spec.label(level));
                for task in spec.level_tasks(level, self.tasks_per_level, self.seed) {
                    let replies = sampler.rollouts(&*spec.family, &task)?;
                    on_task(tasks.len(), &label, &replies);
                    tasks.push(replies);
                }
                let family = spec.family.name().to_string();
                levels.push(LevelReport { label, family, level, metrics: Metrics::of(&tasks[first..]) });
            }
        }
        let settings = EvalSettings {
            tasks_per_level: self.tasks_per_level,
            seed: self.seed,
            rollout: sampler.config().clone(),
            template: format!("{:?}", sampler.template()),
        };
        Ok(EvalReport {
            settings,
            levels,
            overall: Metrics::of(&tasks),
            throughput: sampler.throughput().since(&before),
            secs: t0.elapsed().as_secs_f64(),
            tasks,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval(specs: &[&str], tasks_per_level: usize) -> Evaluation {
        Evaluation { specs: specs.iter().map(|s| TaskSpec::parse(s).unwrap()).collect(), tasks_per_level, seed: 0 }
    }

    #[test]
    fn sets_of_any_size_are_counted_without_overflow() {
        assert_eq!(eval(&["arith", "arith:2x2-3x3"], 5).len(), 55);
        assert!(eval(&["arith"], 0).is_empty());
        let one_level = eval(&["arith:2x1"], usize::MAX);
        assert_eq!((one_level.checked_len(), one_level.len()), (Some(usize::MAX), usize::MAX));
        let levels = eval(&["arith"], usize::MAX);
        assert_eq!((levels.checked_len(), levels.len()), (None, usize::MAX));
        assert!(!levels.is_empty());
    }
}
