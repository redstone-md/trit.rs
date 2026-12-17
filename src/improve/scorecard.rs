//! Greedy results task by task: what gates compare and caches keep.

use serde::{Deserialize, Serialize};

use super::metrics::fraction;
use super::paired::Paired;
use super::rollout::TaskRollouts;
use crate::{bail, Result};

/// The greedy reply to one task, reduced to what a gate compares.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Outcome {
    /// [`Task::id`](super::Task::id) of the task.
    pub id: u64,
    /// Family of the task.
    pub family: String,
    /// Level of the task.
    pub level: u32,
    /// The reply passed (strictly verified).
    pub passed: bool,
    /// The reply was in the requested format.
    pub well_formed: bool,
    /// The reply was cut short.
    pub truncated: bool,
    /// Tokens generated.
    pub tokens: usize,
}

/// Greedy outcomes of a task set, in task order.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Scorecard {
    /// One outcome per task.
    pub outcomes: Vec<Outcome>,
}

impl Scorecard {
    /// The greedy replies of `rollouts` (tasks answered without one are left out).
    pub fn greedy(rollouts: &[TaskRollouts]) -> Self {
        let outcomes = rollouts
            .iter()
            .filter_map(|r| {
                let g = r.greedy.as_ref()?;
                Some(Outcome {
                    id: r.task.id,
                    family: r.task.family.clone(),
                    level: r.task.level,
                    passed: g.verdict.passed,
                    well_formed: g.verdict.well_formed,
                    truncated: g.truncated,
                    tokens: g.tokens.len(),
                })
            })
            .collect();
        Self { outcomes }
    }

    /// Number of tasks.
    pub fn len(&self) -> usize {
        self.outcomes.len()
    }

    /// Whether the set had no tasks.
    pub fn is_empty(&self) -> bool {
        self.outcomes.is_empty()
    }

    /// Whether each task passed.
    pub fn passed(&self) -> Vec<bool> {
        self.outcomes.iter().map(|o| o.passed).collect()
    }

    /// Share of tasks passed (greedy pass@1).
    pub fn pass_rate(&self) -> f64 {
        self.share(|o| o.passed)
    }

    /// Share of well-formed replies.
    pub fn well_formed_rate(&self) -> f64 {
        self.share(|o| o.well_formed)
    }

    /// Share of replies cut short.
    pub fn truncation_rate(&self) -> f64 {
        self.share(|o| o.truncated)
    }

    /// Mean tokens per reply.
    pub fn mean_tokens(&self) -> f64 {
        fraction(self.outcomes.iter().map(|o| o.tokens).sum(), self.len())
    }

    /// Names of the families, in order of first appearance.
    pub fn families(&self) -> Vec<&str> {
        let mut names: Vec<&str> = Vec::new();
        for o in &self.outcomes {
            if !names.contains(&o.family.as_str()) {
                names.push(&o.family);
            }
        }
        names
    }

    /// The outcomes of the tasks of `family`.
    pub fn family(&self, family: &str) -> Self {
        Self { outcomes: self.outcomes.iter().filter(|o| o.family == family).cloned().collect() }
    }

    /// This scorecard (the first policy) against `other` on the same tasks,
    /// by the tasks passed; fails unless both hold the same tasks in the
    /// same order.
    pub fn paired(&self, other: &Self) -> Result<Paired> {
        self.paired_by(other, |o| o.passed)
    }

    /// [`Scorecard::paired`] by what `holds` says of each task's reply
    /// (e.g. that it was well-formed) instead of whether it passed.
    pub fn paired_by(&self, other: &Self, holds: impl Fn(&Outcome) -> bool) -> Result<Paired> {
        let same = self.len() == other.len() && self.outcomes.iter().zip(&other.outcomes).all(|(a, b)| a.id == b.id);
        if !same {
            bail!(Config, "cannot compare results of different task sets ({} and {} tasks)", self.len(), other.len());
        }
        let of = |s: &Self| s.outcomes.iter().map(&holds).collect::<Vec<_>>();
        Paired::of(&of(self), &of(other))
    }

    fn share(&self, keep: impl Fn(&Outcome) -> bool) -> f64 {
        fraction(self.outcomes.iter().filter(|o| keep(o)).count(), self.len())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// An outcome of `family`, well-formed when passed or of even `id`, cut above 9 tokens.
    pub(crate) fn outcome(id: u64, family: &str, passed: bool, tokens: usize) -> Outcome {
        Outcome { id, family: family.into(), level: 1, passed, well_formed: passed || id.is_multiple_of(2), truncated: tokens > 9, tokens }
    }

    #[test]
    fn scorecards_measure_and_pair_outcomes() {
        let a = Scorecard { outcomes: vec![outcome(1, "x", true, 4), outcome(2, "y", false, 10), outcome(3, "x", false, 1)] };
        assert_eq!((a.len(), a.pass_rate(), a.truncation_rate(), a.mean_tokens()), (3, 1.0 / 3.0, 1.0 / 3.0, 5.0));
        assert_eq!(a.well_formed_rate(), 2.0 / 3.0);
        assert_eq!(a.families(), ["x", "y"]);
        assert_eq!(a.family("x").outcomes.iter().map(|o| o.id).collect::<Vec<_>>(), [1, 3]);
        let mut b = a.clone();
        b.outcomes[2].passed = true;
        let p = a.paired(&b).unwrap();
        assert_eq!((p.n01, p.n10), (1, 0));
        (b.outcomes[0].well_formed, b.outcomes[2].well_formed) = (false, true);
        let p = a.paired_by(&b, |o| o.well_formed).unwrap();
        assert_eq!((p.n01, p.n10, p.first, p.second), (1, 1, 2.0 / 3.0, 2.0 / 3.0));
        b.outcomes[0].id = 9;
        assert!(a.paired(&b).is_err());
        assert!(a.paired(&Scorecard::default()).is_err());
        assert_eq!(Scorecard::default().pass_rate(), 0.0);
    }
}
