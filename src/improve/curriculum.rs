//! Choosing the levels a round trains on: those the policy solves
//! sometimes, judged by decayed success counts per family and level.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::metrics::fraction;
use super::rollout::TaskRollouts;
use super::task::TaskSpec;

/// Settings of the curriculum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CurriculumConfig {
    /// Lowest estimated per-sample accuracy of a level worth training on.
    pub low: f64,
    /// Highest estimated per-sample accuracy of a level worth training on.
    pub high: f64,
    /// Weight of earlier counts after each round (1 keeps them all).
    pub decay: f64,
}

impl Default for CurriculumConfig {
    fn default() -> Self {
        Self { low: 0.2, high: 0.8, decay: 0.5 }
    }
}

/// How a policy's samples fared on the tasks of one level.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LevelStats {
    /// Family of the level.
    pub family: String,
    /// The level.
    pub level: u32,
    /// Tasks answered.
    pub tasks: usize,
    /// Samples drawn.
    pub attempts: usize,
    /// Samples that passed.
    pub successes: usize,
    /// Tasks no sample solved (hard for the policy).
    pub hard: usize,
}

impl LevelStats {
    /// Stats of the samples of `rollouts` per family and level, in order of first appearance.
    pub fn of(rollouts: &[TaskRollouts]) -> Vec<Self> {
        let mut out: Vec<Self> = Vec::new();
        for r in rollouts {
            let at = match out.iter().position(|s| s.family == r.task.family && s.level == r.task.level) {
                Some(at) => at,
                None => {
                    let fresh = Self { family: r.task.family.clone(), level: r.task.level, tasks: 0, attempts: 0, successes: 0, hard: 0 };
                    out.push(fresh);
                    out.len() - 1
                }
            };
            let s = &mut out[at];
            let passed = r.passed_samples();
            s.tasks += 1;
            s.attempts += r.samples.len();
            s.successes += passed;
            s.hard += usize::from(passed == 0);
        }
        out
    }

    /// Share of samples that passed.
    pub fn accuracy(&self) -> f64 {
        fraction(self.successes, self.attempts)
    }
}

/// How many tasks of one level a round draws.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LevelQuota {
    /// Family of the level.
    pub family: String,
    /// The level.
    pub level: u32,
    /// Tasks to draw.
    pub tasks: usize,
}

/// Decayed counts of successes and attempts per family and level.
#[derive(Debug, Clone, Default)]
pub struct Curriculum {
    cfg: CurriculumConfig,
    counts: BTreeMap<(String, u32), (f64, f64)>,
}

impl Curriculum {
    /// An empty curriculum.
    pub fn new(cfg: CurriculumConfig) -> Self {
        Self { cfg, counts: BTreeMap::new() }
    }

    /// Record one round's samples: earlier counts decay first.
    pub fn observe(&mut self, stats: &[LevelStats]) {
        let decay = self.cfg.decay.clamp(0.0, 1.0);
        for (s, a) in self.counts.values_mut() {
            *s *= decay;
            *a *= decay;
        }
        for st in stats {
            let (s, a) = self.counts.entry((st.family.clone(), st.level)).or_default();
            *s += st.successes as f64;
            *a += st.attempts as f64;
        }
    }

    /// Estimated per-sample accuracy of a level (Laplace-smoothed); 0.5
    /// for a level never sampled.
    pub fn estimate(&self, family: &str, level: u32) -> f64 {
        let (s, a) = self.counts.get(&(family.to_string(), level)).copied().unwrap_or_default();
        (s + 1.0) / (a + 2.0)
    }

    /// The levels of `spec` to train on: those estimated within
    /// [`CurriculumConfig::low`, `high`], or else the one closest to that band.
    pub fn levels(&self, spec: &TaskSpec) -> Vec<u32> {
        let name = spec.family.name();
        let (low, high) = (self.cfg.low, self.cfg.high);
        let within: Vec<u32> = spec.levels.iter().copied().filter(|&l| (low..=high).contains(&self.estimate(name, l))).collect();
        if !within.is_empty() || spec.levels.is_empty() {
            return within;
        }
        let distance = |l: u32| {
            let e = self.estimate(name, l);
            if e < low {
                low - e
            } else {
                e - high
            }
        };
        let closest = spec.levels.iter().copied().min_by(|&a, &b| distance(a).total_cmp(&distance(b))).expect("levels");
        vec![closest]
    }

    /// Split `tasks` over the families of `specs` evenly, and over each
    /// family's [`Curriculum::levels`] evenly (earlier ones get the rest).
    pub fn plan(&self, specs: &[&TaskSpec], tasks: usize) -> Vec<LevelQuota> {
        let mut out = Vec::new();
        for (i, spec) in specs.iter().enumerate() {
            let family_tasks = share(tasks, specs.len(), i);
            let levels = self.levels(spec);
            for (j, &level) in levels.iter().enumerate() {
                let n = share(family_tasks, levels.len(), j);
                if n > 0 {
                    out.push(LevelQuota { family: spec.family.name().to_string(), level, tasks: n });
                }
            }
        }
        out
    }
}

/// Part `i` of `total` split into `parts` near-equal parts, earlier parts larger.
pub(super) fn share(total: usize, parts: usize, i: usize) -> usize {
    total / parts + usize::from(i < total % parts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::improve::families::Repeat;
    use crate::improve::{Rollout, TaskFamily, Verdict};

    fn stats(level: u32, successes: usize, attempts: usize) -> LevelStats {
        LevelStats { family: "repeat".into(), level, tasks: attempts / 4, attempts, successes, hard: 0 }
    }

    #[test]
    fn level_stats_count_samples_and_hard_tasks() {
        let sample = |passed| Rollout {
            seed: Some(1),
            text: String::new(),
            tokens: vec![1],
            truncated: false,
            verdict: Verdict { passed, ..Verdict::default() },
        };
        let rollouts = |level, passed: &[bool]| TaskRollouts {
            task: Repeat.task(level, 0, 0),
            prompt_tokens: 3,
            greedy: None,
            samples: passed.iter().map(|&p| sample(p)).collect(),
        };
        let all = [rollouts(3, &[true, false]), rollouts(2, &[false, false]), rollouts(3, &[false, false])];
        let s = LevelStats::of(&all);
        assert_eq!(s.len(), 2);
        assert_eq!((s[0].level, s[0].tasks, s[0].attempts, s[0].successes, s[0].hard), (3, 2, 4, 1, 1));
        assert_eq!((s[1].level, s[1].tasks, s[1].hard, s[1].accuracy()), (2, 1, 1, 0.0));
    }

    #[test]
    fn levels_within_the_band_are_chosen() {
        let spec = TaskSpec::parse("repeat:1-5").unwrap();
        let mut c = Curriculum::new(CurriculumConfig::default());
        assert_eq!(c.levels(&spec), [1, 2, 3, 4, 5], "unseen levels count as 50%");
        c.observe(&[stats(1, 100, 100), stats(2, 70, 100), stats(3, 30, 100), stats(4, 2, 100), stats(5, 0, 100)]);
        assert_eq!(c.levels(&spec), [2, 3]);
        assert_eq!(
            c.plan(&[&spec], 7),
            [LevelQuota { family: "repeat".into(), level: 2, tasks: 4 }, LevelQuota { family: "repeat".into(), level: 3, tasks: 3 }]
        );
        // Once level 3 is mastered (old counts decay), the band moves up.
        c.observe(&[stats(3, 200, 200), stats(2, 100, 100), stats(4, 30, 100)]);
        assert_eq!(c.levels(&TaskSpec::parse("repeat:1-5").unwrap()), [4]);
    }

    #[test]
    fn without_a_level_in_the_band_the_closest_is_chosen() {
        let mut c = Curriculum::new(CurriculumConfig::default());
        c.observe(&[stats(1, 100, 100), stats(2, 99, 100), stats(3, 5, 100), stats(4, 0, 100)]);
        assert_eq!(c.levels(&TaskSpec::parse("repeat:1-4").unwrap()), [3]);
        assert_eq!(c.levels(&TaskSpec::parse("repeat:1-2").unwrap()), [2]);
        let two = [TaskSpec::parse("repeat:3").unwrap(), TaskSpec::parse("arith:2x1").unwrap()];
        let plan = c.plan(&[&two[0], &two[1]], 5);
        assert_eq!(plan.iter().map(|q| (q.family.as_str(), q.level, q.tasks)).collect::<Vec<_>>(), [("repeat", 3, 3), ("arith", 1, 2)]);
        assert_eq!(share(10, 3, 0) + share(10, 3, 1) + share(10, 3, 2), 10);
    }
}
