//! The task sets of a run. A hash drawn from the run seed keeps one prompt
//! in [`TRAIN_SHARE`] of every level for training and the others for
//! evaluation. The evaluation sets (the gate set, the sealed test set, a
//! fresh set for `trit improve eval --set confirm` and the confirm set of
//! every round) are consecutive blocks of one stream of distinct
//! evaluation prompts per level, and a round's training tasks are distinct
//! training prompts. However many rounds run and whatever settings change,
//! no two sets share a prompt and no round trains on an evaluation prompt.

use std::collections::HashSet;

use super::config::SetSizes;
use super::curriculum::{share, LevelQuota};
use super::seed::{derive_seed, name_hash};
use super::task::{Task, TaskSpec};
use crate::inference::ChatMessage;
use crate::{bail, Result};

/// One prompt in this many is kept for training, the others for evaluation.
pub const TRAIN_SHARE: u64 = 4;

/// Draws of a level in a row that bring no new prompt before it counts as
/// exhausted.
const MISS_LIMIT: usize = 10_000;

/// What a seed is derived for, mixed into it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Purpose {
    /// The stream of evaluation prompts.
    Evaluation,
    /// Which prompts are kept for training.
    Partition,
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
    /// The base model's replies to the anchor prompts.
    Anchors,
}

impl Purpose {
    /// The seed of this purpose in the run seeded with `seed`.
    pub fn seed(self, seed: u64) -> u64 {
        let parts: &[u64] = match self {
            Self::Evaluation => &[1],
            Self::Partition => &[10],
            Self::Train(r) => &[4, r as u64],
            Self::Samples(r) => &[5, r as u64],
            Self::Choices(r) => &[6, r as u64],
            Self::BaseSamples => &[7],
            Self::FinalSamples => &[8],
            Self::Anchors => &[9],
        };
        derive_seed(seed, parts)
    }
}

/// An evaluation set of a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    /// The gate set G every round is judged on.
    Gate,
    /// The sealed test set T.
    Test,
    /// A set of the confirm set's size that no gate uses.
    Fresh,
    /// The confirm set of a round.
    Confirm(usize),
}

/// Draws the task sets of a run.
pub struct TaskSets<'a> {
    specs: &'a [TaskSpec],
    seed: u64,
    sizes: SetSizes,
}

impl<'a> TaskSets<'a> {
    /// The sets of the families `specs`, of `sizes`, in the run seeded with `seed`.
    pub fn new(specs: &'a [TaskSpec], seed: u64, sizes: &SetSizes) -> Self {
        Self { specs, seed, sizes: sizes.clone() }
    }

    /// The families and levels the sets are drawn from.
    pub fn specs(&self) -> &[TaskSpec] {
        self.specs
    }

    /// The tasks of `split`: its size per family, spread over each
    /// family's levels in turn. Fails when a level has too few evaluation
    /// prompts for it.
    pub fn split(&self, split: Split) -> Result<Vec<Task>> {
        let n = match split {
            Split::Gate => self.sizes.gate,
            Split::Test => self.sizes.test,
            Split::Fresh | Split::Confirm(_) => self.sizes.confirm,
        };
        let mut out = Vec::new();
        for spec in self.specs {
            let count = spec.levels.len();
            let mut levels = Vec::new();
            for (l, &level) in spec.levels.iter().enumerate() {
                let (start, len) = (self.offset(split, count, l), share(n, count, l));
                let (found, tasks) = self.evaluation_prompts(spec, level, start, len);
                if found < start + len {
                    bail!(Config, "{}", self.too_few(spec, level, l, found, split));
                }
                levels.push(tasks.into_iter());
            }
            out.extend((0..n).filter_map(|i| levels[i % count].next()));
        }
        Ok(out)
    }

    /// Fails unless every level holds the evaluation sets of `rounds`
    /// rounds and a prompt to train on, naming the first that does not.
    pub fn check(&self, rounds: usize) -> Result<()> {
        for spec in self.specs {
            for &level in &spec.levels {
                // Any stream of the level's prompts will do.
                let seed = Purpose::Evaluation.seed(self.seed);
                if !(0..MISS_LIMIT as u64).any(|i| self.for_training(&spec.family.task(level, seed, i))) {
                    bail!(Config, "{}: none of its prompts is kept for training (with seed {})", spec.label(level), self.seed);
                }
            }
        }
        // The fixed sets first: a level short of them lacks more than rounds.
        self.split(Split::Fresh)?;
        if rounds > 0 {
            self.split(Split::Confirm(rounds))?;
        }
        Ok(())
    }

    /// The training tasks of `round`: `quotas` tasks per level, distinct
    /// training prompts; fewer for a level that runs out of them.
    pub fn train(&self, round: usize, quotas: &[LevelQuota]) -> Result<Vec<Task>> {
        let seed = Purpose::Train(round).seed(self.seed);
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for q in quotas {
            let Some(spec) = self.specs.iter().find(|s| s.family.name() == q.family) else {
                bail!(Config, "no task family '{}' in this run", q.family);
            };
            let fresh = |t: &Task| self.for_training(t) && seen.insert(prompt_hash(t));
            out.extend(distinct(|i| spec.family.task(q.level, seed, i), fresh, 0, q.tasks).1);
        }
        Ok(out)
    }

    /// The evaluation prompts `skip..skip + n` of `level` (see [`distinct`]).
    fn evaluation_prompts(&self, spec: &TaskSpec, level: u32, skip: usize, n: usize) -> (usize, Vec<Task>) {
        let seed = Purpose::Evaluation.seed(self.seed);
        let mut seen = HashSet::new();
        distinct(|i| spec.family.task(level, seed, i), |t| !self.for_training(t) && seen.insert(prompt_hash(t)), skip, n)
    }

    /// Whether the prompt of `task` is kept for training.
    fn for_training(&self, task: &Task) -> bool {
        derive_seed(Purpose::Partition.seed(self.seed), &[prompt_hash(task)]).is_multiple_of(TRAIN_SHARE)
    }

    /// Where `split` starts in the stream of evaluation prompts of level
    /// `l` of `count`: after the gate, test and fresh sets, then the confirm
    /// sets in order, each taking the level's share of a confirm set.
    fn offset(&self, split: Split, count: usize, l: usize) -> usize {
        let SetSizes { gate, test, confirm } = self.sizes;
        let share = |n| share(n, count, l);
        match split {
            Split::Gate => 0,
            Split::Test => share(gate),
            Split::Fresh => share(gate) + share(test),
            Split::Confirm(r) => share(gate) + share(test) + r * share(confirm),
        }
    }

    /// Why level `l` with `found` evaluation prompts cannot hold `split`.
    fn too_few(&self, spec: &TaskSpec, level: u32, l: usize, found: usize, split: Split) -> String {
        let count = spec.levels.len();
        let [gate, test, confirm] = [self.sizes.gate, self.sizes.test, self.sizes.confirm].map(|n| share(n, count, l));
        let rounds = |r: usize| format!("{r} round{}", if r == 1 { "" } else { "s" });
        let sizes = "lower the set sizes, or leave the level out";
        // Set sizes and levels are fixed once a run is initialised; rounds
        // are not. A split that fails found every prompt of the level, so
        // the confirm sets of `fit` rounds follow its fixed sets.
        let (each, advice) = match split {
            Split::Confirm(r) => {
                let fit = found.saturating_sub(gate + test + confirm).checked_div(confirm).unwrap_or(0);
                let advice = match fit {
                    0 => sizes.into(),
                    _ => format!("ask for at most {}, or, at `init`, lower the set sizes or leave the level out", rounds(fit)),
                };
                (format!(", and {confirm} for the confirm set of each of {}", rounds(r)), advice)
            }
            _ => (String::new(), sizes.into()),
        };
        format!(
            "{} has {found} distinct prompts to evaluate on, too few for its share of the sets ({gate} gate, {test} test, {confirm} \
             fresh{each}): {advice}",
            spec.label(level)
        )
    }
}

/// Of the tasks `task(0)`, `task(1)`, ... that `keep`, how many were found
/// up to `skip + n` and those after the first `skip`; fewer once
/// [`MISS_LIMIT`] draws in a row are not kept.
fn distinct(task: impl Fn(u64) -> Task, mut keep: impl FnMut(&Task) -> bool, skip: usize, n: usize) -> (usize, Vec<Task>) {
    let (mut found, mut out, mut misses, mut i) = (0, Vec::new(), 0, 0);
    while found < skip + n && misses < MISS_LIMIT {
        let t = task(i);
        i += 1;
        if !keep(&t) {
            misses += 1;
            continue;
        }
        found += 1;
        misses = 0;
        if found > skip {
            out.push(t);
        }
    }
    (found, out)
}

/// The text of a task's prompt, for spotting repeats across sets.
pub fn task_key(task: &Task) -> String {
    messages_key(&task.messages)
}

/// The text of a prompt of `messages` ([`task_key`] of a task asking them).
pub(super) fn messages_key(messages: &[ChatMessage]) -> String {
    messages.iter().map(|m| format!("{}\u{1}{}", m.role.name(), m.content)).collect::<Vec<_>>().join("\u{2}")
}

/// A hash of [`task_key`].
pub fn prompt_hash(task: &Task) -> u64 {
    name_hash(&task_key(task))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn specs(spec: &str) -> Vec<TaskSpec> {
        spec.split(',').map(|s| TaskSpec::parse(s).unwrap()).collect()
    }

    fn sizes(gate: usize, test: usize, confirm: usize) -> SetSizes {
        SetSizes { gate, test, confirm }
    }

    fn quota(family: &str, level: u32, tasks: usize) -> LevelQuota {
        LevelQuota { family: family.into(), level, tasks }
    }

    fn prompts(tasks: &[Task]) -> HashSet<u64> {
        let set: HashSet<u64> = tasks.iter().map(prompt_hash).collect();
        assert_eq!(set.len(), tasks.len(), "a prompt repeats within a set");
        set
    }

    #[test]
    fn splits_are_spread_over_levels_and_reproducible() {
        let specs = specs("repeat:4-5,arith:2x1");
        let sets = TaskSets::new(&specs, 3, &sizes(4, 3, 2));
        let gate = sets.split(Split::Gate).unwrap();
        assert_eq!(
            gate.iter().map(|t| (t.family.as_str(), t.level)).collect::<Vec<_>>(),
            [("repeat", 4), ("repeat", 5), ("repeat", 4), ("repeat", 5), ("arith", 1), ("arith", 1), ("arith", 1), ("arith", 1)]
        );
        assert_eq!(gate, sets.split(Split::Gate).unwrap(), "reproducible");
        assert_eq!(sets.split(Split::Test).unwrap().len(), 6);
        assert_eq!(sets.split(Split::Confirm(7)).unwrap().len(), 4);
        // A set does not depend on the sizes of the sets after it.
        assert_eq!(TaskSets::new(&specs, 3, &sizes(4, 50, 9)).split(Split::Gate).unwrap(), gate);
        assert_ne!(TaskSets::new(&specs, 4, &sizes(4, 3, 2)).split(Split::Gate).unwrap(), gate);
        let seeds: HashSet<u64> = [Purpose::Evaluation, Purpose::Partition, Purpose::Train(1), Purpose::Samples(1), Purpose::Choices(1)]
            .iter()
            .map(|p| p.seed(3))
            .collect();
        assert_eq!(seeds.len(), 5);
    }

    /// The prompts of the evaluation sets of `rounds` rounds, which share none.
    fn evaluated(sets: &TaskSets, rounds: usize) -> HashSet<u64> {
        sets.check(rounds).unwrap();
        let mut evaluated = HashSet::new();
        for split in [Split::Gate, Split::Test, Split::Fresh].into_iter().chain((1..=rounds).map(Split::Confirm)) {
            let tasks = sets.split(split).unwrap();
            for p in prompts(&tasks) {
                assert!(evaluated.insert(p), "{split:?} repeats a prompt of an earlier set");
            }
        }
        evaluated
    }

    /// On a level of 100 prompts, the evaluation sets of rounds 1 to 3 and
    /// the training tasks of every round never share a prompt; nor do the
    /// sets of several levels, the confirm sets split unevenly over them.
    #[test]
    fn no_two_sets_share_a_prompt_and_training_keeps_apart() {
        let levels = specs("repeat:4-6");
        for confirm in [2, 4, 5] {
            evaluated(&TaskSets::new(&levels, 5, &sizes(30, 30, confirm)), 4);
        }
        let specs = specs("repeat:2");
        let sets = TaskSets::new(&specs, 5, &sizes(12, 10, 6));
        let evaluated = evaluated(&sets, 3);
        // A round asking for every prompt gets those kept for training, the
        // same in every round.
        let mut all: Vec<Task> = (0..10_000).map(|i| specs[0].family.task(2, 0, i)).collect();
        all.sort_by_key(prompt_hash);
        all.dedup_by_key(|t| prompt_hash(t));
        assert_eq!(all.len(), 100);
        let kept = sets.train(1, &[quota("repeat", 2, 100)]).unwrap();
        assert_eq!(kept.len(), all.iter().filter(|t| sets.for_training(t)).count());
        assert!((10..40).contains(&kept.len()) && evaluated.len() == 46, "{}", kept.len());
        for round in 1..=3 {
            let tasks = sets.train(round, &[quota("repeat", 2, 100)]).unwrap();
            assert!(prompts(&tasks).is_disjoint(&evaluated));
            assert_eq!(prompts(&tasks), prompts(&kept));
            assert_eq!(sets.train(round, &[quota("repeat", 2, 10)]).unwrap().len(), 10);
        }
        assert!(sets.train(1, &[quota("arith", 1, 1)]).unwrap_err().to_string().contains("no task family 'arith'"));
    }

    #[test]
    fn levels_too_small_for_the_sets_are_refused() {
        // Every repeat level with the default sizes: one digit has ten
        // prompts, too few for its gate share, which no number of rounds helps.
        let all = specs("repeat");
        let err = TaskSets::new(&all, 0, &SetSizes::default()).check(3).unwrap_err().to_string();
        assert!(err.contains("repeat:1 has") && err.contains("(25 gate, 42 test, 17 fresh): lower the set sizes"), "{err}");
        assert!(!err.contains("rounds"), "{err}");
        // A level short of confirm sets alone is told how many rounds fit.
        let two = specs("repeat:2");
        let sets = TaskSets::new(&two, 0, &sizes(10, 10, 10));
        let err = sets.check(10).unwrap_err().to_string();
        assert!(err.contains("repeat:2 has 71") && err.contains("each of 10 rounds): ask for at most 4 rounds,"), "{err}");
        sets.check(4).unwrap();
        assert!(sets.check(5).is_err());
        // One without room for a single round is told to lower the sizes.
        let err = TaskSets::new(&two, 0, &sizes(30, 30, 10)).check(1).unwrap_err().to_string();
        assert!(err.contains("each of 1 round): lower the set sizes"), "{err}");
        let arith = specs("arith:2x1");
        let err = TaskSets::new(&arith, 0, &SetSizes::default()).split(Split::Test).unwrap_err().to_string();
        assert!(err.contains("arith:2x1 has") && err.contains("(300 gate, 500 test, 200 fresh): lower"), "{err}");
        // The end-to-end test's sets fit, for more rounds than it runs.
        TaskSets::new(&specs("repeat:3"), 1, &sizes(200, 50, 60)).check(5).unwrap();
        let one = specs("repeat:1");
        let found = |seed| TaskSets::new(&one, seed, &sizes(1, 1, 1)).check(1);
        let err = (0..100).find_map(|seed| found(seed).err()).unwrap().to_string();
        assert!(err.contains("repeat:1"), "{err}");
    }
}
