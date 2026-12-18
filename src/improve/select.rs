//! Choosing the replies a round trains on: a few distinct verified
//! samples per task, as token ids exactly as they were generated.

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use super::rollout::TaskRollouts;
use super::seed::derive_seed;
use super::task::Task;
use crate::data::Example;
use crate::{bail, Result};

/// Which samples count as rewarded. Anything but `verified` is a control
/// that the gate is expected to reject.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Reward {
    /// Samples the verifier passed.
    #[default]
    Verified,
    /// The verdicts of all samples of the round, shuffled among them.
    Shuffled,
    /// Complete samples the verifier failed (training on wrong answers).
    Inverted,
}

/// How replies are chosen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SelectConfig {
    /// Most distinct rewarded replies kept per task (one if every sample is rewarded).
    pub per_task: usize,
    /// Keep the shortest rewarded replies instead of random ones.
    pub prefer_short: bool,
    /// Which samples are rewarded.
    pub reward: Reward,
}

impl Default for SelectConfig {
    fn default() -> Self {
        Self { per_task: 2, prefer_short: false, reward: Reward::Verified }
    }
}

/// One training example: a reply as generated, after its prompt. A line of
/// a round's `train.jsonl`, which `trit finetune --sft` reads too.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainRecord {
    /// Round whose samples the reply comes from.
    pub round: usize,
    /// [`Task::id`] of the task answered.
    pub task: u64,
    /// Family of the task.
    pub family: String,
    /// Level of the task.
    pub level: u32,
    /// Drawn from the replay buffer of earlier rounds.
    #[serde(default)]
    pub replay: bool,
    /// The base model's reply to an anchor prompt (`task` is the anchor's
    /// id), distilled: never replayed, nor counted as the round's own.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub anchor: bool,
    /// The prompt, laid out by the chat template.
    pub prompt_ids: Vec<u32>,
    /// The reply, the token that ended it included.
    pub completion_ids: Vec<u32>,
}

impl TrainRecord {
    /// The example the record trains on: only the reply is learnt.
    pub fn example(&self) -> Example {
        Example::new(&self.prompt_ids, &self.completion_ids)
    }
}

/// What a selection kept.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Selection {
    /// The chosen replies, task by task.
    pub records: Vec<TrainRecord>,
    /// Tasks with no rewarded sample.
    pub unrewarded: usize,
    /// Tasks whose every sample was rewarded.
    pub saturated: usize,
}

/// Chooses rewarded replies with a seed.
pub struct Selector<'a> {
    cfg: &'a SelectConfig,
    seed: u64,
}

impl<'a> Selector<'a> {
    /// A selector of `cfg` whose random choices derive from `seed`.
    pub fn new(cfg: &'a SelectConfig, seed: u64) -> Self {
        Self { cfg, seed }
    }

    /// Whether each sample of each task is rewarded.
    pub fn rewards(&self, rollouts: &[TaskRollouts]) -> Vec<Vec<bool>> {
        let verdicts = rollouts.iter().map(|r| r.samples.iter().map(|s| s.verdict.passed));
        match self.cfg.reward {
            Reward::Verified => verdicts.map(Iterator::collect).collect(),
            Reward::Inverted => rollouts.iter().map(|r| r.samples.iter().map(|s| !s.verdict.passed && !s.truncated).collect()).collect(),
            Reward::Shuffled => {
                let mut flat: Vec<bool> = verdicts.flatten().collect();
                flat.shuffle(&mut StdRng::seed_from_u64(derive_seed(self.seed, &[u64::MAX])));
                let mut flat = flat.into_iter();
                rollouts.iter().map(|r| flat.by_ref().take(r.samples.len()).collect()).collect()
            }
        }
    }

    /// The rewarded replies of `rollouts` from `round`, with the prompt ids
    /// of each task from `prompt`: up to [`SelectConfig::per_task`] distinct
    /// ones per task (by token ids), one when every sample was rewarded.
    /// Fails for a task whose prompt is not as long as the one its replies
    /// were sampled from.
    pub fn select(&self, round: usize, rollouts: &[TaskRollouts], prompt: impl Fn(&Task) -> Result<Vec<u32>>) -> Result<Selection> {
        let mut out = Selection::default();
        for (r, rewards) in rollouts.iter().zip(self.rewards(rollouts)) {
            let mut chosen: Vec<&[u32]> = Vec::new();
            for (s, _) in r.samples.iter().zip(&rewards).filter(|(_, &rewarded)| rewarded) {
                if !chosen.contains(&s.tokens.as_slice()) {
                    chosen.push(&s.tokens);
                }
            }
            if chosen.is_empty() {
                out.unrewarded += 1;
                continue;
            }
            let all = rewards.iter().all(|&x| x);
            out.saturated += usize::from(all);
            if self.cfg.prefer_short {
                chosen.sort_by_key(|t| t.len());
            } else {
                chosen.shuffle(&mut StdRng::seed_from_u64(derive_seed(self.seed, &[r.task.id])));
            }
            chosen.truncate(if all { 1 } else { self.cfg.per_task });
            let prompt_ids = prompt(&r.task)?;
            if prompt_ids.len() != r.prompt_tokens {
                bail!(
                    Format,
                    "task {}: its replies were sampled after a prompt of {} tokens, but it is laid out in {}",
                    r.task.id,
                    r.prompt_tokens,
                    prompt_ids.len()
                );
            }
            out.records.extend(chosen.into_iter().map(|tokens| TrainRecord {
                round,
                task: r.task.id,
                family: r.task.family.clone(),
                level: r.task.level,
                replay: false,
                anchor: false,
                prompt_ids: prompt_ids.clone(),
                completion_ids: tokens.to_vec(),
            }));
        }
        Ok(out)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::improve::families::Repeat;
    use crate::improve::{Rollout, TaskFamily, Verdict};

    /// A sample of `tokens`, passed or not.
    pub(crate) fn sample(tokens: &[u32], passed: bool) -> Rollout {
        let verdict = Verdict { passed, well_formed: true, ..Verdict::default() };
        Rollout { seed: Some(1), text: String::new(), tokens: tokens.to_vec(), truncated: false, verdict }
    }

    /// Task `i` of level 3 answered by `samples`.
    pub(crate) fn answered(i: u64, samples: Vec<Rollout>) -> TaskRollouts {
        TaskRollouts { task: Repeat.task(3, 0, i), prompt_tokens: 2, greedy: None, samples }
    }

    fn prompt(task: &Task) -> Result<Vec<u32>> {
        Ok(vec![7, task.level])
    }

    #[test]
    fn a_few_distinct_verified_replies_are_kept_per_task() {
        let rollouts = [
            answered(0, vec![sample(&[1], true), sample(&[2], false), sample(&[1], true), sample(&[3], true), sample(&[4], true)]),
            answered(1, vec![sample(&[5], false), sample(&[6], false)]),
            answered(2, vec![sample(&[8], true), sample(&[9], true)]),
        ];
        let cfg = SelectConfig::default();
        let s = Selector::new(&cfg, 1).select(4, &rollouts, prompt).unwrap();
        assert_eq!((s.unrewarded, s.saturated), (1, 1));
        let tokens: Vec<&[u32]> = s.records.iter().map(|r| r.completion_ids.as_slice()).collect();
        assert_eq!(tokens.len(), 3, "two of task 0, one of the solved-by-all task 2");
        assert!(tokens[..2].iter().all(|t| [[1], [3], [4]].iter().any(|x| x == t)) && tokens[0] != tokens[1], "{tokens:?}");
        assert!(tokens[2] == [8] || tokens[2] == [9]);
        let r = &s.records[0];
        assert_eq!((r.round, r.task, r.level, r.replay, r.prompt_ids.as_slice()), (4, rollouts[0].task.id, 3, false, &[7, 3][..]));
        assert_eq!(r.example().prompt(), [7, 3]);
        assert_eq!(Selector::new(&cfg, 1).select(4, &rollouts, prompt).unwrap(), s, "seeded");

        // Replies are trained after the prompt they were sampled from.
        let err = Selector::new(&cfg, 1).select(4, &rollouts, |_| Ok(vec![7])).unwrap_err().to_string();
        assert!(err.contains("sampled after a prompt of 2 tokens, but it is laid out in 1"), "{err}");

        let short = SelectConfig { prefer_short: true, per_task: 1, ..cfg.clone() };
        let rollouts = [answered(0, vec![sample(&[1, 1, 1], true), sample(&[2], true), sample(&[3, 3], false)])];
        let s = Selector::new(&short, 1).select(0, &rollouts, prompt).unwrap();
        assert_eq!(s.records.iter().map(|r| r.completion_ids.clone()).collect::<Vec<_>>(), [vec![2]]);
    }

    #[test]
    fn control_rewards_pick_other_samples() {
        let mut cut = sample(&[9], false);
        cut.truncated = true;
        let rollouts =
            [answered(0, vec![sample(&[1], true), sample(&[2], false), cut]), answered(1, vec![sample(&[4], false), sample(&[5], false)])];
        let inverted = SelectConfig { reward: Reward::Inverted, ..SelectConfig::default() };
        assert_eq!(Selector::new(&inverted, 1).rewards(&rollouts), [vec![false, true, false], vec![true, true]]);
        let shuffled = SelectConfig { reward: Reward::Shuffled, ..SelectConfig::default() };
        let rewards: Vec<Vec<bool>> = (0..20).map(|seed| Selector::new(&shuffled, seed).rewards(&rollouts).concat()).collect();
        assert!(rewards.iter().all(|r| r.len() == 5 && r.iter().filter(|&&x| x).count() == 1), "as many rewards as passes");
        assert!(rewards.iter().any(|r| !r[0]), "rewards move");
    }
}
