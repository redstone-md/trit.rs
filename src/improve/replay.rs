//! Replay of earlier accepted rounds: fresh adapters are trained on every
//! round's own replies plus some of the accepted rounds' before it (and
//! some of the base model's replies to anchor prompts, never replayed).

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use super::select::TrainRecord;

/// Settings of the replay buffer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ReplayConfig {
    /// Largest share of replayed examples in a round's training mix.
    pub fraction: f64,
    /// Most examples the buffer keeps (the newest).
    pub limit: usize,
    /// Largest share of the base model's replies to distil anchors in a
    /// round's training mix (drawn afresh each round).
    pub distil: f64,
}

impl Default for ReplayConfig {
    fn default() -> Self {
        Self { fraction: 0.3, limit: 20_000, distil: 0.1 }
    }
}

/// How many examples make at most `fraction` of a mix with `others` other examples.
pub(super) fn mix_quota(others: usize, fraction: f64) -> usize {
    let f = fraction.clamp(0.0, 0.99);
    // The epsilon keeps exact ratios (3 of 7 others at 30%) from rounding down.
    (others as f64 * f / (1.0 - f) + 1e-9).floor() as usize
}

/// The training examples of accepted rounds, oldest first. Rejected rounds
/// never enter it: their replies stay on disk, unused.
#[derive(Debug, Clone, Default)]
pub struct ReplayBuffer {
    cfg: ReplayConfig,
    records: Vec<TrainRecord>,
}

impl ReplayBuffer {
    /// An empty buffer.
    pub fn new(cfg: ReplayConfig) -> Self {
        Self { cfg, records: Vec::new() }
    }

    /// Add the round's own examples of an accepted round (replayed ones are
    /// already in, anchor replies never are), dropping the oldest beyond the limit.
    pub fn add(&mut self, records: impl IntoIterator<Item = TrainRecord>) {
        self.records.extend(records.into_iter().filter(|r| !r.replay && !r.anchor));
        let excess = self.records.len().saturating_sub(self.cfg.limit);
        self.records.drain(..excess);
    }

    /// Examples in the buffer.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// How many examples to replay beside `fresh` new ones, so that they
    /// make at most [`ReplayConfig::fraction`] of the mix.
    pub fn quota(&self, fresh: usize) -> usize {
        mix_quota(fresh, self.cfg.fraction).min(self.len())
    }

    /// Draw `n` examples without repeats, marked as replayed: first those
    /// `priority` picks (e.g. of levels the policy now does worse on), then
    /// others, each group in a random order of `seed`.
    pub fn draw(&self, n: usize, priority: impl Fn(&TrainRecord) -> bool, seed: u64) -> Vec<TrainRecord> {
        let mut rng = StdRng::seed_from_u64(seed);
        let (mut first, mut rest): (Vec<&TrainRecord>, Vec<&TrainRecord>) = self.records.iter().partition(|r| priority(r));
        first.shuffle(&mut rng);
        rest.shuffle(&mut rng);
        first.into_iter().chain(rest).take(n).map(|r| TrainRecord { replay: true, ..r.clone() }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(round: usize, task: u64, level: u32) -> TrainRecord {
        TrainRecord {
            round,
            task,
            family: "repeat".into(),
            level,
            replay: false,
            anchor: false,
            prompt_ids: vec![1],
            completion_ids: vec![2],
        }
    }

    #[test]
    fn the_buffer_keeps_the_newest_own_examples() {
        let mut b = ReplayBuffer::new(ReplayConfig { fraction: 0.3, limit: 3, ..ReplayConfig::default() });
        assert!(b.is_empty());
        b.add([record(1, 1, 1), record(1, 2, 1), TrainRecord { replay: true, ..record(1, 9, 1) }]);
        assert_eq!(b.len(), 2, "replayed copies are not added again");
        b.add([record(2, 3, 2), record(2, 4, 2)]);
        assert_eq!(b.records.iter().map(|r| r.task).collect::<Vec<_>>(), [2, 3, 4]);
        // 30% of the mix: 3 of 7 fresh would be 30% of 10, capped by the buffer.
        assert_eq!((b.quota(7), b.quota(100), b.quota(0)), (3, 3, 0));
        assert_eq!(ReplayBuffer::new(ReplayConfig::default()).quota(100), 0);
    }

    #[test]
    fn anchor_examples_are_never_replayed() {
        let mut b = ReplayBuffer::new(ReplayConfig::default());
        b.add([record(1, 1, 1), TrainRecord { anchor: true, ..record(1, 2, 0) }, record(1, 3, 1)]);
        assert_eq!(b.records.iter().map(|r| r.task).collect::<Vec<_>>(), [1, 3]);
    }

    #[test]
    fn mixes_take_their_share_in_whole_examples() {
        let quotas = [(90, 0.1), (9, 0.1), (8, 0.1), (7, 0.3), (0, 0.1), (5, 0.0)].map(|(n, f)| mix_quota(n, f));
        assert_eq!(quotas, [10, 1, 0, 3, 0, 0]);
        let mut b = ReplayBuffer::new(ReplayConfig { fraction: 0.5, ..ReplayConfig::default() });
        b.add((0..20).map(|i| record(1, i, 1)));
        assert_eq!((b.quota(7), b.quota(30), b.quota(0)), (7, 20, 0));
    }

    #[test]
    fn draws_put_priority_examples_first() {
        let mut b = ReplayBuffer::new(ReplayConfig::default());
        b.add((0..20).map(|i| record(1, i, if i < 5 { 3 } else { 2 })));
        let drawn = b.draw(7, |r| r.level == 3, 9);
        assert_eq!(drawn.len(), 7);
        assert!(drawn.iter().all(|r| r.replay));
        assert!(drawn[..5].iter().all(|r| r.level == 3) && drawn[5..].iter().all(|r| r.level == 2));
        let mut tasks: Vec<u64> = drawn.iter().map(|r| r.task).collect();
        tasks.sort_unstable();
        tasks.dedup();
        assert_eq!(tasks.len(), 7, "no repeats");
        assert_eq!(b.draw(7, |r| r.level == 3, 9), drawn, "seeded");
        assert_eq!(b.draw(50, |_| false, 1).len(), 20);
    }
}
