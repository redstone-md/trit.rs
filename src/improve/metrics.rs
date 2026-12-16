//! Aggregate measures over rollouts: accuracy, pass@k, maj@k, format, length.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::rollout::{Rollout, TaskRollouts};

/// Measures over a set of replies: every task's greedy reply, or every sample.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReplyStats {
    /// Number of replies.
    pub replies: usize,
    /// Share of replies that passed (strictly verified).
    pub passed: f64,
    /// Share of replies in the requested format, right or wrong.
    pub well_formed: f64,
    /// Share of replies right under the lenient reading.
    pub lenient: f64,
    /// Mean number of generated tokens (the closing stop token included).
    pub mean_tokens: f64,
    /// Share of replies cut short by the token limit or a full context.
    pub truncated: f64,
}

impl ReplyStats {
    /// Measures of `replies`.
    pub fn of<'a>(replies: impl IntoIterator<Item = &'a Rollout>) -> Self {
        let replies: Vec<&Rollout> = replies.into_iter().collect();
        let share = |keep: fn(&Rollout) -> bool| fraction(replies.iter().filter(|r| keep(r)).count(), replies.len());
        Self {
            replies: replies.len(),
            passed: share(|r| r.verdict.passed),
            well_formed: share(|r| r.verdict.well_formed),
            lenient: share(|r| r.verdict.lenient),
            mean_tokens: fraction(replies.iter().map(|r| r.tokens.len()).sum(), replies.len()),
            truncated: share(|r| r.truncated),
        }
    }
}

/// Measures of a set of tasks answered greedily and/or with `K` samples each.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Metrics {
    /// Number of tasks.
    pub tasks: usize,
    /// Samples per task (`K`; the smallest count if tasks differ).
    pub samples: usize,
    /// The greedy replies: `greedy.passed` is pass@1.
    pub greedy: Option<ReplyStats>,
    /// All sampled replies: `sampled.passed` is the per-sample accuracy.
    pub sampled: Option<ReplyStats>,
    /// Unbiased pass@k estimated from the `K` samples, for each k of [`report_ks`].
    pub pass_at: BTreeMap<usize, f64>,
    /// Share of tasks whose majority answer among the first k samples
    /// ([`majority`]) is right, for each k of [`report_ks`].
    pub maj_at: BTreeMap<usize, f64>,
}

impl Metrics {
    /// Measures of the replies to `tasks`.
    pub fn of<'a>(tasks: impl IntoIterator<Item = &'a TaskRollouts>) -> Self {
        let tasks: Vec<&TaskRollouts> = tasks.into_iter().collect();
        let samples = tasks.iter().map(|t| t.samples.len()).min().unwrap_or(0);
        let greedy: Vec<&Rollout> = tasks.iter().filter_map(|t| t.greedy.as_ref()).collect();
        let mean = |f: &dyn Fn(&TaskRollouts) -> f64| tasks.iter().map(|t| f(t)).sum::<f64>() / tasks.len().max(1) as f64;
        let ks = report_ks(samples);
        let pass_at = ks.iter().map(|&k| (k, mean(&|t| pass_at_k(t.samples.len(), t.passed_samples(), k)))).collect();
        let maj_right = |t: &TaskRollouts, k: usize| majority(&t.samples[..k]).is_some_and(|r| r.verdict.passed);
        let maj_at = ks.iter().map(|&k| (k, mean(&|t| if maj_right(t, k) { 1.0 } else { 0.0 }))).collect();
        Self {
            tasks: tasks.len(),
            samples,
            greedy: (!greedy.is_empty()).then(|| ReplyStats::of(greedy)),
            sampled: (samples > 0).then(|| ReplyStats::of(tasks.iter().flat_map(|t| &t.samples))),
            pass_at,
            maj_at,
        }
    }

    /// Greedy pass@1, if there were greedy replies.
    pub fn pass1(&self) -> Option<f64> {
        self.greedy.as_ref().map(|g| g.passed)
    }
}

/// The k reported for `samples` samples per task: the powers of two below it, and itself.
pub fn report_ks(samples: usize) -> Vec<usize> {
    let mut ks: Vec<usize> = (0..usize::BITS).map(|i| 1usize << i).take_while(|&k| k < samples).collect();
    if samples > 0 {
        ks.push(samples);
    }
    ks
}

/// Unbiased estimate of pass@k from `n` samples of which `c` passed: the
/// chance that `k` of them drawn without replacement include a pass (Chen et
/// al., 2021). `k` is capped at `n`; 0 without samples.
pub fn pass_at_k(n: usize, c: usize, k: usize) -> f64 {
    let (c, k) = (c.min(n), k.min(n));
    if k == 0 {
        return 0.0;
    }
    if n - c < k {
        return 1.0;
    }
    1.0 - ((n - c + 1)..=n).map(|i| 1.0 - k as f64 / i as f64).product::<f64>()
}

/// The first reply giving the most common well-formed answer among
/// `replies` (ties: the answer given first), if any reply is well-formed.
pub fn majority(replies: &[Rollout]) -> Option<&Rollout> {
    let mut best: Option<(usize, &Rollout)> = None;
    for (i, r) in replies.iter().enumerate() {
        let Some(answer) = &r.verdict.answer else { continue };
        let same = |p: &Rollout| p.verdict.answer.as_ref() == Some(answer);
        if replies[..i].iter().any(same) {
            continue;
        }
        let votes = replies.iter().filter(|p| same(p)).count();
        if best.is_none_or(|(most, _)| votes > most) {
            best = Some((votes, r));
        }
    }
    best.map(|(_, r)| r)
}

/// `part / whole`, 0 for an empty whole.
pub(crate) fn fraction(part: usize, whole: usize) -> f64 {
    if whole == 0 {
        0.0
    } else {
        part as f64 / whole as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::improve::{families::Arith, TaskFamily, Verdict};

    fn reply(answer: Option<&str>, passed: bool, tokens: usize, truncated: bool) -> Rollout {
        let verdict = Verdict { passed, well_formed: answer.is_some(), lenient: passed, answer: answer.map(String::from) };
        Rollout { seed: Some(1), text: String::new(), tokens: vec![0; tokens], truncated, verdict }
    }

    #[test]
    fn pass_at_k_matches_the_combinatorial_definition() {
        // 1 - C(n-c, k) / C(n, k)
        let binom = |n: u64, k: u64| -> f64 { (0..k).map(|i| n.saturating_sub(i) as f64 / (i + 1) as f64).product() };
        for n in 1..=8usize {
            for c in 0..=n {
                for k in 1..=n {
                    let expected = 1.0 - binom((n - c) as u64, k as u64) / binom(n as u64, k as u64);
                    assert!((pass_at_k(n, c, k) - expected).abs() < 1e-12, "n={n} c={c} k={k}");
                }
            }
        }
        assert_eq!(pass_at_k(4, 1, 1), 0.25);
        assert_eq!(pass_at_k(4, 0, 4), 0.0);
        assert_eq!(pass_at_k(4, 1, 4), 1.0);
        assert_eq!(pass_at_k(0, 0, 1), 0.0);
    }

    #[test]
    fn report_ks_are_powers_of_two_and_k() {
        assert_eq!(report_ks(0), Vec::<usize>::new());
        assert_eq!(report_ks(1), [1]);
        assert_eq!(report_ks(4), [1, 2, 4]);
        assert_eq!(report_ks(6), [1, 2, 4, 6]);
        assert_eq!(report_ks(8), [1, 2, 4, 8]);
    }

    #[test]
    fn majority_takes_the_most_common_well_formed_answer() {
        let r = |a: &str, ok: bool| reply(Some(a), ok, 1, false);
        let none = reply(None, false, 1, false);
        let votes = [r("5", false), none.clone(), r("7", true), r("7", true), none.clone(), none.clone()];
        assert_eq!(majority(&votes).unwrap().verdict.answer.as_deref(), Some("7"), "unparsed replies do not vote");
        let tie = [r("5", false), r("7", true), r("7", true), r("5", false)];
        assert_eq!(majority(&tie).unwrap().verdict.answer.as_deref(), Some("5"), "ties go to the answer given first");
        assert!(majority(&[none.clone(), none]).is_none());
        assert!(majority(&[]).is_none());
    }

    #[test]
    fn metrics_aggregate_greedy_and_sampled_replies() {
        let task = Arith.task(1, 0, 0);
        let rollouts =
            |greedy: Rollout, samples: Vec<Rollout>| TaskRollouts { task: task.clone(), prompt_tokens: 3, greedy: Some(greedy), samples };
        let ok = || reply(Some("1"), true, 10, false);
        let wrong = || reply(Some("2"), false, 20, false);
        let cut = || reply(None, false, 40, true);
        let tasks = [
            rollouts(ok(), vec![ok(), wrong(), wrong(), cut()]),
            rollouts(cut(), vec![wrong(), wrong(), wrong(), wrong()]),
            rollouts(wrong(), vec![ok(), ok(), ok(), ok()]),
        ];
        let m = Metrics::of(&tasks);
        assert_eq!((m.tasks, m.samples), (3, 4));
        let g = m.greedy.as_ref().unwrap();
        assert_eq!((g.replies, g.passed, g.well_formed, g.truncated), (3, 1.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0));
        assert!((g.mean_tokens - 70.0 / 3.0).abs() < 1e-12);
        assert_eq!(m.pass1(), Some(1.0 / 3.0));
        let s = m.sampled.as_ref().unwrap();
        assert_eq!((s.replies, s.passed, s.well_formed, s.truncated), (12, 5.0 / 12.0, 11.0 / 12.0, 1.0 / 12.0));
        assert_eq!(m.pass_at.keys().copied().collect::<Vec<_>>(), [1, 2, 4]);
        assert!((m.pass_at[&1] - 5.0 / 12.0).abs() < 1e-12, "pass@1 of samples is the per-sample accuracy");
        assert_eq!(m.pass_at[&4], 2.0 / 3.0);
        // maj@1: first samples ok, wrong, ok; maj@4: wrong (2 of 3 votes), wrong, ok.
        assert_eq!((m.maj_at[&1], m.maj_at[&4]), (2.0 / 3.0, 1.0 / 3.0));
        let json = serde_json::to_value(&m).unwrap();
        assert_eq!(json["pass_at"]["4"], 2.0 / 3.0);
        assert_eq!(serde_json::from_value::<Metrics>(json).unwrap(), m);
        assert_eq!(Metrics::of(&[]), Metrics::default());
    }
}
