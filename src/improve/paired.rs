//! Paired comparisons of two policies on the same tasks: the exact
//! one-sided McNemar test and a bootstrap interval of the difference.

use std::f64::consts::LN_2;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use super::metrics::fraction;
use crate::{bail, Result};

/// Two policies' results on the same tasks, task by task: the first (the
/// incumbent, or the base) against the second (the candidate).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Paired {
    /// Tasks compared.
    pub tasks: usize,
    /// Share of tasks the first policy passed.
    pub first: f64,
    /// Share of tasks the second policy passed.
    pub second: f64,
    /// `second - first`.
    pub delta: f64,
    /// Tasks only the second policy passed (failed `0` → passed `1`).
    pub n01: usize,
    /// Tasks only the first policy passed (passed `1` → failed `0`).
    pub n10: usize,
    /// Exact one-sided McNemar p-value of "the second is better": the chance
    /// of at least `n01` gains among the `n01 + n10` discordant tasks if
    /// either outcome were equally likely.
    pub p_better: f64,
    /// The same for "the second is worse" (at least `n10` losses).
    pub p_worse: f64,
}

impl Paired {
    /// Compare the outcomes `first` and `second` of the same tasks, in the same order.
    pub fn of(first: &[bool], second: &[bool]) -> Result<Self> {
        if first.len() != second.len() {
            bail!(Config, "cannot pair results of {} and {} tasks", first.len(), second.len());
        }
        let count = |a: bool, b: bool| first.iter().zip(second).filter(|&(&x, &y)| x == a && y == b).count();
        let (n01, n10) = (count(false, true), count(true, false));
        let share = |v: &[bool]| fraction(v.iter().filter(|&&x| x).count(), v.len());
        let (a, b) = (share(first), share(second));
        Ok(Self {
            tasks: first.len(),
            first: a,
            second: b,
            delta: b - a,
            n01,
            n10,
            p_better: binomial_tail_half(n01 + n10, n01),
            p_worse: binomial_tail_half(n01 + n10, n10),
        })
    }

    /// Whether [`Paired::delta`] reaches `share`, counted in whole tasks
    /// (`n01 - n10` against `share` of them), so that a change of exactly
    /// `share` does whatever counts it starts from.
    pub fn reaches(&self, share: f64) -> bool {
        self.n01 as f64 - self.n10 as f64 >= share * self.tasks as f64 - 1e-9
    }
}

/// `P(X ≥ k)` for `X ~ Binomial(n, 1/2)`, computed exactly in log space (so
/// that it stays accurate for thousands of trials).
pub fn binomial_tail_half(n: usize, k: usize) -> f64 {
    if k == 0 {
        return 1.0;
    }
    if k > n {
        return 0.0;
    }
    // ln C(n, i) - n ln 2 for i = k..=n, from ln C(n, 0) = 0 upwards.
    let mut ln_choose = 0.0f64;
    let mut terms = Vec::with_capacity(n - k + 1);
    for i in 0..=n {
        if i >= k {
            terms.push(ln_choose - n as f64 * LN_2);
        }
        if i < n {
            ln_choose += ((n - i) as f64).ln() - ((i + 1) as f64).ln();
        }
    }
    let max = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (max + terms.iter().map(|t| (t - max).exp()).sum::<f64>().ln()).exp().min(1.0)
}

/// Percentile bootstrap interval (`level`, e.g. 0.95) of the paired
/// difference `mean(second) - mean(first)`, from `reps` resamples of the
/// tasks drawn with `seed`. `(0, 0)` without tasks.
pub fn bootstrap_delta(first: &[bool], second: &[bool], reps: usize, level: f64, seed: u64) -> (f64, f64) {
    let n = first.len().min(second.len());
    if n == 0 || reps == 0 {
        return (0.0, 0.0);
    }
    let diff: Vec<i32> = (0..n).map(|i| i32::from(second[i]) - i32::from(first[i])).collect();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut deltas: Vec<f64> = (0..reps).map(|_| (0..n).map(|_| diff[rng.gen_range(0..n)]).sum::<i32>() as f64 / n as f64).collect();
    deltas.sort_by(f64::total_cmp);
    let tail = (1.0 - level.clamp(0.0, 1.0)) / 2.0;
    let at = |q: f64| deltas[((q * reps as f64).floor() as usize).min(reps - 1)];
    (at(tail), at(1.0 - tail))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binomial_tails_are_exact() {
        // P(X ≥ k), X ~ Bin(n, 1/2), against the direct sum of C(n, i) / 2^n.
        let choose = |n: u64, k: u64| (0..k).fold(1u64, |c, i| c * (n - i) / (i + 1));
        for n in 0..=30u64 {
            for k in 0..=n + 1 {
                let exact = (k..=n).map(|i| choose(n, i)).sum::<u64>() as f64 / 2f64.powi(n as i32);
                let p = binomial_tail_half(n as usize, k as usize);
                assert!((p - exact).abs() < 1e-12, "n={n} k={k}: {p} vs {exact}");
            }
        }
        assert!((binomial_tail_half(6, 6) - 1.0 / 64.0).abs() < 1e-15);
        // Thousands of trials stay finite: a fair split is a coin flip.
        let p = binomial_tail_half(4000, 2000);
        assert!(p > 0.5 && p < 0.52, "{p}");
        assert!(binomial_tail_half(4000, 2300) < 1e-20);
    }

    #[test]
    fn pairs_count_gains_and_losses() {
        let first = [true, true, false, false, false, false, true, false];
        let second = [true, false, true, true, true, false, true, true];
        let p = Paired::of(&first, &second).unwrap();
        assert_eq!((p.tasks, p.n01, p.n10), (8, 4, 1));
        assert_eq!((p.first, p.second, p.delta), (3.0 / 8.0, 6.0 / 8.0, 3.0 / 8.0));
        // P(X ≥ 4 | n = 5) = 6/32 and P(X ≥ 1 | n = 5) = 31/32.
        assert!((p.p_better - 6.0 / 32.0).abs() < 1e-12 && (p.p_worse - 31.0 / 32.0).abs() < 1e-12, "{p:?}");
        let same = Paired::of(&first, &first).unwrap();
        assert_eq!((same.n01, same.n10, same.delta, same.p_better, same.p_worse), (0, 0, 0.0, 1.0, 1.0));
        assert!(Paired::of(&first, &second[1..]).is_err());
        assert_eq!(Paired::of(&[], &[]).unwrap(), Paired { p_better: 1.0, p_worse: 1.0, ..Paired::default() });
    }

    #[test]
    fn bootstrap_intervals_bracket_the_difference() {
        let first: Vec<bool> = (0..200).map(|i| i % 2 == 0).collect();
        let second: Vec<bool> = (0..200).map(|i| i % 2 == 0 || i % 5 == 0).collect();
        let (lo, hi) = bootstrap_delta(&first, &second, 2000, 0.95, 7);
        assert!(lo > 0.0 && lo < 0.1 && hi > 0.1 && hi < 0.2, "{lo} {hi}");
        assert_eq!(bootstrap_delta(&first, &second, 2000, 0.95, 7), (lo, hi), "seeded");
        assert_eq!(bootstrap_delta(&first, &first, 100, 0.95, 1), (0.0, 0.0));
        assert_eq!(bootstrap_delta(&[], &[], 100, 0.95, 1), (0.0, 0.0));
    }
}
