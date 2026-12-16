//! Next-token sampling: temperature, top-k, top-p, min-p, repetition penalty.

use std::collections::HashMap;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::kernels::softmax::softmax_inplace;
use crate::{bail, Result};

/// Sampling hyper-parameters (`temperature = 0` means greedy).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingConfig {
    pub temperature: f32,
    /// Keep the `k` most likely tokens (0 = disabled).
    pub top_k: usize,
    /// Nucleus sampling threshold (1 = disabled).
    pub top_p: f32,
    /// Drop tokens whose probability is below `min_p · p_max` (0 = disabled).
    pub min_p: f32,
    /// Penalty for recently generated tokens (1 = disabled).
    pub repetition_penalty: f32,
    /// How many recent tokens the penalty considers.
    pub repetition_window: usize,
    pub seed: Option<u64>,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl SamplingConfig {
    /// Default sampling settings.
    pub const DEFAULT: Self =
        Self { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.05, repetition_penalty: 1.0, repetition_window: 64, seed: None };

    /// Plain temperature-1 sampling from the full distribution (every filter off).
    pub const UNFILTERED: Self = Self { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0, ..Self::DEFAULT };

    /// Always pick the most likely token.
    pub fn greedy() -> Self {
        Self { temperature: 0.0, ..Self::UNFILTERED }
    }

    /// Fails unless the temperature is finite (at most 0: greedy), `top_p`
    /// and `min_p` lie within [0, 1] and the repetition penalty is finite and
    /// positive.
    pub fn validate(&self) -> Result<()> {
        let (unit, penalty) = (0.0..=1.0, self.repetition_penalty);
        let fields = [
            ("temperature", self.temperature, self.temperature.is_finite(), "finite"),
            ("top_p", self.top_p, unit.contains(&self.top_p), "within [0, 1]"),
            ("min_p", self.min_p, unit.contains(&self.min_p), "within [0, 1]"),
            ("repetition_penalty", penalty, penalty.is_finite() && penalty > 0.0, "finite and above 0"),
        ];
        match fields.iter().find(|(_, _, valid, _)| !valid) {
            Some((name, value, _, range)) => bail!(Config, "sampling: {name} must be {range}, got {value}"),
            None => Ok(()),
        }
    }

    /// Copy with fields replaced by the matching keys of a JSON object;
    /// fails when the result is not [valid](Self::validate).
    ///
    /// Unknown keys and values that do not fit a field (`null`, wrong types,
    /// and `-1`, which clients send as "unset", for the integer fields
    /// `top_k`, `repetition_window` and `seed`) are ignored; a value that
    /// fits but is out of range, such as a `top_p` of `-1`, is refused.
    /// llama.cpp spellings (`repeat_penalty`, `repeat_last_n`) take
    /// precedence over the canonical ones.
    pub fn with_overrides(&self, overrides: &Value) -> Result<Self> {
        const ALIASES: [(&str, &str); 2] = [("repeat_penalty", "repetition_penalty"), ("repeat_last_n", "repetition_window")];
        let Some(obj) = overrides.as_object() else { return Ok(self.clone()) };
        let canonical = obj.iter().filter(|(k, _)| !ALIASES.iter().any(|(a, _)| a == k)).map(|(k, v)| (k.as_str(), v));
        let aliased = ALIASES.iter().filter_map(|(alias, field)| obj.get(*alias).map(|v| (*field, v)));
        let mut current = self.clone();
        for (key, value) in canonical.chain(aliased) {
            let mut fields = match serde_json::to_value(&current)? {
                Value::Object(m) => m,
                _ => unreachable!("a struct serialises to an object"),
            };
            match fields.get_mut(key) {
                Some(slot) if !value.is_null() => *slot = value.clone(),
                _ => continue,
            }
            if let Ok(updated) = serde_json::from_value(Value::Object(fields)) {
                current = updated;
            }
        }
        current.validate()?;
        Ok(current)
    }
}

/// Stateful sampler (owns its random generator for reproducibility).
pub struct Sampler {
    cfg: SamplingConfig,
    rng: StdRng,
}

impl Sampler {
    pub fn new(cfg: SamplingConfig) -> Self {
        let rng = cfg.seed.map_or_else(StdRng::from_entropy, StdRng::seed_from_u64);
        Self { cfg, rng }
    }

    pub fn config(&self) -> &SamplingConfig {
        &self.cfg
    }

    /// Pick the next token from `logits` given the generation `history`.
    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        let logits = self.penalized(logits, history);
        self.pick(&logits)
    }

    /// Pick the next token among those that `accept` approves, or `None`
    /// when it approves none.
    ///
    /// The sampled token is usually acceptable, so up to `SAMPLE_TRIES`
    /// samples are drawn, each time without the tokens rejected before.
    /// Then the most likely remaining tokens are checked in order (at most
    /// `SCAN_LIMIT` of them) and the first `SCAN_KEEP` acceptable ones
    /// are sampled from; only if none of them is acceptable is the rest of
    /// the vocabulary scanned for the most likely acceptable token.
    pub fn sample_where(&mut self, logits: &[f32], history: &[u32], mut accept: impl FnMut(u32) -> bool) -> Option<u32> {
        let mut logits = self.penalized(logits, history);
        for _ in 0..SAMPLE_TRIES {
            let token = self.pick(&logits);
            if logits[token as usize] == f32::NEG_INFINITY {
                break;
            }
            if accept(token) {
                return Some(token);
            }
            logits[token as usize] = f32::NEG_INFINITY;
        }
        let mut order: Vec<u32> = (0..logits.len() as u32).filter(|&t| logits[t as usize] > f32::NEG_INFINITY).collect();
        let by_logit = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]);
        let head = SCAN_LIMIT.min(order.len());
        if head > 0 && head < order.len() {
            order.select_nth_unstable_by(head - 1, by_logit);
        }
        order[..head].sort_unstable_by(by_logit);
        let mut found: Vec<u32> = Vec::new();
        for &t in &order[..head] {
            if accept(t) {
                found.push(t);
                if found.len() == SCAN_KEEP {
                    break;
                }
            }
        }
        if found.is_empty() {
            let mut rest = order.split_off(head);
            rest.sort_unstable_by(by_logit);
            return rest.into_iter().find(|&t| accept(t));
        }
        if self.cfg.temperature <= 0.0 {
            return Some(found[0]);
        }
        let mut probs: Vec<f32> = found.iter().map(|&t| logits[t as usize] / self.cfg.temperature).collect();
        softmax_inplace(&mut probs);
        let mut r = self.rng.gen::<f32>();
        for (i, p) in probs.iter().enumerate() {
            r -= p;
            if r <= 0.0 {
                return Some(found[i]);
            }
        }
        found.last().copied()
    }

    /// The distribution [`Sampler::sample`] draws from (one-hot when greedy).
    pub fn distribution(&self, logits: &[f32], history: &[u32]) -> Distribution {
        let logits = self.penalized(logits, history);
        if self.cfg.temperature <= 0.0 {
            return Distribution::one_hot(argmax(&logits));
        }
        self.filtered(&logits)
    }

    /// Draw the next token as [`Sampler::sample`] does, with the distribution
    /// it was drawn from (a draft for [`Sampler::verify`]).
    pub fn sample_draft(&mut self, logits: &[f32], history: &[u32]) -> (u32, Distribution) {
        let d = self.distribution(logits, history);
        (d.draw(self.rng.gen()), d)
    }

    /// Speculative sampling: given `draft` drawn from `q`, keep it with
    /// probability `min(1, p(draft) / q(draft))`, else draw from
    /// `normalize(max(0, p − q))`, where `p` is what [`Sampler::sample`]
    /// draws from. The result is distributed exactly as `p`; when greedy it
    /// is the greedy token.
    pub fn verify(&mut self, logits: &[f32], history: &[u32], draft: u32, q: &Distribution) -> u32 {
        let p = self.distribution(logits, history);
        let (pd, qd) = (p.prob(draft), q.prob(draft));
        if pd >= qd || self.rng.gen::<f32>() * qd < pd {
            return draft;
        }
        let residual = p.residual(q).unwrap_or(p);
        residual.draw(self.rng.gen())
    }

    /// `logits` with the repetition penalty applied.
    fn penalized(&self, logits: &[f32], history: &[u32]) -> Vec<f32> {
        let c = &self.cfg;
        let mut logits = logits.to_vec();
        if c.repetition_penalty != 1.0 {
            let start = history.len().saturating_sub(c.repetition_window);
            for &t in &history[start..] {
                if let Some(l) = logits.get_mut(t as usize) {
                    *l = if *l > 0.0 { *l / c.repetition_penalty } else { *l * c.repetition_penalty };
                }
            }
        }
        logits
    }

    /// Sample from (penalised) `logits` with temperature, top-k, min-p and top-p.
    fn pick(&mut self, logits: &[f32]) -> u32 {
        if self.cfg.temperature <= 0.0 {
            return argmax(logits);
        }
        let candidates = self.filtered(logits);
        candidates.draw(self.rng.gen())
    }

    /// The tokens of (penalised) `logits` that survive temperature, top-k,
    /// min-p and top-p, with their weights.
    fn filtered(&self, logits: &[f32]) -> Distribution {
        let c = &self.cfg;
        let mut cand: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &l)| (i as u32, l / c.temperature)).collect();
        if c.top_k > 0 && c.top_k < cand.len() {
            cand.select_nth_unstable_by(c.top_k - 1, |a, b| b.1.total_cmp(&a.1));
            cand.truncate(c.top_k);
        }
        cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let mut probs: Vec<f32> = cand.iter().map(|c| c.1).collect();
        softmax_inplace(&mut probs);

        let mut keep = probs.len();
        if c.min_p > 0.0 {
            let floor = c.min_p * probs[0];
            keep = keep.min(probs.iter().position(|&p| p < floor).unwrap_or(keep).max(1));
        }
        if c.top_p < 1.0 {
            let mut acc = 0.0;
            for (i, p) in probs.iter().enumerate().take(keep) {
                acc += p;
                if acc >= c.top_p {
                    keep = i + 1;
                    break;
                }
            }
        }

        probs.truncate(keep);
        Distribution::new(cand[..keep].iter().map(|c| c.0).collect(), probs)
    }
}

/// What a [`Sampler`] draws the next token from: candidate tokens (most
/// likely first) with unnormalised weights.
#[derive(Debug, Clone)]
pub struct Distribution {
    tokens: Vec<u32>,
    weights: Vec<f32>,
    total: f32,
}

impl Distribution {
    fn new(tokens: Vec<u32>, weights: Vec<f32>) -> Self {
        let total = weights.iter().sum();
        Self { tokens, weights, total }
    }

    /// All probability on `token`.
    pub fn one_hot(token: u32) -> Self {
        Self::new(vec![token], vec![1.0])
    }

    /// Probability of `token`.
    pub fn prob(&self, token: u32) -> f32 {
        self.tokens.iter().position(|&t| t == token).map_or(0.0, |i| self.weights[i] / self.total)
    }

    /// The token at quantile `u ∈ [0, 1)` of the candidates in order.
    fn draw(&self, u: f32) -> u32 {
        let mut r = u * self.total;
        for (&t, w) in self.tokens.iter().zip(&self.weights) {
            r -= w;
            if r <= 0.0 {
                return t;
            }
        }
        *self.tokens.last().expect("a distribution has candidates")
    }

    /// `normalize(max(0, self − q))`, or `None` where `q` covers all of `self`.
    fn residual(&self, q: &Distribution) -> Option<Distribution> {
        let index: HashMap<u32, usize> = self.tokens.iter().enumerate().map(|(i, &t)| (t, i)).collect();
        let mut weights: Vec<f32> = self.weights.iter().map(|w| w / self.total).collect();
        for (t, w) in q.tokens.iter().zip(&q.weights) {
            if let Some(&i) = index.get(t) {
                weights[i] -= w / q.total;
            }
        }
        weights.iter_mut().for_each(|w| *w = w.max(0.0));
        let rest = Self::new(self.tokens.clone(), weights);
        (rest.total > 0.0).then_some(rest)
    }
}

/// Samples drawn by [`Sampler::sample_where`] before it scans candidates.
pub const SAMPLE_TRIES: usize = 4;
/// Most likely tokens [`Sampler::sample_where`] checks before the whole vocabulary.
pub const SCAN_LIMIT: usize = 2048;
/// Acceptable tokens [`Sampler::sample_where`] samples from after a scan.
pub const SCAN_KEEP: usize = 16;

/// Index of the largest value.
pub fn argmax(values: &[f32]) -> u32 {
    values.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_penalty() {
        let mut s = Sampler::new(SamplingConfig::greedy());
        assert_eq!(s.sample(&[0.1, 3.0, 2.9], &[]), 1);
        let mut s = Sampler::new(SamplingConfig { repetition_penalty: 2.0, ..SamplingConfig::greedy() });
        assert_eq!(s.sample(&[0.1, 3.0, 2.9], &[1]), 2);
    }

    #[test]
    fn top_k_one_is_deterministic() {
        let mut s = Sampler::new(SamplingConfig { top_k: 1, seed: Some(3), ..SamplingConfig::UNFILTERED });
        for _ in 0..20 {
            assert_eq!(s.sample(&[0.0, 1.0, 5.0, 2.0], &[]), 2);
        }
    }

    #[test]
    fn sampling_follows_distribution() {
        let mut s = Sampler::new(SamplingConfig { seed: Some(1), ..SamplingConfig::UNFILTERED });
        let logits = [0.0, (3.0f32).ln()];
        let ones = (0..4000).filter(|_| s.sample(&logits, &[]) == 1).count();
        assert!((ones as f32 / 4000.0 - 0.75).abs() < 0.03);
    }

    #[test]
    fn speculative_verification_keeps_the_distribution() {
        let (target, draft) = ([1.0, 0.2, -0.5, 2.0, 0.0, 0.7], [0.0, 1.5, 0.3, -1.0, 0.8, 0.7]);
        let mut s = Sampler::new(SamplingConfig { temperature: 0.8, top_k: 4, seed: Some(5), ..SamplingConfig::UNFILTERED });
        let mut drafter = Sampler::new(SamplingConfig { seed: Some(6), ..SamplingConfig::UNFILTERED });
        let p = s.distribution(&target, &[]);
        let runs = 40_000;
        let mut counts = [0usize; 6];
        for _ in 0..runs {
            let (x, q) = drafter.sample_draft(&draft, &[]);
            counts[s.verify(&target, &[], x, &q) as usize] += 1;
        }
        for (t, &c) in counts.iter().enumerate() {
            assert!((c as f32 / runs as f32 - p.prob(t as u32)).abs() < 0.01, "token {t}: {counts:?}");
        }
        // Greedy verification gives the greedy token, whatever the guess.
        let mut greedy = Sampler::new(SamplingConfig::greedy());
        for x in 0..6 {
            assert_eq!(greedy.verify(&target, &[], x, &Distribution::one_hot(x)), 3);
        }
    }

    #[test]
    fn json_overrides_ignore_unset_values() {
        let d = SamplingConfig::DEFAULT;
        assert_eq!(d.with_overrides(&serde_json::json!({ "seed": -1, "top_k": -1, "temperature": null, "top_p": "x" })).unwrap(), d);
        let c = d.with_overrides(&serde_json::json!({ "repetition_penalty": 1.2, "repeat_penalty": 1.5, "seed": 7 })).unwrap();
        assert_eq!((c.repetition_penalty, c.seed), (1.5, Some(7)));
    }

    #[test]
    fn json_overrides() {
        let c =
            SamplingConfig::DEFAULT.with_overrides(&serde_json::json!({ "temperature": 0.1, "repeat_penalty": 1.3, "foo": 1 })).unwrap();
        assert_eq!((c.temperature, c.repetition_penalty, c.top_k), (0.1, 1.3, SamplingConfig::DEFAULT.top_k));
    }

    #[test]
    fn invalid_settings_are_refused() {
        let d = SamplingConfig::DEFAULT;
        d.validate().unwrap();
        SamplingConfig { temperature: -1.0, top_p: 0.0, min_p: 1.0, ..SamplingConfig::greedy() }.validate().unwrap();
        for bad in [
            SamplingConfig { temperature: f32::NAN, ..d.clone() },
            SamplingConfig { temperature: f32::INFINITY, ..d.clone() },
            SamplingConfig { top_p: 1.5, ..d.clone() },
            SamplingConfig { top_p: f32::NAN, ..d.clone() },
            SamplingConfig { min_p: -0.1, ..d.clone() },
            SamplingConfig { repetition_penalty: 0.0, ..d.clone() },
            SamplingConfig { repetition_penalty: f32::NAN, ..d.clone() },
            SamplingConfig { repetition_penalty: f32::INFINITY, ..d.clone() },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
        let err = d.with_overrides(&serde_json::json!({ "repeat_penalty": 0 })).unwrap_err().to_string();
        assert!(err.contains("repetition_penalty must be finite and above 0, got 0"), "{err}");
        assert!(d.with_overrides(&serde_json::json!({ "top_p": 5 })).is_err());
        // -1 means "unset" only where it cannot be a value: not for top_p or min_p.
        for key in ["top_p", "min_p"] {
            let err = d.with_overrides(&serde_json::json!({ key: -1 })).unwrap_err().to_string();
            assert!(err.contains(&format!("{key} must be within [0, 1], got -1")), "{err}");
        }
    }

    #[test]
    fn constrained_sampling() {
        let logits = [5.0, 4.0, 3.0, 2.0, 1.0];
        let mut greedy = Sampler::new(SamplingConfig::greedy());
        assert_eq!(greedy.sample_where(&logits, &[], |t| t >= 2), Some(2));
        assert_eq!(greedy.sample_where(&logits, &[], |t| t == 4), Some(4));
        assert_eq!(greedy.sample_where(&logits, &[], |_| false), None);
        let mut s = Sampler::new(SamplingConfig { seed: Some(4), ..SamplingConfig::UNFILTERED });
        for _ in 0..50 {
            assert!([1, 3].contains(&s.sample_where(&logits, &[], |t| t % 2 == 1).unwrap()));
        }
        // Only the vocabulary beyond the scanned head is acceptable.
        let big: Vec<f32> = (0..SCAN_LIMIT + 10).map(|i| -(i as f32)).collect();
        let mut calls = 0;
        let last = (SCAN_LIMIT + 9) as u32;
        assert_eq!(
            greedy.sample_where(&big, &[], |t| {
                calls += 1;
                t == last
            }),
            Some(last)
        );
        assert_eq!(calls, SAMPLE_TRIES + SCAN_LIMIT + 10 - SAMPLE_TRIES);
    }

    #[test]
    fn top_p_truncates_tail() {
        let mut s = Sampler::new(SamplingConfig { top_p: 0.5, seed: Some(2), ..SamplingConfig::UNFILTERED });
        for _ in 0..50 {
            assert_eq!(s.sample(&[5.0, 0.0, 0.0], &[]), 0);
        }
    }
}
