//! Next-token sampling: temperature, top-k, top-p, min-p, repetition penalty.

use std::collections::HashMap;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::kernels::softmax::softmax_inplace;
use crate::{bail, Result, TritError};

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

    /// The settings of sample `i` of several drawn for one prompt
    /// ([`Generator::sample_n`](super::Generator::sample_n)): the seed, if
    /// any, becomes [`derive_seed`]`(seed, i)`.
    pub fn for_sample(&self, i: usize) -> Self {
        Self { seed: self.seed.map(|s| derive_seed(s, i)), ..self.clone() }
    }

    /// The settings of the first `n` of several samples of one prompt:
    /// [`SamplingConfig::for_sample`] of `0..n`.
    pub fn samples(&self, n: usize) -> Vec<Self> {
        (0..n).map(|i| self.for_sample(i)).collect()
    }

    /// Copy with fields replaced by the matching keys of a JSON object.
    ///
    /// Unknown keys are ignored, and so are `null` and the `-1` that clients
    /// send as "unset" for `seed`, `top_k` and `repeat_last_n`. llama.cpp
    /// spellings (`repeat_penalty`, `repeat_last_n`) take precedence over the
    /// canonical ones. Fails for a value (of any spelling) of the wrong type
    /// or out of range (see [`SamplingConfig::validate`]).
    pub fn with_overrides(&self, overrides: &Value) -> Result<Self> {
        let Some(obj) = overrides.as_object() else { return Ok(self.clone()) };
        // The spellings of a setting that are set, the first one applied last.
        let set = |keys: &'static [&'static str]| keys.iter().rev().filter_map(|&k| obj.get(k).filter(|v| !v.is_null()).map(|v| (k, v)));
        let mut c = self.clone();
        for ((keys, allowed, range), field) in FLOATS.iter().zip(c.floats()) {
            for (key, v) in set(keys) {
                let x = v.as_f64().map(|x| x as f32).filter(|&x| allowed(x));
                *field = x.ok_or_else(|| TritError::config(format!("'{key}' must be {range}, not {v}")))?;
            }
        }
        for (keys, field) in [(&["top_k"][..], &mut c.top_k), (&["repeat_last_n", "repetition_window"], &mut c.repetition_window)] {
            for (key, v) in set(keys) {
                *field = json_count(key, v, true)?.map_or(*field, |n| n as usize);
            }
        }
        for (key, v) in set(&["seed"]) {
            c.seed = json_count(key, v, true)?.or(c.seed);
        }
        Ok(c)
    }

    /// The fields of [`FLOATS`].
    fn floats(&mut self) -> [&mut f32; 4] {
        [&mut self.temperature, &mut self.top_p, &mut self.min_p, &mut self.repetition_penalty]
    }

    /// Fails for values sampling is not defined for: a negative or non-finite
    /// temperature, `top_p` or `min_p` outside `[0, 1]`, a penalty <= 0.
    pub fn validate(&self) -> Result<()> {
        let mut c = self.clone();
        if let Some(((keys, _, range), x)) = FLOATS.iter().zip(c.floats()).find(|((_, allowed, _), x)| !allowed(**x)) {
            bail!(Config, "'{}' must be {range}, not {x}", keys[keys.len() - 1]);
        }
        Ok(())
    }

    /// Whether the most likely token is always picked: at temperature 0, or
    /// one so small that dividing logits by it would overflow.
    pub fn is_greedy(&self) -> bool {
        self.temperature.is_nan() || self.temperature < MIN_TEMPERATURE
    }
}

type FloatSetting = (&'static [&'static str], fn(f32) -> bool, &'static str);
/// Float settings of [`SamplingConfig::with_overrides`]: their keys
/// (llama.cpp's first, the field last), which values are allowed, and how to say so.
const FLOATS: [FloatSetting; 4] = [
    (&["temperature"], |t| t.is_finite() && t >= 0.0, "a number >= 0"),
    (&["top_p"], |p| (0.0..=1.0).contains(&p), "between 0 and 1"),
    (&["min_p"], |p| (0.0..=1.0).contains(&p), "between 0 and 1"),
    (&["repeat_penalty", "repetition_penalty"], |r| r.is_finite() && r > 0.0, "a number > 0"),
];

/// Temperatures below this sample greedily (see [`SamplingConfig::is_greedy`]).
pub const MIN_TEMPERATURE: f32 = 1e-6;

/// A non-negative integer JSON value `v` of `key` (integral floats such as
/// `5.0` too, huge ones saturated), or `None` for `-1` where `minus_one_unset`;
/// fails for anything else.
pub fn json_count(key: &str, v: &Value, minus_one_unset: bool) -> Result<Option<u64>> {
    let whole = v.as_i64().map(i128::from).or_else(|| v.as_u64().map(i128::from)).or_else(|| {
        let f = v.as_f64()?;
        (f.is_finite() && f.fract() == 0.0).then_some(f as i128)
    });
    match whole {
        Some(-1) if minus_one_unset => Ok(None),
        Some(n) if n >= 0 => Ok(Some(u64::try_from(n).unwrap_or(u64::MAX))),
        _ if minus_one_unset => bail!(Config, "'{key}' must be a non-negative integer (or -1 for the default), not {v}"),
        _ => bail!(Config, "'{key}' must be a non-negative integer, not {v}"),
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
    /// The sampled token is usually acceptable, so up to [`SAMPLE_TRIES`]
    /// samples are drawn, each time without the tokens rejected before.
    /// Then the most likely remaining tokens are checked in order (at most
    /// [`SCAN_LIMIT`] of them) and the first [`SCAN_KEEP`] acceptable ones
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
        if self.cfg.is_greedy() {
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
        if self.cfg.is_greedy() {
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

    /// `logits` with the repetition penalty applied once to every distinct
    /// token of the last `repetition_window` (as llama.cpp and HF do,
    /// however often the token occurs).
    fn penalized(&self, logits: &[f32], history: &[u32]) -> Vec<f32> {
        let c = &self.cfg;
        let mut logits = logits.to_vec();
        if c.repetition_penalty != 1.0 {
            let mut recent = history[history.len().saturating_sub(c.repetition_window)..].to_vec();
            recent.sort_unstable();
            recent.dedup();
            for t in recent {
                if let Some(l) = logits.get_mut(t as usize) {
                    *l = if *l > 0.0 { *l / c.repetition_penalty } else { *l * c.repetition_penalty };
                }
            }
        }
        logits
    }

    /// Sample from (penalised) `logits` with temperature, top-k, min-p and top-p.
    fn pick(&mut self, logits: &[f32]) -> u32 {
        if self.cfg.is_greedy() {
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

/// Seed of sample `i` of several drawn with `seed`: `seed` itself for the
/// first, so that a single sample is drawn as without asking for several,
/// and output `i` of SplitMix64 seeded with `seed` for the others, so that
/// the samples of nearby seeds do not repeat one another.
pub fn derive_seed(seed: u64, i: usize) -> u64 {
    if i == 0 {
        return seed;
    }
    crate::rng::splitmix64(seed, i as u64)
}

/// Index of the largest value.
pub fn argmax(values: &[f32]) -> u32 {
    values.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
}

#[cfg(test)]
mod tests;
