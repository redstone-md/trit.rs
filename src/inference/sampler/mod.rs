//! Next-token sampling: temperature, top-k, top-p, min-p, penalties for
//! repeated tokens and logit biases.

mod config;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::kernels::softmax::{row_max, softmax_inplace};
use config::BAN;

pub use config::{json_count, SamplingConfig, MAX_BIASES};

/// Stateful sampler (owns its random generator for reproducibility).
pub struct Sampler {
    cfg: SamplingConfig,
    rng: StdRng,
    banned: Arc<HashSet<u32>>,
}

impl Sampler {
    pub fn new(cfg: SamplingConfig) -> Self {
        let rng = cfg.seed.map_or_else(StdRng::from_entropy, StdRng::seed_from_u64);
        let banned = cfg.logit_bias.iter().filter(|(_, bias)| *bias <= BAN).map(|b| b.0).collect();
        Self { cfg, rng, banned: Arc::new(banned) }
    }

    /// The tokens that the logit biases ban.
    pub(super) fn banned(&self) -> Arc<HashSet<u32>> {
        self.banned.clone()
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

    /// `logits` with the biases added and then the penalties of the tokens
    /// among the last `repetition_window` applied, as llama.cpp does: the
    /// repetition penalty and the presence penalty once to every distinct
    /// one, the frequency penalty as many times as it occurs. The logit of a
    /// banned token becomes negative infinity, which nothing can sample.
    fn penalized(&self, logits: &[f32], history: &[u32]) -> Vec<f32> {
        let c = &self.cfg;
        let mut logits = logits.to_vec();
        for &(token, bias) in &c.logit_bias {
            if let Some(l) = logits.get_mut(token as usize) {
                *l = if bias <= BAN { f32::NEG_INFINITY } else { *l + bias };
            }
        }
        if (c.repetition_penalty, c.presence_penalty, c.frequency_penalty) != (1.0, 0.0, 0.0) {
            let mut recent = history[history.len().saturating_sub(c.repetition_window)..].to_vec();
            recent.sort_unstable();
            for run in recent.chunk_by(|a, b| a == b) {
                if let Some(l) = logits.get_mut(run[0] as usize) {
                    *l = if *l > 0.0 { *l / c.repetition_penalty } else { *l * c.repetition_penalty };
                    *l -= run.len() as f32 * c.frequency_penalty + c.presence_penalty;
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
    /// min-p and top-p, with their weights; never a banned one, unless all are.
    fn filtered(&self, logits: &[f32]) -> Distribution {
        let c = &self.cfg;
        // Min-p alone usually leaves a few tokens: those that it is sure to
        // drop are not worth sorting (the exact cut is made below).
        let limited = c.top_k > 0 && c.top_k < logits.len();
        let max = (c.min_p > 0.0 && !limited).then(|| row_max(logits));
        let floor = max.map_or(f32::NEG_INFINITY, |max| min_p_floor(max, c));
        let scaled = |l: f32| l / c.temperature;
        let mut cand: Vec<(u32, f32)> = Vec::with_capacity(if limited { logits.len() } else { 0 });
        let possible = logits.iter().enumerate().filter(|(_, &l)| l >= floor && l > f32::NEG_INFINITY);
        cand.extend(possible.map(|(i, &l)| (i as u32, scaled(l))));
        if cand.is_empty() {
            return Distribution::one_hot(argmax(logits));
        }
        // Most likely first; ties in token order, however many tokens are sorted.
        let by_logit = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if limited && c.top_k < cand.len() {
            cand.select_nth_unstable_by(c.top_k - 1, by_logit);
            cand.truncate(c.top_k);
        }
        cand.sort_unstable_by(by_logit);

        let mut probs: Vec<f32> = cand.iter().map(|c| c.1).collect();
        // Top-p counts the probability of the tokens left out above too.
        let mut top_p = c.top_p;
        if let Some(max) = max.filter(|_| top_p < 1.0) {
            let weight = |l: f32| f64::from((l - scaled(max)).exp());
            let all: f64 = logits.iter().map(|&l| weight(scaled(l))).sum();
            let kept: f64 = probs.iter().map(|&l| weight(l)).sum();
            top_p = (f64::from(top_p) * all / kept) as f32;
        }
        softmax_inplace(&mut probs);

        let mut keep = probs.len();
        if c.min_p > 0.0 {
            let floor = c.min_p * probs[0];
            keep = keep.min(probs.iter().position(|&p| p < floor).unwrap_or(keep).max(1));
        }
        if top_p < 1.0 {
            let mut acc = 0.0;
            for (i, p) in probs.iter().enumerate().take(keep) {
                acc += p;
                if acc >= top_p {
                    keep = i + 1;
                    break;
                }
            }
        }

        probs.truncate(keep);
        Distribution::new(cand[..keep].iter().map(|c| c.0).collect(), probs)
    }
}

/// A logit just below the least one that min-p keeps when `max` is the
/// largest: the margin covers the rounding of the exponentials and of the
/// division by the temperature.
fn min_p_floor(max: f32, c: &SamplingConfig) -> f32 {
    max + c.min_p.ln() * c.temperature - (1e-3 * c.temperature + 1e-6 * max.abs())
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
