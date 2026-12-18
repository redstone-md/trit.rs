//! How far a candidate drifts from the base model on the guard anchors:
//! KL(base ‖ candidate) and both models' entropies per reply token,
//! teacher-forced along the base model's sampled replies, the candidate
//! being the model with its adapters on and the base the same model with
//! them off.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{AnchorRole, Anchors};
use crate::data::Tokens;
use crate::improve::ledger::files;
use crate::kernels::softmax::row_max;
use crate::models::Transformer;
use crate::tensor::{no_grad, Tensor};
use crate::{bail, Result};

/// The candidate against the base model on the guard anchors' replies.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct AnchorStats {
    /// Guard anchors measured.
    pub prompts: usize,
    /// Reply tokens measured.
    pub tokens: usize,
    /// Mean KL(base ‖ candidate) per token, in nats.
    pub kl: f64,
    /// The largest mean KL of one anchor…
    pub worst_kl: f64,
    /// …and its line in anchors.jsonl (from 1).
    pub worst_line: usize,
    /// Mean entropy of the base model's next-token distributions, in nats.
    pub base_entropy: f64,
    /// The candidate's.
    pub entropy: f64,
}

impl AnchorStats {
    /// Whether every number is finite.
    pub fn is_finite(&self) -> bool {
        [self.kl, self.worst_kl, self.base_entropy, self.entropy].iter().all(|v| v.is_finite())
    }

    /// These statistics if they measured a guard anchor and are finite
    /// (JSON holds no NaN): what reports keep.
    pub fn kept(self) -> Option<Self> {
        (self.prompts > 0 && self.is_finite()).then_some(self)
    }
}

impl Anchors {
    /// KL and entropies of `model` (the candidate) against itself with its
    /// adapters off (the base) on the replies of the guard anchors, each
    /// position weighing the same; zeros without a guard anchor. Each
    /// position is summed in vocabulary order and the positions in order,
    /// so the numbers do not depend on the number of threads beyond the
    /// forward passes. Fails for replies the model cannot take.
    pub fn divergence(&self, model: &mut Transformer) -> Result<AnchorStats> {
        let (vocab, context) = (model.config().vocab_size, model.config().max_seq_len);
        let mut stats = AnchorStats::default();
        let mut sums = [0.0f64; 3];
        for (i, r) in self.replies().iter().enumerate().filter(|(_, r)| r.role == AnchorRole::Guard && !r.reply_ids.is_empty()) {
            let n = r.reply_ids.len();
            let input: Vec<u32> = r.prompt_ids.iter().chain(&r.reply_ids[..n - 1]).copied().collect();
            if let Some(id) = input.iter().chain(&r.reply_ids).find(|&&id| id as usize >= vocab) {
                bail!(Format, "{} line {}: token {id} is beyond the model's vocabulary of {vocab}", files::ANCHORS, i + 1);
            }
            if input.len() > context {
                bail!(Format, "{} line {}: {} tokens are more than the model's context of {context}", files::ANCHORS, i + 1, input.len());
            }
            let tokens = Tokens::single(&input);
            let base = model.with_adapters_off(|m| reply_logits(m, &tokens, n));
            let cand = reply_logits(model, &tokens, n);
            let width = cand.size(2);
            let (base, cand) = (base.data(), cand.data());
            let rows: Vec<[f64; 3]> = base.par_chunks(width).zip(cand.par_chunks(width)).map(|(b, c)| position(b, c)).collect();
            let anchor = rows.iter().fold([0.0f64; 3], |acc, row| [acc[0] + row[0], acc[1] + row[1], acc[2] + row[2]]);
            // A NaN stays the worst.
            let mean = anchor[0] / n as f64;
            if !stats.worst_kl.is_nan() && (mean.is_nan() || mean > stats.worst_kl || stats.prompts == 0) {
                (stats.worst_kl, stats.worst_line) = (mean, i + 1);
            }
            sums.iter_mut().zip(anchor).for_each(|(s, a)| *s += a);
            stats.prompts += 1;
            stats.tokens += n;
        }
        if stats.tokens > 0 {
            let n = stats.tokens as f64;
            (stats.kl, stats.base_entropy, stats.entropy) = (sums[0] / n, sums[1] / n, sums[2] / n);
        }
        Ok(stats)
    }
}

/// Logits `[1, n, V]` of `model` at the last `n` positions of `tokens`.
fn reply_logits(model: &Transformer, tokens: &Tokens, n: usize) -> Tensor {
    no_grad(|| model.last_logits(&model.forward_hidden(tokens, None), n))
}

/// `[KL_t, H_t(base), H_t(candidate)]` of one position from its two rows
/// of logits, at temperature 1 over the whole vocabulary. With each row
/// shifted by its maximum (`z`), `e = exp(z)`, `S = Σ e`, `A = Σ e·z` and
/// `X = Σ e_base·(z_base − z_cand)`, summed in f64 in one pass:
/// `H = ln S − A / S` and `KL = X / S_base − ln S_base + ln S_cand`.
/// Identical rows give a KL of exactly 0.
pub(super) fn position(base: &[f32], cand: &[f32]) -> [f64; 3] {
    let (max_base, max_cand) = (f64::from(row_max(base)), f64::from(row_max(cand)));
    let [mut s_base, mut a_base, mut s_cand, mut a_cand, mut x] = [0.0f64; 5];
    for (&zb, &zc) in base.iter().zip(cand) {
        let (zb, zc) = (f64::from(zb) - max_base, f64::from(zc) - max_cand);
        let (eb, ec) = (zb.exp(), zc.exp());
        s_base += eb;
        a_base += eb * zb;
        s_cand += ec;
        a_cand += ec * zc;
        x += eb * (zb - zc);
    }
    let (ln_base, ln_cand) = (s_base.ln(), s_cand.ln());
    [x / s_base - ln_base + ln_cand, ln_base - a_base / s_base, ln_cand - a_cand / s_cand]
}
