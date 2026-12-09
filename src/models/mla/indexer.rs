//! DSA indexer of MLA layers: top-k selection of the cached positions.

use crate::models::config::IndexerConfig;
use crate::models::transformer::LayerFactory;
use crate::models::vision::layer_norm_row;
use crate::nn::{join_path, Forward, Init, Module, Projection, RotaryEmbedding};
use crate::tensor::Tensor;
use crate::Result;

/// DSA indexer of one layer (GLM-5/DeepSeek-V3.2): scores the cached positions
/// against every query so the MLA attention runs over the top-k only.
/// Inference-only like the rest of MLA; HF computes it under `no_grad` anyway
/// (the selection itself is integer and non-differentiable).
pub struct Indexer {
    /// Query projection from the MLA query latent `[heads*dim, q_lora_rank]`.
    pub(super) wq_b: Box<dyn Projection>,
    /// Shared key projection from the input `[dim, hidden]`.
    wk: Box<dyn Projection>,
    /// LayerNorm(dim) of the keys — with weight AND bias, unlike the RMSNorms.
    k_norm_weight: Tensor,
    k_norm_bias: Tensor,
    /// Per-head combining weights `[heads, hidden]`.
    weights_proj: Box<dyn Projection>,
    pub(super) cfg: IndexerConfig,
}

impl Indexer {
    pub(super) fn build(f: &mut LayerFactory<'_>, path: &str, cfg: IndexerConfig) -> Result<Self> {
        let c = f.cfg;
        let ipath = join_path(path, "indexer");
        let norm_w = f.builder.tensor(&join_path(&join_path(&ipath, "k_norm"), "weight"), &[cfg.head_dim], Init::Ones)?;
        let norm_b = f.builder.tensor(&join_path(&join_path(&ipath, "k_norm"), "bias"), &[cfg.head_dim], Init::Zeros)?;
        Ok(Self {
            wq_b: f.projection(
                &join_path(&ipath, "wq_b"),
                c.mla.map_or(0, |m| m.q_lora_rank),
                cfg.heads * cfg.head_dim,
                crate::nn::ProjectionKind::Dense,
                0.02,
            )?,
            wk: f.projection(&join_path(&ipath, "wk"), c.hidden_size, cfg.head_dim, crate::nn::ProjectionKind::Dense, 0.02)?,
            k_norm_weight: norm_w,
            k_norm_bias: norm_b,
            weights_proj: f.projection(
                &join_path(&ipath, "weights_proj"),
                c.hidden_size,
                cfg.heads,
                crate::nn::ProjectionKind::Dense,
                0.02,
            )?,
            cfg,
        })
    }

    /// `layernorm(wk(x))` rows `[rows, dim]` — before rotary.
    pub(super) fn keys(&self, x: &Tensor) -> Vec<f32> {
        let dim = self.cfg.head_dim;
        let mut k = self.wk.forward(x).to_vec();
        let (w, b) = (self.k_norm_weight.data(), self.k_norm_bias.data());
        for row in k.chunks_exact_mut(dim) {
            layer_norm_row(row, &w, &b, 1e-6);
        }
        k
    }

    /// Scaled per-head combining weights of the rows: `weights_proj(x)/sqrt(heads)`,
    /// `[rows, heads]`.
    pub(super) fn weights(&self, x: &Tensor) -> Vec<f32> {
        let mut w = self.weights_proj.forward(x).to_vec();
        let scale = 1.0 / (self.cfg.heads as f32).sqrt();
        w.iter_mut().for_each(|v| *v *= scale);
        w
    }
}

/// Rotary of the first `rd` dimensions of every row/head, in place — the DSA
/// indexer keeps its rotary slice FIRST (the main attention keeps it last).
#[allow(clippy::too_many_arguments)]
pub(super) fn rope_indexer_slice(
    data: &mut [f32],
    rows: usize,
    heads: usize,
    dim: usize,
    rd: usize,
    rope: &RotaryEmbedding,
    b: usize,
    t: usize,
    start: usize,
) {
    let mut part = vec![0.0f32; rows * heads * rd];
    for r in 0..rows {
        for h in 0..heads {
            let src = (r * heads + h) * dim;
            part[(r * heads + h) * rd..(r * heads + h + 1) * rd].copy_from_slice(&data[src..src + rd]);
        }
    }
    let rotated = rope.apply_interleaved(&Tensor::from_vec(part, [b, t, heads, rd]), start).to_vec();
    for r in 0..rows {
        for h in 0..heads {
            let dst = (r * heads + h) * dim;
            data[dst..dst + rd].copy_from_slice(&rotated[(r * heads + h) * rd..(r * heads + h + 1) * rd]);
        }
    }
}

/// The `k` best positions of `scores` — by descending score, ties by ascending
/// position — returned in ascending order, so attention over them iterates the
/// cache rows in the same order dense attention would (bitwise reproducible,
/// cache-friendly).
fn topk_positions(scores: &[f32], k: usize) -> Vec<u32> {
    let mut order: Vec<u32> = (0..scores.len() as u32).collect();
    order.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]).then(a.cmp(&b)));
    order.truncate(k.min(scores.len()));
    order.sort_unstable();
    order
}

/// Index lists of the `t` query rows of one batch entry: every query scored
/// against the eligible indexer keys (`t ≤ s`, own position included) and
/// truncated to the `topk` best. `ikeys` are the cached rows `[kv_len, dim]`;
/// `iq`/`iw` the batch's rotated queries `[t, heads·dim]` and scaled combining
/// weights `[t, heads]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn dsa_select(
    ikeys: &[f32],
    kv_len: usize,
    iq: &[f32],
    iw: &[f32],
    t: usize,
    heads: usize,
    dim: usize,
    topk: usize,
) -> Vec<Vec<u32>> {
    let inv = 1.0 / (dim as f32).sqrt();
    (0..t)
        .map(|i| {
            let eligible = kv_len - t + i + 1;
            let qv = &iq[i * heads * dim..(i + 1) * heads * dim];
            let wv = &iw[i * heads..(i + 1) * heads];
            let mut scores = vec![0.0f32; eligible];
            for pos in 0..eligible {
                let k = &ikeys[pos * dim..(pos + 1) * dim];
                let mut acc = 0.0f32;
                for h in 0..heads {
                    let q = &qv[h * dim..(h + 1) * dim];
                    let raw: f32 = q.iter().zip(k).map(|(&a, &b)| a * b).sum::<f32>() * inv;
                    acc += wv[h] * raw.max(0.0);
                }
                scores[pos] = acc;
            }
            topk_positions(&scores, topk)
        })
        .collect()
}

impl Module for Indexer {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            ("wq_b".into(), self.wq_b.as_ref() as &dyn Module),
            ("wk".into(), self.wk.as_ref() as &dyn Module),
            ("weights_proj".into(), self.weights_proj.as_ref() as &dyn Module),
        ]
    }

    fn own_params(&self) -> Vec<crate::nn::Param> {
        vec![
            crate::nn::Param::dense(&join_path("k_norm", "weight"), &self.k_norm_weight),
            crate::nn::Param::dense(&join_path("k_norm", "bias"), &self.k_norm_bias),
        ]
    }
}
