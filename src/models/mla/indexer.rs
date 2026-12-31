//! DSA indexer of MLA layers: top-k selection of the cached positions.

use rayon::prelude::*;

use crate::kernels::vector::dot;
use crate::models::config::IndexerConfig;
use crate::models::transformer::LayerFactory;
use crate::models::vision::layer_norm_row;
use crate::nn::{join_path, Forward, Init, Module, Param, Projection, ProjectionKind, RotaryEmbedding};
use crate::tensor::Tensor;
use crate::Result;

const POOL_GATE: &str = "index_kpool_compress_gate";
const POOL_BIAS: &str = "index_kpool_compress_ape";

/// DSA indexer of one layer (GLM-5/DeepSeek-V3.2): scores the cached positions
/// against every query so the MLA attention runs over the top-k only.
/// Inference-only like the rest of MLA; HF computes it under `no_grad` anyway
/// (the selection itself is integer and non-differentiable).
///
/// With [`IndexerConfig::pool`] (GLM-5.3-Flash) consecutive tokens share one
/// key. Every token's row is then its key followed by its gate, and the token
/// that completes a group has its key replaced by the group's
/// ([`Self::close_groups`]). Cutting the cache back into a group removes
/// that token too, so the keys of the others are still there to pool anew.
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
    pooling: Option<Pooling>,
    pub(super) cfg: IndexerConfig,
}

/// How the keys of a group are averaged: with a softmax over its tokens, for
/// every channel, of `gate · x + bias[place in the group]`.
struct Pooling {
    /// `[dim, hidden]`.
    gate: Tensor,
    /// `[pool, dim]`.
    bias: Tensor,
}

/// Rotated queries `[rows, heads·dim]` and scaled combining weights
/// `[rows, heads]` of new rows.
pub(super) struct IndexerQueries {
    pub(super) queries: Vec<f32>,
    pub(super) weights: Vec<f32>,
}

impl Indexer {
    pub(super) fn build(f: &mut LayerFactory<'_>, path: &str, cfg: IndexerConfig) -> Result<Self> {
        let c = f.cfg;
        let ipath = join_path(path, "indexer");
        let norm = join_path(&ipath, "k_norm");
        let k_norm_weight = f.builder.tensor(&join_path(&norm, "weight"), &[cfg.head_dim], Init::Ones)?;
        let k_norm_bias = f.builder.tensor(&join_path(&norm, "bias"), &[cfg.head_dim], Init::Zeros)?;
        let pooling = (cfg.pool > 1)
            .then(|| -> Result<_> {
                Ok(Pooling {
                    gate: f.builder.tensor(&join_path(&ipath, POOL_GATE), &[cfg.head_dim, c.hidden_size], Init::Zeros)?,
                    bias: f.builder.tensor(&join_path(&ipath, POOL_BIAS), &[cfg.pool, cfg.head_dim], Init::Zeros)?,
                })
            })
            .transpose()?;
        let mut dense = |name: &str, inp: usize, out: usize| f.projection(&join_path(&ipath, name), inp, out, ProjectionKind::Dense, 0.02);
        Ok(Self {
            wq_b: dense("wq_b", c.mla.map_or(0, |m| m.q_lora_rank), cfg.heads * cfg.head_dim)?,
            wk: dense("wk", c.hidden_size, cfg.head_dim)?,
            k_norm_weight,
            k_norm_bias,
            weights_proj: dense("weights_proj", c.hidden_size, cfg.heads)?,
            pooling,
            cfg,
        })
    }

    /// The rows `[rows, row_width]` to cache for the inputs `x: [B, T, H]`
    /// at positions from `start` on: `layernorm(wk(x))`, its first `rd`
    /// channels rotated by `rope`, and the gates to pool the keys with.
    pub(super) fn rows(&self, x: &Tensor, rope: Option<(&RotaryEmbedding, usize)>, start: usize) -> Vec<f32> {
        let (dim, b, t) = (self.cfg.head_dim, x.size(0), x.size(1));
        let mut keys = self.wk.forward(x).to_vec();
        let (w, bias) = (self.k_norm_weight.data(), self.k_norm_bias.data());
        for row in keys.chunks_exact_mut(dim) {
            layer_norm_row(row, &w, &bias, 1e-6);
        }
        if let Some((rope, rd)) = rope {
            rope_leading(&mut keys, [b, t, 1, dim], rd, rope, start);
        }
        let Some(pooling) = &self.pooling else { return keys };
        let (inputs, gate) = (x.to_vec(), pooling.gate.data());
        let hidden = x.size(2);
        let mut rows = vec![0.0f32; b * t * 2 * dim];
        rows.par_chunks_mut(2 * dim).zip(inputs.par_chunks(hidden)).zip(keys.par_chunks(dim)).for_each(|((row, x), key)| {
            row[..dim].copy_from_slice(key);
            row[dim..].iter_mut().zip(gate.chunks_exact(hidden)).for_each(|(g, w)| *g = dot(w, x));
        });
        rows
    }

    /// The queries of the inputs `x: [B, T, H]` with the query latents `latent`.
    pub(super) fn queries(&self, x: &Tensor, latent: &Tensor, rope: Option<(&RotaryEmbedding, usize)>, start: usize) -> IndexerQueries {
        let (dim, heads) = (self.cfg.head_dim, self.cfg.heads);
        let mut queries = self.wq_b.forward(latent).to_vec();
        if let Some((rope, rd)) = rope {
            rope_leading(&mut queries, [x.size(0), x.size(1), heads, dim], rd, rope, start);
        }
        let mut weights = self.weights_proj.forward(x).to_vec();
        let scale = 1.0 / (heads as f32).sqrt();
        weights.iter_mut().for_each(|v| *v *= scale);
        IndexerQueries { queries, weights }
    }

    /// Pool the keys of the groups completed by the rows from `from` on of
    /// one sequence's `rows`.
    pub(super) fn close_groups(&self, rows: &mut [f32], from: usize) {
        let Some(pooling) = &self.pooling else { return };
        let (dim, pool, bias) = (self.cfg.head_dim, self.cfg.pool, pooling.bias.data());
        for group in rows.chunks_exact_mut(pool * 2 * dim).skip(from / pool) {
            let mut key = vec![0.0f32; dim];
            for (c, key) in key.iter_mut().enumerate() {
                let logit = |i: usize| group[i * 2 * dim + dim + c] + bias[i * dim + c];
                let max = (0..pool).map(logit).fold(f32::NEG_INFINITY, f32::max);
                let sum: f32 = (0..pool).map(|i| (logit(i) - max).exp()).sum();
                *key = (0..pool).map(|i| (logit(i) - max).exp() / sum * group[i * 2 * dim + c]).sum();
            }
            group[(pool - 1) * 2 * dim..][..dim].copy_from_slice(&key);
        }
    }

    /// Positions that each of the `t` query rows of one sequence attends
    /// over, ascending: those of its `topk / pool` best groups among the
    /// complete ones (its own position included), then those of the
    /// unfinished group. `rows` are the sequence's cached rows, `kv_len` of
    /// them, the queries' own the last.
    pub(super) fn select(&self, rows: &[f32], kv_len: usize, queries: &[f32], weights: &[f32], t: usize) -> Vec<Vec<u32>> {
        let IndexerConfig { heads, head_dim: dim, topk, pool } = self.cfg;
        let (width, best) = (self.cfg.row_width(), topk / pool);
        let inv = 1.0 / (dim as f32).sqrt();
        let score = |query: &[f32], weights: &[f32], group: usize| -> f32 {
            let key = &rows[((group + 1) * pool - 1) * width..][..dim];
            query.chunks_exact(dim).zip(weights).map(|(q, w)| w * (dot(q, key) * inv).max(0.0)).sum()
        };
        (0..t)
            .into_par_iter()
            .map(|i| {
                let eligible = kv_len - t + i + 1;
                let groups = eligible / pool;
                let chosen: Vec<u32> = if groups <= best {
                    (0..groups as u32).collect()
                } else {
                    let (q, w) = (&queries[i * heads * dim..(i + 1) * heads * dim], &weights[i * heads..(i + 1) * heads]);
                    topk_positions(&(0..groups).map(|g| score(q, w, g)).collect::<Vec<_>>(), best)
                };
                let pool = pool as u32;
                chosen.into_iter().flat_map(|g| g * pool..(g + 1) * pool).chain(groups as u32 * pool..eligible as u32).collect()
            })
            .collect()
    }
}

/// Rotary of the first `rd` channels of every head of `[b, t, heads, dim]`,
/// in place — the DSA indexer keeps its rotary slice FIRST (the main
/// attention keeps it last).
fn rope_leading(data: &mut [f32], [b, t, heads, dim]: [usize; 4], rd: usize, rope: &RotaryEmbedding, start: usize) {
    let part: Vec<f32> = data.chunks_exact(dim).flat_map(|head| &head[..rd]).copied().collect();
    let rotated = rope.apply_interleaved(&Tensor::from_vec(part, [b, t, heads, rd]), start).to_vec();
    data.chunks_exact_mut(dim).zip(rotated.chunks_exact(rd)).for_each(|(head, r)| head[..rd].copy_from_slice(r));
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

impl Module for Indexer {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            ("wq_b".into(), self.wq_b.as_ref() as &dyn Module),
            ("wk".into(), self.wk.as_ref() as &dyn Module),
            ("weights_proj".into(), self.weights_proj.as_ref() as &dyn Module),
        ]
    }

    fn own_params(&self) -> Vec<Param> {
        let mut params = vec![
            Param::dense(&join_path("k_norm", "weight"), &self.k_norm_weight),
            Param::dense(&join_path("k_norm", "bias"), &self.k_norm_bias),
        ];
        if let Some(p) = &self.pooling {
            params.extend([Param::dense(POOL_GATE, &p.gate), Param::dense(POOL_BIAS, &p.bias)]);
        }
        params
    }
}
