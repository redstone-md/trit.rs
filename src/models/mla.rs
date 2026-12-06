//! Multi-head latent attention (MLA) of DeepSeek-V2/V3, GLM-5.x, Kimi K2/K3
//! and GLM-4.7-Flash.
//!
//! Keys and values are never materialized per head: every token's cache row
//! is the compressed latent `c_kv` plus the shared rotary key (576 elements at
//! GLM-5 geometry instead of the 16384 of expanded K/V). Attention runs in the
//! *absorbed* form, which is exact by associativity:
//!
//! ```text
//! q_nope[h] · k_nope[h] = q_nope[h] · (W_k[h] c_kv) = (W_k[h]ᵀ q_nope[h]) · c_kv
//! ```
//!
//! so the per-head query is projected into latent space once per token and the
//! dot products run against the shared cache rows directly — MLA degenerates
//! to MQA of width `kv_lora_rank + qk_rope_head_dim`. The output stays in
//! latent space and is expanded per head by `W_v[h]` before `o_proj`.
//!
//! Inference-only: the imperative per-head matvecs record no gradients.
//! Rotation uses the interleaved (GPT-J) pair layout and applies only to the
//! `qk_rope_head_dim` slice; scaling is `qk_head_dim^-0.5` (YaRN mscale of
//! DeepSeek/Kimi K2 is not yet applied — their no-YaRN configurations, e.g.
//! GLM-5, are exact).

use rayon::prelude::*;

use super::config::MlaConfig;
use super::kv_cache::LayerCache;
use super::transformer::LayerFactory;
use crate::kernels::attention::{self, AttentionShape};
use crate::nn::{join_path, Forward, Init, Module, Positions, Projection, RMSNorm, RotaryEmbedding};
use crate::tensor::Tensor;
use crate::Result;

/// HuggingFace module names inside `self_attn`.
pub const Q_A_PROJ: &str = "q_a_proj";
pub const Q_A_NORM: &str = "q_a_layernorm";
pub const Q_B_PROJ: &str = "q_b_proj";
pub const KV_A_PROJ: &str = "kv_a_proj_with_mqa";
pub const KV_A_NORM: &str = "kv_a_layernorm";
pub const KV_B_PROJ: &str = "kv_b_proj";
pub const O_PROJ: &str = "o_proj";

/// One MLA attention layer. `kv_b` stays dense: its rows are read directly by
/// the per-head absorption/expansion matvecs, while every other projection is
/// an ordinary (possibly packed ternary) matmul.
pub struct Mla {
    /// Query low-rank path (absent entirely when `q_lora_rank == 0`,
    /// e.g. DeepSeek-V2 projecting queries directly).
    q_a_proj: Option<Box<dyn Projection>>,
    q_a_norm: Option<RMSNorm>,
    q_b_proj: Option<Box<dyn Projection>>,
    q_proj: Option<Box<dyn Projection>>,
    kv_a_proj: Box<dyn Projection>,
    kv_a_norm: RMSNorm,
    /// `[heads * (nope + v), kv_lora]` dense weight of the joint K/V up-projection.
    kv_b: Tensor,
    o_proj: Box<dyn Projection>,
    indexer: Option<Indexer>,
    /// GLM-5.2/5.3 shared-indexer layer: no own indexer, reuses the indices
    /// threaded from the most recent full-indexer layer.
    shared_indexer: bool,
    rope: RotaryEmbedding,
    cfg: MlaConfig,
    heads: usize,
    /// Squared YaRN attention gain folded into the softmax scale (1.0 without scaling).
    gain_sq: f32,
}

/// DSA indexer of one layer (GLM-5/DeepSeek-V3.2): scores the cached positions
/// against every query so the MLA attention runs over the top-k only.
/// Inference-only like the rest of MLA; HF computes it under `no_grad` anyway
/// (the selection itself is integer and non-differentiable).
pub struct Indexer {
    /// Query projection from the MLA query latent `[heads*dim, q_lora_rank]`.
    wq_b: Box<dyn Projection>,
    /// Shared key projection from the input `[dim, hidden]`.
    wk: Box<dyn Projection>,
    /// LayerNorm(dim) of the keys — with weight AND bias, unlike the RMSNorms.
    k_norm_weight: Tensor,
    k_norm_bias: Tensor,
    /// Per-head combining weights `[heads, hidden]`.
    weights_proj: Box<dyn Projection>,
    cfg: crate::models::config::IndexerConfig,
}

impl Indexer {
    fn build(f: &mut LayerFactory<'_>, path: &str, cfg: crate::models::config::IndexerConfig) -> Result<Self> {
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
    fn keys(&self, x: &Tensor) -> Vec<f32> {
        let dim = self.cfg.head_dim;
        let mut k = self.wk.forward(x).to_vec();
        let (w, b) = (self.k_norm_weight.data(), self.k_norm_bias.data());
        for row in k.chunks_exact_mut(dim) {
            let mean = row.iter().sum::<f32>() / dim as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
            let inv = 1.0 / (var + 1e-6).sqrt();
            for (j, v) in row.iter_mut().enumerate() {
                *v = (*v - mean) * inv * w[j] + b[j];
            }
        }
        k
    }

    /// Scaled per-head combining weights of the rows: `weights_proj(x)/sqrt(heads)`,
    /// `[rows, heads]`.
    fn weights(&self, x: &Tensor) -> Vec<f32> {
        let mut w = self.weights_proj.forward(x).to_vec();
        let scale = 1.0 / (self.cfg.heads as f32).sqrt();
        w.iter_mut().for_each(|v| *v *= scale);
        w
    }
}

/// Rotary of the first `rd` dimensions of every row/head, in place — the DSA
/// indexer keeps its rotary slice FIRST (the main attention keeps it last).
fn rope_indexer_slice(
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
fn dsa_select(ikeys: &[f32], kv_len: usize, iq: &[f32], iw: &[f32], t: usize, heads: usize, dim: usize, topk: usize) -> Vec<Vec<u32>> {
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

impl Mla {
    pub(super) fn build(f: &mut LayerFactory<'_>, path: &str, cfg: &MlaConfig, layer: usize) -> Result<Self> {
        let c = f.cfg;
        let (h, heads) = (c.hidden_size, c.num_heads);
        let q_out = heads * cfg.qk_head_dim();
        let (q_a_proj, q_a_norm, q_b_proj, q_proj) = if cfg.q_lora_rank > 0 {
            (
                Some(f.projection(&join_path(path, Q_A_PROJ), h, cfg.q_lora_rank, crate::nn::ProjectionKind::Dense, 0.02)?),
                Some(f.norm_of(&join_path(path, Q_A_NORM), cfg.q_lora_rank)?),
                Some(f.projection(&join_path(path, Q_B_PROJ), cfg.q_lora_rank, q_out, crate::nn::ProjectionKind::Dense, 0.02)?),
                None,
            )
        } else {
            (None, None, None, Some(f.projection(&join_path(path, "q_proj"), h, q_out, crate::nn::ProjectionKind::Dense, 0.02)?))
        };
        let kv_a_proj = f.projection(&join_path(path, KV_A_PROJ), h, cfg.cache_width(), crate::nn::ProjectionKind::Dense, 0.02)?;
        let kv_a_norm = f.norm_of(&join_path(path, KV_A_NORM), cfg.kv_lora_rank)?;
        let kv_b = f.builder.tensor(
            &join_path(&join_path(path, KV_B_PROJ), "weight"),
            &[heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank],
            Init::Normal { mean: 0.0, std: 0.02 },
        )?;
        let o_proj = f.block_projection(&join_path(path, O_PROJ), heads * cfg.v_head_dim, h, true)?;
        // Shared-indexer layers (GLM-5.2/5.3) carry no indexer weights at all —
        // they reuse the indices threaded from the last full-indexer layer.
        let indexer = match f.cfg.indexer {
            Some(icfg) if f.cfg.indexer_full(layer) => Some(Indexer::build(f, path, icfg)?),
            _ => None,
        };
        Ok(Self {
            q_a_proj,
            q_a_norm,
            q_b_proj,
            q_proj,
            kv_a_proj,
            kv_a_norm,
            kv_b,
            o_proj,
            shared_indexer: f.cfg.indexer.is_some() && indexer.is_none(),
            indexer,
            rope: RotaryEmbedding::interleaved_scaled(cfg.qk_rope_head_dim, c.max_seq_len, c.rope_theta, c.rope_scaling.as_ref()),
            cfg: *cfg,
            heads,
            gain_sq: {
                let g = RotaryEmbedding::attention_gain(c.rope_scaling.as_ref());
                g * g
            },
        })
    }

    /// `x: [B, T, H]` → `[B, T, H]`, attending over `cache` when given.
    /// `link` threads the DSA top-k indices between the layers of one forward
    /// pass: full-indexer layers overwrite it, shared-indexer layers read it.
    pub fn forward(
        &self,
        x: &Tensor,
        positions: &Positions<'_>,
        cache: Option<&mut LayerCache>,
        link: &mut Option<Vec<Vec<u32>>>,
    ) -> Tensor {
        let start = match positions {
            Positions::From(start) => *start,
            Positions::Grid(_) => panic!("MLA does not support grid positions"),
        };
        let (b, t, _) = (x.size(0), x.size(1), x.size(2));
        let cfg = &self.cfg;
        let (nope, rd, vl) = (cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.kv_lora_rank);
        let heads = self.heads;

        // ── queries ─────────────────────────────────────────────────────
        let (q, q_resid) = match (&self.q_a_proj, &self.q_proj) {
            (Some(qa), _) => {
                let q_resid = self.q_a_norm.as_ref().unwrap().forward(&qa.forward(x));
                (self.q_b_proj.as_ref().unwrap().forward(&q_resid).to_vec(), Some(q_resid))
            }
            (None, Some(qp)) => (qp.forward(x).to_vec(), None),
            _ => unreachable!(),
        }; // [B,T,heads*(nope+rope)]

        // ── compressed keys/values ───────────────────────────────────────
        let compressed = self.kv_a_proj.forward(x).to_vec(); // [B,T,vl+rd]
        let rows = b * t;
        let mut latents = vec![0.0f32; rows * vl];
        for r in 0..rows {
            latents[r * vl..(r + 1) * vl].copy_from_slice(&compressed[r * (vl + rd)..r * (vl + rd) + vl]);
        }
        let c_kv = self.kv_a_norm.forward(&Tensor::from_vec(latents, [rows, vl])).to_vec();

        // Rotary: interleaved over the rope slice only. k_rot is one shared head.
        let mut k_rot = Tensor::from_vec(
            (0..rows).flat_map(|r| compressed[r * (vl + rd) + vl..(r + 1) * (vl + rd)].to_vec()).collect::<Vec<_>>(),
            [b, t, 1, rd],
        );
        k_rot = self.rope.apply_interleaved(&k_rot, start);

        // q rope slice: per head, after the nope part.
        let mut q_rot = vec![0.0f32; rows * heads * rd];
        for r in 0..rows {
            for hh in 0..heads {
                let src = r * heads * (nope + rd) + hh * (nope + rd) + nope;
                q_rot[(r * heads + hh) * rd..(r * heads + hh + 1) * rd].copy_from_slice(&q[src..src + rd]);
            }
        }
        let q_rot = self.rope.apply_interleaved(&Tensor::from_vec(q_rot, [b, t, heads, rd]), start).to_vec();

        // ── cache rows: cat(c_kv, k_rot) ────────────────────────────────
        let width = cfg.cache_width();
        let mut rows_kv = vec![0.0f32; rows * width];
        let k_rot_v = k_rot.to_vec();
        for r in 0..rows {
            rows_kv[r * width..r * width + vl].copy_from_slice(&c_kv[r * vl..(r + 1) * vl]);
            rows_kv[r * width + vl..(r + 1) * width].copy_from_slice(&k_rot_v[r * rd..(r + 1) * rd]);
        }

        // ── absorbed queries: qa[h] = W_k[h]ᵀ q_nope[h], then cat(qa, q_rot) ──
        let kv_b = self.kv_b.data();
        let stride = nope + cfg.v_head_dim;
        let mut queries = vec![0.0f32; rows * heads * width];
        queries.par_chunks_mut(heads * width).enumerate().for_each(|(r, qr)| {
            for hh in 0..heads {
                let wk = &kv_b[hh * stride * vl..(hh * stride + nope) * vl]; // [nope, vl] rows
                let qn = &q[r * heads * (nope + rd) + hh * (nope + rd)..r * heads * (nope + rd) + hh * (nope + rd) + nope];
                let out = &mut qr[hh * width..hh * width + vl];
                // out[j] = Σ_d qn[d] · W_k[h][d][j] — columnwise accumulation.
                for d in 0..nope {
                    let a = qn[d];
                    if a != 0.0 {
                        let row = &wk[d * vl..(d + 1) * vl];
                        out.iter_mut().zip(row).for_each(|(o, &w)| *o += a * w);
                    }
                }
                qr[hh * width + vl..(hh + 1) * width].copy_from_slice(&q_rot[(r * heads + hh) * rd..(r * heads + hh + 1) * rd]);
            }
        });

        // ── DSA indexer keys/queries/weights of the new rows ────────────
        // The keys are position-immutable once written; scoring happens after
        // the cache append below, where all positions are in place.
        let indexer_rows = self.indexer.as_ref().map(|idx| {
            let idim = idx.cfg.head_dim;
            let ih = idx.cfg.heads;
            let rd2 = cfg.qk_rope_head_dim;
            let mut ikeys = idx.keys(x); // [rows, idim], rope slice first
            rope_indexer_slice(&mut ikeys, rows, 1, idim, rd2, &self.rope, b, t, start);
            let qr = q_resid.as_ref().expect("DSA indexer needs the low-rank query path");
            let mut iq = idx.wq_b.forward(qr).to_vec(); // [rows, ih*idim]
            rope_indexer_slice(&mut iq, rows, ih, idim, rd2, &self.rope, b, t, start);
            let iw = idx.weights(x); // [rows, ih], already scaled
            (ikeys, iq, iw)
        });

        // ── attention over the compressed rows (MQA, one kv head) ───────
        let scale = self.gain_sq / (cfg.qk_head_dim() as f32).sqrt();
        let mut attn = vec![0.0f32; rows * heads * width];
        let kv_src = std::borrow::Cow::Borrowed(&rows_kv[..]);
        match cache {
            None => {
                // Without a cache every position is a new row; full-indexer
                // layers score them directly, shared layers reuse the link.
                let lists = match (&indexer_rows, self.shared_indexer) {
                    (Some((ikeys, iq, iw)), _) => {
                        let idx = self.indexer.as_ref().unwrap();
                        let (ih, idim) = (idx.cfg.heads, idx.cfg.head_dim);
                        let mut all = Vec::new();
                        for batch in 0..b {
                            let keys = &ikeys[batch * t * idim..(batch + 1) * t * idim];
                            let bt = batch * t;
                            all.extend(dsa_select(
                                keys,
                                t,
                                &iq[bt * ih * idim..(bt + t) * ih * idim],
                                &iw[bt * ih..(bt + t) * ih],
                                t,
                                ih,
                                idim,
                                idx.cfg.topk,
                            ));
                        }
                        *link = Some(all.clone());
                        Some(all)
                    }
                    (None, true) => Some(link.clone().expect("shared-indexer layer before any full-indexer layer")),
                    _ => None,
                };
                for batch in 0..b {
                    let shape = AttentionShape {
                        batch: 1,
                        q_len: t,
                        kv_len: t,
                        q_heads: heads,
                        kv_heads: 1,
                        head_dim: width,
                        kv_batch_stride: t * width,
                        causal: true,
                        scale,
                        window: None,
                    };
                    let q_off = batch * t * heads * width;
                    let k_off = batch * t * width;
                    match &lists {
                        Some(lists) => {
                            let refs: Vec<&[u32]> = lists[batch * t..(batch + 1) * t].iter().map(Vec::as_slice).collect();
                            attention::forward_indexed(
                                &shape,
                                &queries[q_off..q_off + t * heads * width],
                                &kv_src[k_off..k_off + t * width],
                                &kv_src[k_off..k_off + t * width],
                                &refs,
                                &mut attn[q_off..q_off + t * heads * width],
                            );
                        }
                        None => attention::forward(
                            &shape,
                            &queries[q_off..q_off + t * heads * width],
                            &kv_src[k_off..k_off + t * width],
                            &kv_src[k_off..k_off + t * width],
                            &mut attn[q_off..q_off + t * heads * width],
                            None,
                        ),
                    }
                }
            }
            Some(cache) => {
                cache.append(&rows_kv, &rows_kv, t);
                if let Some((ikeys, _, _)) = &indexer_rows {
                    cache.append_indexer(ikeys, t);
                }
                let kv_len = cache.len();
                // Full-indexer layers score the fresh cache and publish the
                // indices; shared layers reuse the last published selection.
                let lists = match (&indexer_rows, self.shared_indexer) {
                    (Some((_, iq, iw)), _) => {
                        let idx = self.indexer.as_ref().unwrap();
                        let (ih, idim) = (idx.cfg.heads, idx.cfg.head_dim);
                        let mut all = Vec::new();
                        for batch in 0..b {
                            let bt = batch * t;
                            all.extend(dsa_select(
                                cache.indexer_keys(batch),
                                kv_len,
                                &iq[bt * ih * idim..(bt + t) * ih * idim],
                                &iw[bt * ih..(bt + t) * ih],
                                t,
                                ih,
                                idim,
                                idx.cfg.topk,
                            ));
                        }
                        *link = Some(all.clone());
                        Some(all)
                    }
                    (None, true) => Some(link.clone().expect("shared-indexer layer before any full-indexer layer")),
                    _ => None,
                };
                for batch in 0..b {
                    let shape = AttentionShape {
                        batch: 1,
                        q_len: t,
                        kv_len,
                        q_heads: heads,
                        kv_heads: 1,
                        head_dim: width,
                        kv_batch_stride: cache.batch_stride(),
                        causal: true,
                        scale,
                        window: None,
                    };
                    let q_off = batch * t * heads * width;
                    match &lists {
                        Some(lists) => {
                            let refs: Vec<&[u32]> = lists[batch * t..(batch + 1) * t].iter().map(Vec::as_slice).collect();
                            cache.attend_indexed(
                                &shape,
                                &queries[q_off..q_off + t * heads * width],
                                &refs,
                                &mut attn[q_off..q_off + t * heads * width],
                            );
                        }
                        None => {
                            cache.attend(&shape, &queries[q_off..q_off + t * heads * width], &mut attn[q_off..q_off + t * heads * width])
                        }
                    }
                }
            }
        }

        // ── expand values: out_v[h] = W_v[h] · attn_latent[h] ───────────
        let vd = cfg.v_head_dim;
        let mut expanded = vec![0.0f32; rows * heads * vd];
        expanded.par_chunks_mut(heads * vd).enumerate().for_each(|(r, er)| {
            for hh in 0..heads {
                let latent = &attn[r * heads * width + hh * width..r * heads * width + hh * width + vl];
                let wv = &kv_b[(hh * stride + nope) * vl..(hh * stride + nope + vd) * vl]; // [vd, vl] rows
                let out = &mut er[hh * vd..(hh + 1) * vd];
                for row in 0..vd {
                    let w = &wv[row * vl..(row + 1) * vl];
                    out[row] = w.iter().zip(latent).map(|(&a, &b)| a * b).sum();
                }
            }
        });

        let merged = Tensor::from_vec(expanded, [b, t, heads * vd]);
        self.o_proj.forward(&merged)
    }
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

impl Module for Mla {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        let mut v: Vec<(String, &dyn Module)> = Vec::new();
        if let (Some(qa), Some(qn), Some(qb)) = (&self.q_a_proj, &self.q_a_norm, &self.q_b_proj) {
            v.extend([
                (Q_A_PROJ.into(), qa.as_ref() as &dyn Module),
                (Q_A_NORM.into(), qn as &dyn Module),
                (Q_B_PROJ.into(), qb.as_ref() as &dyn Module),
            ]);
        }
        if let Some(qp) = &self.q_proj {
            v.push(("q_proj".into(), qp.as_ref() as &dyn Module));
        }
        v.extend([
            (KV_A_PROJ.into(), self.kv_a_proj.as_ref() as &dyn Module),
            (KV_A_NORM.into(), &self.kv_a_norm as &dyn Module),
            (O_PROJ.into(), self.o_proj.as_ref() as &dyn Module),
        ]);
        if let Some(idx) = &self.indexer {
            v.push(("indexer".into(), idx as &dyn Module));
        }
        v
    }

    fn own_params(&self) -> Vec<crate::nn::Param> {
        vec![crate::nn::Param::dense(&join_path(KV_B_PROJ, "weight"), &self.kv_b)]
    }
}
