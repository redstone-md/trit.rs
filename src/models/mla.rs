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
    rope: RotaryEmbedding,
    cfg: MlaConfig,
    heads: usize,
    max_positions: usize,
    /// Squared YaRN attention gain folded into the softmax scale (1.0 without scaling).
    gain_sq: f32,
}

impl Mla {
    pub(super) fn build(f: &mut LayerFactory<'_>, path: &str, cfg: &MlaConfig) -> Result<Self> {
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
        Ok(Self {
            q_a_proj,
            q_a_norm,
            q_b_proj,
            q_proj,
            kv_a_proj,
            kv_a_norm,
            kv_b,
            o_proj,
            rope: RotaryEmbedding::interleaved_scaled(cfg.qk_rope_head_dim, c.max_seq_len, c.rope_theta, c.rope_scaling.as_ref()),
            cfg: *cfg,
            heads,
            max_positions: c.max_seq_len,
            gain_sq: {
                let g = RotaryEmbedding::attention_gain(c.rope_scaling.as_ref());
                g * g
            },
        })
    }

    /// `x: [B, T, H]` → `[B, T, H]`, attending over `cache` when given.
    pub fn forward(&self, x: &Tensor, positions: &Positions<'_>, cache: Option<&mut LayerCache>) -> Tensor {
        let start = match positions {
            Positions::From(start) => *start,
            Positions::Grid(_) => panic!("MLA does not support grid positions"),
        };
        let (b, t, _) = (x.size(0), x.size(1), x.size(2));
        let cfg = &self.cfg;
        let (nope, rd, vl) = (cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.kv_lora_rank);
        let heads = self.heads;

        // ── queries ─────────────────────────────────────────────────────
        let q = match (&self.q_a_proj, &self.q_proj) {
            (Some(qa), _) => {
                let q_resid = self.q_a_norm.as_ref().unwrap().forward(&qa.forward(x));
                self.q_b_proj.as_ref().unwrap().forward(&q_resid).to_vec()
            }
            (None, Some(qp)) => qp.forward(x).to_vec(),
            _ => unreachable!(),
        }; // [B,T,heads*(nope+rope)]

        // ── compressed keys/values ───────────────────────────────────────
        let compressed = self.kv_a_proj.forward(x).to_vec(); // [B,T,vl+rd]
        let rows = b * t;
        let mut latents = vec![0.0f32; rows * vl];
        for r in 0..rows {
            latents[r * vl..(r + 1) * vl].copy_from_slice(&compressed[r * (vl + rd)..r * (vl + rd) + vl]);
        }
        let c_kv = self
            .kv_a_norm
            .forward(&Tensor::from_vec(latents, [rows, vl]))
            .to_vec();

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
        queries
            .par_chunks_mut(heads * width)
            .enumerate()
            .for_each(|(r, qr)| {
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

        // ── attention over the compressed rows (MQA, one kv head) ───────
        let scale = self.gain_sq / (cfg.qk_head_dim() as f32).sqrt();
        let mut attn = vec![0.0f32; rows * heads * width];
        let (kv_len, kv_src): (usize, std::borrow::Cow<'_, [f32]>) = match &cache {
            Some(_) => (0, std::borrow::Cow::Borrowed(&[][..])), // handled below
            None => (t, std::borrow::Cow::Borrowed(&rows_kv[..])),
        };
        match cache {
            None => {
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
                    attention::forward(
                        &shape,
                        &queries[q_off..q_off + t * heads * width],
                        &kv_src[k_off..k_off + t * width],
                        &kv_src[k_off..k_off + t * width],
                        &mut attn[q_off..q_off + t * heads * width],
                        None,
                    );
                }
            }
            Some(cache) => {
                cache.append(&rows_kv, &rows_kv, t);
                let kv_len = cache.len();
                for batch in 0..b {
                    let mut shape = AttentionShape {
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
                    shape.kv_batch_stride = cache.batch_stride();
                    let q_off = batch * t * heads * width;
                    cache.attend(&shape, &queries[q_off..q_off + t * heads * width], &mut attn[q_off..q_off + t * heads * width]);
                }
                let _ = kv_len;
            }
        }

        // ── expand values: out_v[h] = W_v[h] · attn_latent[h] ───────────
        let vd = cfg.v_head_dim;
        let mut expanded = vec![0.0f32; rows * heads * vd];
        expanded
            .par_chunks_mut(heads * vd)
            .enumerate()
            .for_each(|(r, er)| {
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
        v
    }

    fn own_params(&self) -> Vec<crate::nn::Param> {
        vec![crate::nn::Param::dense(&join_path(KV_B_PROJ, "weight"), &self.kv_b)]
    }
}
