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
//! `qk_rope_head_dim` slice; scaling is `qk_head_dim^-0.5` times the squared
//! YaRN attention gain. The MLA layers of Kimi Linear and GLM-5.3-Flash rotate
//! nothing (`mla_use_nope`): the slice is then an ordinary shared key part, or
//! empty.

mod forward;
mod indexer;
mod latent;

pub use indexer::Indexer;
use latent::LatentMap;

use super::config::{LayerAttention, MlaConfig};
use super::transformer::LayerFactory;
use crate::nn::names::WEIGHT;
use crate::nn::{join_path, Buffer, Init, Matrix, Module, Projection, RMSNorm, RotaryEmbedding};
use crate::{bail, Result};

/// HuggingFace module names inside `self_attn`.
pub const Q_A_PROJ: &str = "q_a_proj";
pub const Q_A_NORM: &str = "q_a_layernorm";
pub const Q_B_PROJ: &str = "q_b_proj";
pub const KV_A_PROJ: &str = "kv_a_proj_with_mqa";
pub const KV_A_NORM: &str = "kv_a_layernorm";
pub const KV_B_PROJ: &str = "kv_b_proj";
pub const O_PROJ: &str = "o_proj";

/// One MLA attention layer. The rows of `kv_b` are read directly by the
/// per-head absorption/expansion matvecs, while every other projection is an
/// ordinary (possibly packed ternary) matmul.
pub struct Mla {
    /// Query low-rank path (absent entirely when `q_lora_rank == 0`,
    /// e.g. DeepSeek-V2 projecting queries directly).
    q_a_proj: Option<Box<dyn Projection>>,
    q_a_norm: Option<RMSNorm>,
    q_b_proj: Option<Box<dyn Projection>>,
    q_proj: Option<Box<dyn Projection>>,
    kv_a_proj: Box<dyn Projection>,
    kv_a_norm: RMSNorm,
    kv_b: LatentMap,
    o_proj: Box<dyn Projection>,
    indexer: Option<Indexer>,
    /// GLM-5.2/5.3 shared-indexer layer: no own indexer, reuses the indices
    /// threaded from the most recent full-indexer layer.
    shared_indexer: bool,
    /// Rotation of the `qk_rope_head_dim` slice (none on NoPE layers).
    rope: Option<RotaryEmbedding>,
    cfg: MlaConfig,
    heads: usize,
    /// Squared YaRN attention gain folded into the softmax scale (1.0 without scaling).
    gain_sq: f32,
}

impl Mla {
    /// Projections that are never packed: their rows are taken as numbers.
    pub const DENSE_PROJECTIONS: [&str; 1] = [KV_B_PROJ];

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
        let (name, nope, values) = (join_path(&join_path(path, KV_B_PROJ), WEIGHT), cfg.qk_nope_head_dim, cfg.v_head_dim);
        let init = Init::Normal { mean: 0.0, std: 0.02 };
        let weight = f.builder.matrix(&name, [heads * (nope + values), cfg.kv_lora_rank], init)?;
        if matches!(weight, Matrix::Packed(_)) {
            bail!(Format, "'{name}' is packed: latent attention takes its rows as numbers");
        }
        let kv_b = LatentMap { weight, nope, values };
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
            rope: (!(c.nope_full_attention && c.layer_attention(layer) == LayerAttention::Full))
                .then(|| RotaryEmbedding::interleaved_scaled(cfg.qk_rope_head_dim, c.max_seq_len, c.rope_theta, c.rope_scaling.as_ref())),
            cfg: *cfg,
            heads,
            gain_sq: {
                let g = RotaryEmbedding::attention_gain(c.rope_scaling.as_ref());
                g * g
            },
        })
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
        self.kv_b.weight.param(&join_path(KV_B_PROJ, WEIGHT)).into_iter().collect()
    }

    fn own_buffers(&self) -> Vec<(String, Buffer)> {
        self.kv_b.weight.buffer(&join_path(KV_B_PROJ, WEIGHT)).into_iter().collect()
    }
}
