//! Grouped-query softmax self-attention.

use super::factory::LayerFactory;
use super::names::*;
use crate::kernels::attention::AttentionShape;
use crate::models::config::LayerAttention;
use crate::models::kv_cache::LayerCache;
use crate::nn::functional as F;
use crate::nn::join_path;
use crate::nn::{project_all, Forward, Module, Positions, Projection, RMSNorm, RotaryEmbedding};
use crate::tensor::Tensor;
use crate::Result;

/// Grouped-query self-attention.
pub struct Attention {
    q_proj: Box<dyn Projection>,
    k_proj: Box<dyn Projection>,
    /// `None` when values reuse the keys (Gemma 4 global layers).
    v_proj: Option<Box<dyn Projection>>,
    o_proj: Box<dyn Projection>,
    /// Per-head RMSNorm of queries and keys (Qwen3).
    qk_norm: Option<(RMSNorm, RMSNorm)>,
    /// Unit per-head RMSNorm of values (Gemma 4; constant weight, not a parameter).
    v_norm: Option<RMSNorm>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    /// Sliding window of this layer, if any.
    window: Option<usize>,
    /// Apply RoPE (off for NoPE layers).
    rotary: bool,
    /// `q_proj` also produces a sigmoid gate on the attention output.
    output_gate: bool,
    /// Score scale override (Gemma 4).
    scale: Option<f32>,
    /// Projection biases `[out]` of q/k/v (GLM-4.x); absent in most models.
    biases: Option<(Tensor, Tensor, Option<Tensor>)>,
}

impl Attention {
    pub(super) fn build(f: &mut LayerFactory<'_>, path: &str, layer: usize) -> Result<Self> {
        let c = f.cfg;
        let h = c.hidden_size;
        let (q, kv) = (c.layer_q_dim(layer), c.layer_kv_dim(layer));
        let head_dim = c.layer_head_dim(layer);
        let k_eq_v = matches!((&c.full_attention, c.layer_attention(layer)), (Some(o), LayerAttention::Full) if o.k_eq_v);
        Ok(Self {
            q_proj: f.block_projection(&join_path(path, Q_PROJ), h, if c.attn_output_gate { 2 * q } else { q }, false)?,
            k_proj: f.block_projection(&join_path(path, K_PROJ), h, kv, false)?,
            v_proj: if k_eq_v { None } else { Some(f.block_projection(&join_path(path, V_PROJ), h, kv, false)?) },
            o_proj: f.block_projection(&join_path(path, O_PROJ), q, h, true)?,
            qk_norm: if c.qk_norm {
                Some((f.norm_of(&join_path(path, Q_NORM), head_dim)?, f.norm_of(&join_path(path, K_NORM), head_dim)?))
            } else {
                None
            },
            v_norm: c.v_norm.then(|| RMSNorm::new(head_dim, c.norm_eps)),
            num_heads: c.num_heads,
            num_kv_heads: c.layer_kv_heads(layer),
            head_dim,
            window: (c.layer_attention(layer) == LayerAttention::Sliding).then_some(c.sliding_window).flatten(),
            rotary: !(c.nope_full_attention && c.layer_attention(layer) == LayerAttention::Full),
            output_gate: c.attn_output_gate,
            scale: c.attention_scale,
            biases: {
                let q_width = if c.attn_output_gate { 2 * q } else { q };
                let qb = f.builder.optional(&join_path(&join_path(path, Q_PROJ), "bias"), &[q_width])?;
                let kb = f.builder.optional(&join_path(&join_path(path, K_PROJ), "bias"), &[kv])?;
                let vb = f.builder.optional(&join_path(&join_path(path, V_PROJ), "bias"), &[kv])?;
                match (qb, kb) {
                    (Some(qb), Some(kb)) => Some((qb, kb, vb)),
                    _ => None,
                }
            },
        })
    }

    /// `x: [B, T, H]` → `[B, T, H]` at rotary `positions`.
    pub fn forward(&self, x: &Tensor, rope: &RotaryEmbedding, positions: &Positions<'_>, cache: Option<&mut LayerCache>) -> Tensor {
        let (q, k, v) = match &self.v_proj {
            Some(v_proj) => {
                let [q, k, v] = project_all(x, [&*self.q_proj, &*self.k_proj, &**v_proj]);
                (q, k, v)
            }
            None => {
                let [q, k] = project_all(x, [&*self.q_proj, &*self.k_proj]);
                (q, k.clone(), k)
            }
        };
        let (q, k, v) = match &self.biases {
            Some((qb, kb, vb)) => {
                let add = |t: &Tensor, b: &Tensor| t.add(&b.reshape(b.shape().clone()));
                let v = match vb {
                    Some(vb) if self.v_proj.is_some() => add(&v, vb),
                    _ => v,
                };
                (add(&q, qb), add(&k, kb), v)
            }
            None => (q, k, v),
        };
        // With an output gate every head's slot holds `[query, gate]`.
        let (q, gate) = if self.output_gate {
            let both = F::split_heads(&q, self.num_heads);
            let d = self.head_dim;
            (both.narrow(3, 0, d), Some(F::merge_heads(&both.narrow(3, d, d)).sigmoid()))
        } else {
            (F::split_heads(&q, self.num_heads), None)
        };
        let (mut q, mut k) = (q, F::split_heads(&k, self.num_kv_heads));
        if let Some((qn, kn)) = &self.qk_norm {
            (q, k) = (qn.forward(&q), kn.forward(&k));
        }
        if self.rotary {
            (q, k) = (rope.apply_at(&q, positions), rope.apply_at(&k, positions));
        }
        let mut v = F::split_heads(&v, self.num_kv_heads);
        if let Some(vn) = &self.v_norm {
            v = vn.forward(&v);
        }
        let out = match cache {
            None => F::windowed_attention_scaled(&q, &k, &v, true, self.window, self.scale),
            Some(cache) => self.attend_cached(&q, &k, &v, cache),
        };
        let out = F::merge_heads(&out);
        self.o_proj.forward(&match gate {
            Some(g) => out.mul(&g),
            None => out,
        })
    }

    /// Inference path: append to the KV cache and attend over it in place.
    fn attend_cached(&self, q: &Tensor, k: &Tensor, v: &Tensor, cache: &mut LayerCache) -> Tensor {
        let (b, t) = (q.size(0), q.size(1));
        cache.append(&k.data(), &v.data(), t);
        let mut shape =
            AttentionShape::contiguous(b, t, cache.len(), self.num_heads, self.num_kv_heads, self.head_dim, true).with_window(self.window);
        if let Some(scale) = self.scale {
            shape.scale = scale;
        }
        shape.kv_batch_stride = cache.batch_stride();
        let mut out = vec![0.0; q.numel()];
        cache.attend(&shape, &q.data(), &mut out);
        Tensor::from_vec(out, q.shape().clone())
    }
}

impl Module for Attention {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        let mut children = vec![
            (Q_PROJ.into(), self.q_proj.as_ref() as &dyn Module),
            (K_PROJ.into(), self.k_proj.as_ref() as &dyn Module),
            (O_PROJ.into(), self.o_proj.as_ref() as &dyn Module),
        ];
        if let Some(v_proj) = &self.v_proj {
            children.insert(2, (V_PROJ.into(), v_proj.as_ref() as &dyn Module));
        }
        if let Some((qn, kn)) = &self.qk_norm {
            children.extend([(Q_NORM.into(), qn as &dyn Module), (K_NORM.into(), kn as &dyn Module)]);
        }
        children
    }

    fn own_params(&self) -> Vec<crate::nn::Param> {
        let mut params = Vec::new();
        if let Some((qb, kb, vb)) = &self.biases {
            params.push(crate::nn::Param::dense(&join_path(Q_PROJ, "bias"), qb));
            params.push(crate::nn::Param::dense(&join_path(K_PROJ, "bias"), kb));
            if let Some(vb) = vb {
                params.push(crate::nn::Param::dense(&join_path(V_PROJ, "bias"), vb));
            }
        }
        params
    }
}
