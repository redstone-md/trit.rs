//! Grouped-query softmax self-attention.

use super::factory::LayerFactory;
use super::names::*;
use super::pooled_indexer::PooledIndexer;
use crate::dtype::DType;
use crate::kernels::attention::AttentionShape;
use crate::models::config::LayerAttention;
use crate::models::kv_cache::{AttentionKv, LayerCache};
use crate::nn::functional as F;
use crate::nn::join_path;
use crate::nn::{project_all, Forward, Module, Positions, Projection, RMSNorm, RotaryEmbedding};
use crate::tensor::Tensor;
use crate::Result;

/// Role of a layer in KV sharing (Gemma 4 E2B/E4B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sharing {
    /// Keys and values for this layer only.
    None,
    /// Later layers reuse the keys and values of this layer (the index).
    Source(usize),
    /// Attends over the keys and values of the earlier layer (the index)
    /// and computes none.
    Reuse(usize),
}

/// Grouped-query self-attention.
pub struct Attention {
    q_proj: Box<dyn Projection>,
    /// `None` on KV-shared layers.
    k_proj: Option<Box<dyn Projection>>,
    /// `None` when values reuse the keys (Gemma 4 global layers) and on
    /// KV-shared layers.
    v_proj: Option<Box<dyn Projection>>,
    o_proj: Box<dyn Projection>,
    /// Per-head RMSNorm of queries and keys (Qwen3; KV-shared layers have
    /// no keys to normalise).
    q_norm: Option<RMSNorm>,
    k_norm: Option<RMSNorm>,
    /// Unit per-head RMSNorm of values (Gemma 4; constant weight, not a parameter).
    v_norm: Option<RMSNorm>,
    /// RMSNorm of the merged heads before `o_proj` (BitNet b1.58).
    sub_norm: Option<RMSNorm>,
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
    sharing: Sharing,
    /// Selects the positions attended over in long contexts (Qwen4).
    indexer: Option<PooledIndexer>,
}

impl Attention {
    pub(super) fn build(f: &mut LayerFactory<'_>, path: &str, layer: usize) -> Result<Self> {
        let c = f.cfg;
        let h = c.hidden_size;
        let (q, kv) = (c.layer_q_dim(layer), c.layer_kv_dim(layer));
        let head_dim = c.layer_head_dim(layer);
        let sharing = match c.kv_source(layer) {
            Some(source) => Sharing::Reuse(source),
            None if (layer..c.num_layers).any(|i| c.kv_source(i) == Some(layer)) => Sharing::Source(layer),
            None => Sharing::None,
        };
        let own_kv = !matches!(sharing, Sharing::Reuse(_));
        let q_width = if c.attn_output_gate { 2 * q } else { q };
        let mut projection =
            |name: &str, inp: usize, out: usize, residual: bool| f.block_projection(&join_path(path, name), inp, out, residual);
        let q_proj = projection(Q_PROJ, h, q_width, false)?;
        let k_proj = own_kv.then(|| projection(K_PROJ, h, kv, false)).transpose()?;
        let v_proj = (own_kv && !c.layer_k_eq_v(layer)).then(|| projection(V_PROJ, h, kv, false)).transpose()?;
        let o_proj = projection(O_PROJ, q, h, true)?;
        let mut norm = |name: &str, on: bool| on.then(|| f.norm_of(&join_path(path, name), head_dim)).transpose();
        let (q_norm, k_norm) = (norm(Q_NORM, c.qk_norm)?, norm(K_NORM, c.qk_norm && own_kv)?);
        let sub_norm = c.sub_norms.then(|| f.norm_of(&join_path(path, ATTN_SUB_NORM), q)).transpose()?;
        let mut bias = |name: &str, width: usize| f.builder.optional(&join_path(&join_path(path, name), "bias"), &[width]);
        let biases = match (bias(Q_PROJ, q_width)?, own_kv.then(|| bias(K_PROJ, kv)).transpose()?.flatten()) {
            (Some(qb), Some(kb)) => Some((qb, kb, bias(V_PROJ, kv)?)),
            _ => None,
        };
        let indexer = c.indexer.map(|i| PooledIndexer::build(f, &join_path(path, INDEXER), i)).transpose()?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            v_norm: c.v_norm.then(|| RMSNorm::new(head_dim, c.norm_eps)),
            sub_norm,
            num_heads: c.num_heads,
            num_kv_heads: c.layer_kv_heads(layer),
            head_dim,
            window: (c.layer_attention(layer) == LayerAttention::Sliding).then_some(c.sliding_window).flatten(),
            rotary: !(c.nope_full_attention && c.layer_attention(layer) == LayerAttention::Full),
            output_gate: c.attn_output_gate,
            scale: c.attention_scale,
            biases,
            sharing,
            indexer,
        })
    }

    /// `x: [B, T, H]` → `[B, T, H]` at rotary `positions`, attending over
    /// the keys and values `kv` provides.
    pub fn forward(&self, x: &Tensor, rope: &RotaryEmbedding, positions: &Positions<'_>, kv: AttentionKv<'_>) -> Tensor {
        let (q, gate, own) = self.project(x, rope, positions);
        let out = match (kv, own) {
            // The indexer keeps its keys beside those of the attention.
            (AttentionKv::Pass(_), Some((k, v))) if self.indexer.is_some() => {
                let (batch, seq, kv_dim) = (k.size(0), k.size(1), k.size(2) * k.size(3));
                let indexer_dim = self.indexer.as_ref().map_or(0, PooledIndexer::key_dim);
                let mut own = LayerCache::new(batch, seq, kv_dim, DType::F32, indexer_dim);
                self.extend(&mut own, x, &q, (&k, &v), rope, positions)
            }
            (AttentionKv::Pass(shared), own) => {
                let (k, v) = match (self.sharing, own) {
                    (Sharing::Reuse(source), _) => shared.get(&source).cloned().expect("the KV-sharing source runs first"),
                    (_, Some(kv)) => kv,
                    (_, None) => unreachable!("layers that share no keys and values compute their own"),
                };
                if let Sharing::Source(layer) = self.sharing {
                    shared.insert(layer, (k.clone(), v.clone()));
                }
                F::windowed_attention_scaled(&q, &k, &v, true, self.window, self.scale)
            }
            (AttentionKv::Cache(cache), Some((k, v))) => self.extend(cache, x, &q, (&k, &v), rope, positions),
            // The source layer already appended this pass's positions.
            (AttentionKv::Shared(cache), None) => self.attend_cached(&q, cache, None),
            _ => panic!("cache layout does not match the model's KV sharing"),
        };
        let out = F::merge_heads(&out);
        let out = match gate {
            Some(g) => out.mul(&g),
            None => out,
        };
        self.o_proj.forward(&match &self.sub_norm {
            Some(norm) => norm.forward(&out),
            None => out,
        })
    }

    /// Queries `[B, T, heads, head_dim]`, the output gate and, unless the
    /// layer reuses another's, keys and values `[B, T, kv_heads, head_dim]`:
    /// projected, normalised and rotated.
    fn project(&self, x: &Tensor, rope: &RotaryEmbedding, positions: &Positions<'_>) -> (Tensor, Option<Tensor>, Option<(Tensor, Tensor)>) {
        let (q, kv) = match (&self.k_proj, &self.v_proj) {
            (Some(k_proj), Some(v_proj)) => {
                let [q, k, v] = project_all(x, [&*self.q_proj, &**k_proj, &**v_proj]);
                (q, Some((k, v)))
            }
            (Some(k_proj), None) => {
                let [q, k] = project_all(x, [&*self.q_proj, &**k_proj]);
                (q, Some((k.clone(), k)))
            }
            (None, _) => (self.q_proj.forward(x), None),
        };
        let (q, kv) = match &self.biases {
            Some((qb, kb, vb)) => {
                let add = |t: &Tensor, b: &Tensor| t.add(&b.reshape(b.shape().clone()));
                let kv = kv.map(|(k, v)| {
                    let v = match vb {
                        Some(vb) if self.v_proj.is_some() => add(&v, vb),
                        _ => v,
                    };
                    (add(&k, kb), v)
                });
                (add(&q, qb), kv)
            }
            None => (q, kv),
        };
        // With an output gate every head's slot holds `[query, gate]`.
        let (mut q, gate) = if self.output_gate {
            let both = F::split_heads(&q, self.num_heads);
            let d = self.head_dim;
            (both.narrow(3, 0, d), Some(F::merge_heads(&both.narrow(3, d, d)).sigmoid()))
        } else {
            (F::split_heads(&q, self.num_heads), None)
        };
        if let Some(qn) = &self.q_norm {
            q = qn.forward(&q);
        }
        if self.rotary {
            q = rope.apply_at(&q, positions);
        }
        let kv = kv.map(|(k, v)| {
            let mut k = F::split_heads(&k, self.num_kv_heads);
            if let Some(kn) = &self.k_norm {
                k = kn.forward(&k);
            }
            if self.rotary {
                k = rope.apply_at(&k, positions);
            }
            let v = F::split_heads(&v, self.num_kv_heads);
            match &self.v_norm {
                Some(vn) => (k, vn.forward(&v)),
                None => (k, v),
            }
        });
        (q, gate, kv)
    }

    /// Append the keys and values `kv` of the inputs `x` to `cache` and let
    /// the queries `q` attend over it.
    fn extend(
        &self,
        cache: &mut LayerCache,
        x: &Tensor,
        q: &Tensor,
        (k, v): (&Tensor, &Tensor),
        rope: &RotaryEmbedding,
        positions: &Positions<'_>,
    ) -> Tensor {
        cache.append(&k.data(), &v.data(), q.size(1));
        let selected = self.indexer.as_ref().and_then(|indexer| {
            let Positions::From(start) = positions else { panic!("indexed attention supports text only") };
            indexer.cache_keys(x, rope, *start, cache);
            indexer.is_needed(cache.len()).then(|| indexer.select(x, rope, positions, cache))
        });
        self.attend_cached(q, cache, selected.as_deref())
    }

    /// Inference path: attend over the positions in `cache` in place, or
    /// over those `selected` for every query.
    fn attend_cached(&self, q: &Tensor, cache: &LayerCache, selected: Option<&[Vec<u32>]>) -> Tensor {
        let (b, t) = (q.size(0), q.size(1));
        let mut shape =
            AttentionShape::contiguous(b, t, cache.len(), self.num_heads, self.num_kv_heads, self.head_dim, true).with_window(self.window);
        if let Some(scale) = self.scale {
            shape.scale = scale;
        }
        shape.kv_batch_stride = cache.batch_stride();
        let mut out = crate::kernels::buffers::output(q.numel());
        match selected {
            Some(lists) => cache.attend_indexed(&shape, &q.data(), &lists.iter().map(Vec::as_slice).collect::<Vec<_>>(), &mut out),
            None => cache.attend(&shape, &q.data(), &mut out),
        }
        Tensor::from_vec(out, q.shape().clone())
    }
}

impl Module for Attention {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        let mut children = vec![(Q_PROJ.into(), self.q_proj.as_ref() as &dyn Module)];
        for (name, projection) in [(K_PROJ, &self.k_proj), (V_PROJ, &self.v_proj)] {
            if let Some(p) = projection {
                children.push((name.into(), p.as_ref() as &dyn Module));
            }
        }
        children.push((O_PROJ.into(), self.o_proj.as_ref() as &dyn Module));
        for (name, norm) in [(Q_NORM, &self.q_norm), (K_NORM, &self.k_norm), (ATTN_SUB_NORM, &self.sub_norm)] {
            if let Some(n) = norm {
                children.push((name.into(), n as &dyn Module));
            }
        }
        children.extend(self.indexer.iter().map(|i| (INDEXER.into(), i as &dyn Module)));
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
