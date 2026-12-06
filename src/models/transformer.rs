//! Llama-style decoder-only transformer with ternary projections.
//!
//! Parameter names mirror HuggingFace Llama checkpoints (without the `model.`
//! prefix), so converted weights map one-to-one.

use super::config::{LayerAttention, TransformerConfig};
use super::deltanet::GatedDeltaNet;
use super::kv_cache::{KvCache, LayerCache, LayerState};
use super::moe::MoeMlp;
use super::mtp::MtpHead;
use super::vision::{names::VISUAL, VisionModel};
use crate::data::{Batch, Tokens};
use crate::dtype::DType;
use crate::kernels::attention::AttentionShape;
use crate::nn::functional as F;
use crate::nn::join_path;
use crate::nn::names::WEIGHT;
use crate::nn::{
    project_all, Dropout, Embedding, Forward, Init, InitBuilder, LoRA, Module, ModuleList, ParamBuilder, Positions, Projection,
    ProjectionKind, ProjectionSpec, RMSNorm, RotaryEmbedding, RotatedProjection, Rotation, SIGNS,
};
use crate::tensor::Tensor;
use crate::Result;

pub(super) const INIT_STD: f32 = 0.02;

/// Attribute names of the architecture. They are used both to build parameter
/// paths and to report children, and match HuggingFace Llama checkpoints.
pub mod names {
    pub const Q_PROJ: &str = "q_proj";
    pub const K_PROJ: &str = "k_proj";
    pub const V_PROJ: &str = "v_proj";
    pub const O_PROJ: &str = "o_proj";
    pub const Q_NORM: &str = "q_norm";
    pub const K_NORM: &str = "k_norm";
    pub const GATE_PROJ: &str = "gate_proj";
    pub const UP_PROJ: &str = "up_proj";
    pub const DOWN_PROJ: &str = "down_proj";
    pub const INPUT_LAYERNORM: &str = "input_layernorm";
    pub const SELF_ATTN: &str = "self_attn";
    pub const LINEAR_ATTN: &str = "linear_attn";
    pub const POST_ATTENTION_LAYERNORM: &str = "post_attention_layernorm";
    pub const MLP: &str = "mlp";
    pub const DROPOUT: &str = "dropout";
    pub const EMBED_TOKENS: &str = "embed_tokens";
    pub const LAYERS: &str = "layers";
    pub const NORM: &str = "norm";
    pub const LM_HEAD: &str = "lm_head";
    /// Multi-token prediction head and its parts.
    pub const MTP: &str = "mtp";
    pub const FC: &str = "fc";
    pub const PRE_FC_NORM_EMBEDDING: &str = "pre_fc_norm_embedding";
    pub const PRE_FC_NORM_HIDDEN: &str = "pre_fc_norm_hidden";
}

use names::*;

/// Rotary embeddings of the model: one for most layers and, in hybrids whose
/// full-attention layers rotate differently (Gemma 4), a second one for them.
#[derive(Clone, Copy)]
pub(crate) struct Ropes<'a> {
    pub base: &'a RotaryEmbedding,
    pub full: Option<&'a RotaryEmbedding>,
}

impl<'a> Ropes<'a> {
    /// The embedding of one layer.
    pub fn for_layer(&self, span: LayerAttention) -> &'a RotaryEmbedding {
        match (self.full, span) {
            (Some(full), LayerAttention::Full) => full,
            _ => self.base,
        }
    }
}

/// Builds projections for one model, attaching LoRA adapters where configured.
pub(super) struct LayerFactory<'a> {
    pub(super) cfg: &'a TransformerConfig,
    pub(super) builder: &'a mut dyn ParamBuilder,
}

impl LayerFactory<'_> {
    pub(super) fn projection(&mut self, path: &str, inp: usize, out: usize, kind: ProjectionKind, std: f32) -> Result<Box<dyn Projection>> {
        let spec = ProjectionSpec {
            in_features: inp,
            out_features: out,
            kind,
            // Dense layers ignore it unless their weights turn out to be packed (group-ternary sources).
            act_quant: self.cfg.act_quant(),
            init: Init::Normal { mean: 0.0, std },
        };
        let base = self.builder.projection(path, &spec)?;
        let base: Box<dyn Projection> = match &self.cfg.lora {
            Some(lora) if lora.applies_to(path) => Box::new(LoRA::build(base, path, lora, self.builder)?),
            _ => base,
        };
        Ok(match self.rotation(path, inp)? {
            Some(r) => Box::new(RotatedProjection::new(r, base)),
            None => base,
        })
    }

    /// The input rotation stored for the module at `path` (`<path>.signs`), if any.
    pub(super) fn rotation(&mut self, path: &str, width: usize) -> Result<Option<Rotation>> {
        let Some(block) = self.cfg.hadamard_block else { return Ok(None) };
        self.builder.optional(&join_path(path, SIGNS), &[width])?.map(|signs| Rotation::new(block, signs)).transpose()
    }

    pub(super) fn block_projection(&mut self, path: &str, inp: usize, out: usize, residual: bool) -> Result<Box<dyn Projection>> {
        let std = if residual { INIT_STD / (2.0 * self.cfg.num_layers as f32).sqrt() } else { INIT_STD };
        self.projection(path, inp, out, self.cfg.projection, std)
    }

    pub(super) fn norm(&mut self, path: &str) -> Result<RMSNorm> {
        self.norm_of(path, self.cfg.hidden_size)
    }

    pub(super) fn norm_of(&mut self, path: &str, size: usize) -> Result<RMSNorm> {
        let w = self.builder.tensor(&join_path(path, WEIGHT), &[size], Init::Ones)?;
        Ok(RMSNorm::from_weight(w, self.cfg.norm_eps))
    }
}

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
    fn build(f: &mut LayerFactory<'_>, path: &str, layer: usize) -> Result<Self> {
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

/// SwiGLU feed-forward network: `down(silu(gate(x)) · up(x))`, optionally
/// with clamped gate and up projections.
pub struct Mlp {
    gate_proj: Box<dyn Projection>,
    up_proj: Box<dyn Projection>,
    down_proj: Box<dyn Projection>,
    clamp: Option<f32>,
    activation: super::config::ActivationKind,
}

impl Mlp {
    pub(super) fn build(f: &mut LayerFactory<'_>, path: &str, intermediate: usize) -> Result<Self> {
        let h = f.cfg.hidden_size;
        Ok(Self {
            gate_proj: f.block_projection(&join_path(path, GATE_PROJ), h, intermediate, false)?,
            up_proj: f.block_projection(&join_path(path, UP_PROJ), h, intermediate, false)?,
            down_proj: f.block_projection(&join_path(path, DOWN_PROJ), intermediate, h, true)?,
            clamp: f.cfg.mlp_clamp,
            activation: f.cfg.activation,
        })
    }

    /// The gated product `act(gate) · up` (after clamping) as raw values.
    /// [`Self::activate`] with the model's activation kind.
    pub(crate) fn activate_as(kind: super::config::ActivationKind, clamp: Option<f32>, gate: f32, up: f32) -> f32 {
        let (gate, up) = match clamp {
            Some(c) => (gate.min(c), up.clamp(-c, c)),
            None => (gate, up),
        };
        kind.apply(gate, up)
    }

    /// The three projections, if all of them are packed with the same input quantisation.
    pub(crate) fn packed(&self) -> Option<[(&std::sync::Arc<crate::quant::PackedTernary>, crate::quant::ActQuant); 3]> {
        let [g, u, d] = [&self.gate_proj, &self.up_proj, &self.down_proj].map(|p| p.packed_int8());
        let [g, u, d] = [g?, u?, d?];
        (g.1 == u.1 && u.1 == d.1).then_some([g, u, d])
    }

    pub(crate) fn clamp(&self) -> Option<f32> {
        self.clamp
    }

    pub(crate) fn activation(&self) -> super::config::ActivationKind {
        self.activation
    }
}

impl Module for Mlp {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            (GATE_PROJ.into(), self.gate_proj.as_ref() as &dyn Module),
            (UP_PROJ.into(), self.up_proj.as_ref() as &dyn Module),
            (DOWN_PROJ.into(), self.down_proj.as_ref() as &dyn Module),
        ]
    }
}

impl Forward for Mlp {
    fn forward(&self, x: &Tensor) -> Tensor {
        use super::config::ActivationKind;
        let [gate, up] = project_all(x, [&*self.gate_proj, &*self.up_proj]);
        let gate = match self.clamp {
            Some(c) => gate.clamp(f32::NEG_INFINITY, c),
            None => gate,
        };
        let up = match self.clamp {
            Some(c) => up.clamp(-c, c),
            None => up,
        };
        let hidden = match self.activation {
            ActivationKind::Silu => gate.silu().mul(&up),
            ActivationKind::Gelu => gate.gelu().mul(&up),
        };
        self.down_proj.forward(&hidden)
    }
}

/// Feed-forward part of a block.
pub enum FeedForward {
    Dense(Mlp),
    Experts(MoeMlp),
}

impl Module for FeedForward {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        match self {
            Self::Dense(m) => m.children(),
            Self::Experts(m) => m.children(),
        }
    }

    fn own_params(&self) -> Vec<crate::nn::Param> {
        match self {
            Self::Dense(m) => m.own_params(),
            Self::Experts(m) => m.own_params(),
        }
    }
}

impl Forward for FeedForward {
    fn forward(&self, x: &Tensor) -> Tensor {
        match self {
            Self::Dense(m) => m.forward(x),
            Self::Experts(m) => m.forward(x),
        }
    }
}

/// Token mixer of a block: softmax attention, Gated DeltaNet or MLA.
pub enum Mixer {
    Attention(Attention),
    Linear(GatedDeltaNet),
    Mla(super::mla::Mla),
}

/// Pre-norm transformer block.
pub struct Block {
    input_layernorm: RMSNorm,
    mixer: Mixer,
    post_attention_layernorm: RMSNorm,
    mlp: FeedForward,
    dropout: Dropout,
    /// Attention span of this layer (selects the rotary embedding in hybrids).
    span: LayerAttention,
    /// Gemma-style sandwich norms after attention/MLP, before the residual.
    post_mixer_norm: Option<RMSNorm>,
    post_mlp_norm: Option<RMSNorm>,
    /// Trained scalar the whole residual stream is multiplied by at the end of
    /// the layer (Gemma 4 `layer_scalar`); absent in other architectures.
    layer_scalar: Option<Tensor>,
}

/// Gemma sandwich-norm names (HuggingFace `post_attention_layernorm` /
/// `post_feedforward_layernorm`); trit's `post_attention_layernorm` field is
/// the pre-MLP norm, which HuggingFace calls `pre_feedforward_layernorm`.
pub const POST_MIXER_NORM: &str = "post_attention_layernorm";
/// Trained per-layer residual scalar of Gemma 4 (a unitless `[1]` tensor).
pub const LAYER_SCALAR: &str = "layer_scalar";
pub const PRE_FFN_NORM: &str = "pre_feedforward_layernorm";
pub const POST_FFN_NORM: &str = "post_feedforward_layernorm";

impl Block {
    pub(super) fn build(f: &mut LayerFactory<'_>, path: &str, layer: usize) -> Result<Self> {
        let mlp_path = join_path(path, MLP);
        let sandwich = f.cfg.sandwich_norms;
        // Gemma checkpoints name the pre-MLP norm `pre_feedforward_layernorm`;
        // other architectures call it `post_attention_layernorm` (trit's name).
        let pre_ffn = if sandwich { PRE_FFN_NORM } else { POST_ATTENTION_LAYERNORM };
        Ok(Self {
            input_layernorm: f.norm(&join_path(path, INPUT_LAYERNORM))?,
            mixer: match (f.cfg.layer_attention(layer), f.cfg.linear_attention, f.cfg.mla) {
                (LayerAttention::Linear, Some(cfg), _) => Mixer::Linear(GatedDeltaNet::build(f, &join_path(path, LINEAR_ATTN), cfg)?),
                (_, _, Some(mla)) => Mixer::Mla(super::mla::Mla::build(f, &join_path(path, SELF_ATTN), &mla, layer)?),
                _ => Mixer::Attention(Attention::build(f, &join_path(path, SELF_ATTN), layer)?),
            },
            post_attention_layernorm: f.norm(&join_path(path, pre_ffn))?,
            mlp: match f.cfg.moe {
                Some(moe) if layer >= moe.dense_layers => FeedForward::Experts(MoeMlp::build(f, &mlp_path, &moe)?),
                _ => FeedForward::Dense(Mlp::build(f, &mlp_path, f.cfg.intermediate_size)?),
            },
            dropout: Dropout::new(f.cfg.dropout),
            span: f.cfg.layer_attention(layer),
            post_mixer_norm: sandwich.then(|| f.norm(&join_path(path, POST_MIXER_NORM))).transpose()?,
            post_mlp_norm: sandwich.then(|| f.norm(&join_path(path, POST_FFN_NORM))).transpose()?,
            layer_scalar: f.cfg.layer_scalar.then(|| f.builder.tensor(&join_path(path, LAYER_SCALAR), &[1], Init::Ones)).transpose()?,
        })
    }

    pub(crate) fn forward(
        &self,
        x: &Tensor,
        ropes: Ropes<'_>,
        positions: &Positions<'_>,
        cache: Option<&mut LayerState>,
        link: &mut Option<Vec<Vec<u32>>>,
    ) -> Tensor {
        let normed = self.input_layernorm.forward(x);
        let rope = ropes.for_layer(self.span);
        let attn = match (&self.mixer, cache) {
            (Mixer::Attention(a), Some(LayerState::Attention(c))) => a.forward(&normed, rope, positions, Some(c)),
            (Mixer::Attention(a), None) => a.forward(&normed, rope, positions, None),
            (Mixer::Linear(l), Some(LayerState::Linear(s))) => l.forward(&normed, Some(s)),
            (Mixer::Linear(l), None) => l.forward(&normed, None),
            (Mixer::Mla(m), Some(LayerState::Attention(c))) => m.forward(&normed, positions, Some(c), link),
            (Mixer::Mla(m), None) => m.forward(&normed, positions, None, link),
            _ => panic!("cache layout does not match the model"),
        };
        let attn = match &self.post_mixer_norm {
            Some(norm) => norm.forward(&attn),
            None => attn,
        };
        let x = x.add(&self.dropout.forward(&attn));
        let mlp = self.mlp.forward(&self.post_attention_layernorm.forward(&x));
        let mlp = match &self.post_mlp_norm {
            Some(norm) => norm.forward(&mlp),
            None => mlp,
        };
        let out = x.add(&self.dropout.forward(&mlp));
        match &self.layer_scalar {
            Some(scalar) => out.mul(scalar),
            None => out,
        }
    }
}

impl Module for Block {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        let sandwich = self.post_mixer_norm.is_some();
        let mut children = vec![
            (INPUT_LAYERNORM.into(), &self.input_layernorm as &dyn Module),
            match &self.mixer {
                Mixer::Attention(a) => (SELF_ATTN.into(), a as &dyn Module),
                Mixer::Linear(l) => (LINEAR_ATTN.into(), l as &dyn Module),
                Mixer::Mla(m) => (SELF_ATTN.into(), m as &dyn Module),
            },
            ((if sandwich { PRE_FFN_NORM } else { POST_ATTENTION_LAYERNORM }).into(), &self.post_attention_layernorm as &dyn Module),
            (MLP.into(), &self.mlp),
            (DROPOUT.into(), &self.dropout),
        ];
        if let Some(norm) = &self.post_mixer_norm {
            children.push((POST_MIXER_NORM.into(), norm as &dyn Module));
        }
        if let Some(norm) = &self.post_mlp_norm {
            children.push((POST_FFN_NORM.into(), norm as &dyn Module));
        }
        children
    }

    fn own_params(&self) -> Vec<crate::nn::Param> {
        match &self.layer_scalar {
            Some(scalar) => vec![crate::nn::Param::dense(LAYER_SCALAR, scalar)],
            None => Vec::new(),
        }
    }
}

/// Run `x` through `layers` (and their caches), recording the new positions in `cache`.
pub(super) fn forward_blocks(
    layers: &ModuleList<Block>,
    mut x: Tensor,
    ropes: Ropes<'_>,
    positions: &Positions<'_>,
    mut cache: Option<&mut KvCache>,
) -> Tensor {
    let seq = x.size(1);
    // DSA indices computed by the most recent full-indexer layer, reused by
    // the shared-indexer layers after it (GLM-5.2/5.3).
    let mut link = None;
    for (i, layer) in layers.iter().enumerate() {
        x = layer.forward(&x, ropes, positions, cache.as_deref_mut().map(|c| c.layer_mut(i)), &mut link);
    }
    if let Some(c) = cache {
        c.advance(seq);
    }
    x
}

/// Complete language model.
pub struct Transformer {
    config: TransformerConfig,
    embed_tokens: Embedding,
    layers: ModuleList<Block>,
    norm: RMSNorm,
    lm_head: Option<Box<dyn Projection>>,
    rope: RotaryEmbedding,
    /// RoPE of full-attention layers in hybrids (Gemma 4), if different.
    rope_full: Option<RotaryEmbedding>,
    /// Vision tower of a vision-language model (`visual.*`).
    visual: Option<VisionModel>,
    /// Multi-token prediction head (`mtp.*`).
    mtp: Option<MtpHead>,
}

impl Transformer {
    /// Freshly initialised model.
    pub fn new(config: TransformerConfig) -> Result<Self> {
        Self::build(config, &mut InitBuilder)
    }

    /// Construct the architecture, taking every parameter from `builder`.
    pub fn build(config: TransformerConfig, builder: &mut dyn ParamBuilder) -> Result<Self> {
        config.validate()?;
        let (v, h) = (config.vocab_size, config.hidden_size);
        let mut f = LayerFactory { cfg: &config, builder };
        let embed = f.builder.matrix(&join_path(EMBED_TOKENS, WEIGHT), [v, h], Init::Normal { mean: 0.0, std: INIT_STD })?;
        let layers =
            (0..config.num_layers).map(|i| Block::build(&mut f, &join_path(LAYERS, &i.to_string()), i)).collect::<Result<Vec<_>>>()?;
        let norm = f.norm(NORM)?;
        let embed_rotation = f.rotation(EMBED_TOKENS, h)?;
        let lm_head = if config.tie_embeddings { None } else { Some(f.projection(LM_HEAD, h, v, config.lm_head, INIT_STD)?) };
        let rope = RotaryEmbedding::with_scaling(config.rotary_dim(), config.max_seq_len, config.rope_theta, config.rope_scaling.as_ref())
            .with_mrope(config.mrope.as_ref());
        let rope_full = if config.heterogeneous_attention() {
            let full_layer = (0..config.num_layers).find(|&i| config.layer_attention(i) == LayerAttention::Full).expect("checked");
            let o = config.full_attention.as_ref().expect("heterogeneous");
            let theta = config.layer_rope_theta(full_layer);
            let dim = config.layer_rotary_dim(full_layer);
            let differs = o.rope_proportional || dim != config.rotary_dim() || theta != config.rope_theta;
            differs.then(|| {
                let rope = if o.rope_proportional {
                    // Proportional frequencies span the whole head width; the
                    // fraction only decides how many leading slots rotate.
                    RotaryEmbedding::proportional(o.head_dim, config.max_seq_len, theta, o.rotary_fraction.unwrap_or(1.0))
                } else {
                    RotaryEmbedding::with_scaling(dim, config.max_seq_len, theta, config.rope_scaling.as_ref())
                };
                rope.with_mrope(config.mrope.as_ref())
            })
        } else {
            None
        };
        let visual = config.vision.clone().map(|v| VisionModel::build(v, &mut *f.builder, VISUAL)).transpose()?;
        let mtp = (config.mtp_layers > 0).then(|| MtpHead::build(&config, &mut *f.builder, MTP)).transpose()?;
        Ok(Self {
            embed_tokens: Embedding::from_matrix(embed).with_act_quant(config.act_quant()).with_rotation(embed_rotation),
            layers: ModuleList(layers),
            norm,
            lm_head,
            rope,
            rope_full,
            visual,
            mtp,
            config,
        })
    }

    /// Attach a multi-token prediction head of `layers` decoder layers taken
    /// from `builder` (e.g. one distributed separately from the model).
    pub fn with_mtp(mut self, layers: usize, builder: &mut dyn ParamBuilder) -> Result<Self> {
        self.config.mtp_layers = layers;
        self.config.validate()?;
        self.mtp = Some(MtpHead::build(&self.config, builder, MTP)?);
        Ok(self)
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    /// The vision tower, if the model has one.
    pub fn vision(&self) -> Option<&VisionModel> {
        self.visual.as_ref()
    }

    /// Final hidden states `[B, T, H]` (after the last norm).
    pub fn forward_hidden(&self, tokens: &Tokens, cache: Option<&mut KvCache>) -> Tensor {
        let start = cache.as_ref().map_or(0, |c| c.next_position());
        assert!(
            start + tokens.seq <= self.config.max_seq_len,
            "sequence of {} tokens exceeds max_seq_len {}",
            start + tokens.seq,
            self.config.max_seq_len
        );
        self.forward_embedded(self.embed(tokens), &Positions::From(start), cache)
    }

    /// Input embeddings `[B, T, H]` of `tokens`.
    pub fn embed(&self, tokens: &Tokens) -> Tensor {
        let x = self.embed_tokens.forward_ids(&tokens.ids, &tokens.dims());
        match self.config.embedding_scale {
            Some(scale) => x.mul_scalar(scale),
            None => x,
        }
    }

    /// Final hidden states for input embeddings `x: [B, T, H]` (e.g. token
    /// embeddings with image features in place of image tokens) at rotary
    /// `positions`.
    pub fn forward_embedded(&self, x: Tensor, positions: &Positions<'_>, cache: Option<&mut KvCache>) -> Tensor {
        let ropes = Ropes { base: &self.rope, full: self.rope_full.as_ref() };
        self.norm.forward(&forward_blocks(&self.layers, x, ropes, positions, cache))
    }

    /// The rotary embeddings, for submodules running blocks of their own (MTP).
    pub(crate) fn ropes(&self) -> Ropes<'_> {
        Ropes { base: &self.rope, full: self.rope_full.as_ref() }
    }

    /// Project hidden states to vocabulary logits.
    pub fn logits(&self, hidden: &Tensor) -> Tensor {
        let logits = match &self.lm_head {
            Some(head) => head.forward(hidden),
            None => self.embed_tokens.attend(hidden),
        };
        match self.config.final_logit_softcap {
            Some(cap) => {
                let z = logits.mul_scalar(1.0 / cap).tanh();
                z.mul_scalar(cap)
            }
            None => logits,
        }
    }

    /// Logits `[B, T, V]`.
    pub fn forward(&self, tokens: &Tokens, cache: Option<&mut KvCache>) -> Tensor {
        self.logits(&self.forward_hidden(tokens, cache))
    }

    /// Logits `[B, n, V]` of the last `n` positions of final hidden states
    /// `[B, T, H]` only (the vocabulary head, the largest single matrix,
    /// runs for no other position).
    pub fn last_logits(&self, hidden: &Tensor, n: usize) -> Tensor {
        let t = hidden.size(1);
        assert!(n <= t, "logits of {n} positions requested from {t}");
        self.logits(&hidden.narrow(1, t - n, n))
    }

    /// The multi-token prediction head, if the model has one.
    pub fn mtp(&self) -> Option<&MtpHead> {
        self.mtp.as_ref()
    }

    /// Output hidden states `[1, T, H]` of the multi-token prediction head
    /// for final hidden states `hidden` (`[1, T, H]`, of consecutive
    /// positions from `start`) paired with the `tokens` that follow them:
    /// the [`Transformer::logits`] of a row predict the token after its
    /// pair's. `cache` comes from [`Transformer::new_mtp_cache`].
    ///
    /// # Panics
    /// Without a head.
    pub fn forward_mtp(&self, tokens: &[u32], hidden: &Tensor, start: usize, cache: &mut KvCache) -> Tensor {
        let head = self.mtp.as_ref().expect("a multi-token prediction head");
        head.forward(&self.embed(&Tokens::single(tokens)), hidden, self.ropes(), &Positions::From(start), Some(cache))
    }

    /// Empty cache of the multi-token prediction head's layers for up to
    /// `capacity` pairs, stored as `dtype`.
    pub fn new_mtp_cache(&self, capacity: usize, dtype: DType) -> Result<KvCache> {
        KvCache::new(&self.config.mtp_config(), 1, capacity, dtype)
    }

    /// Mean next-token cross-entropy of a batch.
    pub fn loss(&self, batch: &Batch) -> Tensor {
        let logits = self.forward(&batch.inputs, None);
        let v = self.config.vocab_size;
        F::cross_entropy(&logits.reshape([batch.num_tokens(), v]), &batch.targets.ids, None)
    }

    /// Empty KV cache for `batch` sequences of up to `capacity` tokens, stored as `dtype`.
    pub fn new_cache(&self, batch: usize, capacity: usize, dtype: DType) -> Result<KvCache> {
        KvCache::new(&self.config, batch, capacity.min(self.config.max_seq_len), dtype)
    }

    /// A hash of the configuration and of samples of every weight (its
    /// size and a few bytes at its start, middle and end): two models with
    /// the same fingerprint compute the same cache. Cheap even for a model
    /// mapped from disk, it tells apart different checkpoints and
    /// quantizations of one architecture (caches saved to disk are only
    /// loaded into the model that wrote them).
    pub fn fingerprint(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        /// Elements hashed at each end and in the middle of a weight.
        const SAMPLE: usize = 64;
        let windows = |len: usize| [0, len / 2, len.saturating_sub(SAMPLE)].map(|at| at..(at + SAMPLE).min(len));
        let mut h = crate::storage::Fnv64::default();
        serde_json::to_string(&self.config).expect("configs serialize").hash(&mut h);
        for (name, buffer) in self.named_buffers() {
            for data in buffer.data() {
                (&name, data.len()).hash(&mut h);
                for w in windows(data.len()) {
                    data[w].hash(&mut h);
                }
            }
        }
        for (name, tensor) in self.named_parameters() {
            let data = tensor.data();
            (&name, data.len()).hash(&mut h);
            for w in windows(data.len()) {
                data[w].iter().for_each(|v| v.to_bits().hash(&mut h));
            }
        }
        h.finish()
    }
}

impl Module for Transformer {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        let mut c: Vec<(String, &dyn Module)> =
            vec![(EMBED_TOKENS.into(), &self.embed_tokens), (LAYERS.into(), &self.layers), (NORM.into(), &self.norm)];
        if let Some(head) = &self.lm_head {
            c.push((LM_HEAD.into(), head.as_ref() as &dyn Module));
        }
        if let Some(visual) = &self.visual {
            c.push((VISUAL.into(), visual));
        }
        if let Some(mtp) = &self.mtp {
            c.push((MTP.into(), mtp));
        }
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::{LoraConfig, ParamKind};
    use crate::tensor::no_grad;

    fn tiny() -> TransformerConfig {
        let mut c = TransformerConfig::new(17, 16, 2, 4, 2, 32);
        c.intermediate_size = 24;
        c
    }

    /// Maple-like: experts, sliding window and NoPE layers, partial RoPE, clamp.
    fn tiny_moe() -> TransformerConfig {
        let mut c = TransformerConfig::new(17, 32, 3, 4, 2, 32);
        c.moe = Some(super::super::MoeConfig {
            num_experts: 6,
            experts_per_token: 2,
            expert_intermediate_size: 16,
            normalize_weights: true,
            ..super::super::MoeConfig::DEFAULTS
        });
        (c.layer_types, c.sliding_window) = (vec![LayerAttention::Sliding, LayerAttention::Sliding, LayerAttention::Full], Some(3));
        (c.nope_full_attention, c.rotary_fraction, c.qk_norm, c.mlp_clamp) = (true, 0.5, true, Some(0.05));
        c
    }

    /// Qwen3.5-like hybrid: Gated DeltaNet layers, gated full attention.
    fn tiny_hybrid() -> TransformerConfig {
        let mut c = TransformerConfig::new(17, 32, 4, 4, 2, 32);
        c.head_dim = 16;
        c.layer_types = vec![LayerAttention::Linear, LayerAttention::Linear, LayerAttention::Full, LayerAttention::Linear];
        c.linear_attention =
            Some(super::super::LinearAttentionConfig { key_heads: 2, value_heads: 4, key_dim: 8, value_dim: 6, conv_kernel: 4 });
        (c.attn_output_gate, c.qk_norm, c.rotary_fraction) = (true, true, 0.5);
        c
    }

    #[test]
    fn hybrid_cache_matches_full_forward_and_rewinds_to_checkpoints() {
        crate::rng::manual_seed(17);
        let m = Transformer::new(tiny_hybrid()).unwrap();
        let ids = [1u32, 5, 9, 3, 7, 2, 11, 4, 6];
        no_grad(|| {
            let full = m.forward(&Tokens::single(&ids), None);
            let mut cache = m.new_cache(1, 16, DType::F32).unwrap();
            let first = m.forward(&Tokens::single(&ids[..5]), Some(&mut cache));
            assert!(first.allclose(&full.narrow(1, 0, 5), 1e-4, 1e-4));
            cache.checkpoint();
            for (i, &t) in ids[5..].iter().enumerate() {
                let step = m.forward(&Tokens::single(&[t]), Some(&mut cache));
                assert!(step.allclose(&full.narrow(1, 5 + i, 1), 1e-4, 1e-4), "position {}", 5 + i);
            }
            // Recurrent state can only go back to the checkpoint (5), not to 7.
            assert_eq!(cache.truncate(7), 5);
            let again = m.forward(&Tokens::single(&ids[5..]), Some(&mut cache));
            assert!(again.allclose(&full.narrow(1, 5, 4), 1e-4, 1e-4));
            // Before the checkpoint everything restarts.
            assert_eq!(cache.truncate(3), 0);
            assert!(cache.is_empty());
        });
    }

    /// Recurrent states (convolution history and every head's matrix) of a cache.
    fn linear_states(cache: &mut KvCache, cfg: &TransformerConfig) -> Vec<Vec<f32>> {
        let heads = cfg.linear_attention.unwrap().value_heads;
        (0..cfg.num_layers)
            .filter_map(|i| match cache.layer_mut(i) {
                LayerState::Linear(s) => Some(s.conv.iter().chain((0..heads).flat_map(|h| s.recurrent(0, h))).copied().collect()),
                LayerState::Attention(_) => None,
            })
            .collect()
    }

    #[test]
    fn hybrid_speculation_rewinds_exactly() {
        crate::rng::manual_seed(19);
        let cfg = tiny_hybrid();
        let m = Transformer::new(cfg.clone()).unwrap();
        let (prefix, guesses, next) = ([1u32, 5, 9, 3, 7], [2u32, 11, 4, 6, 8, 13], 10u32);
        no_grad(|| {
            for keep in 0..=guesses.len() {
                let mut fresh = m.new_cache(1, 32, DType::F32).unwrap();
                m.forward(&Tokens::single(&prefix), Some(&mut fresh));
                if keep > 0 {
                    m.forward(&Tokens::single(&guesses[..keep]), Some(&mut fresh));
                }
                let want = linear_states(&mut fresh, &cfg);
                let want_next = m.forward(&Tokens::single(&[next]), Some(&mut fresh));
                // One pass over all guesses (verification) or one pass per guess (drafting).
                for per_token in [false, true] {
                    let mut cache = m.new_cache(1, 32, DType::F32).unwrap();
                    m.forward(&Tokens::single(&prefix), Some(&mut cache));
                    cache.checkpoint();
                    // A rewound speculation leaves the state of a fresh run, every time.
                    for _ in 0..2 {
                        cache.speculate();
                        if per_token {
                            for &t in &guesses {
                                m.forward(&Tokens::single(&[t]), Some(&mut cache));
                            }
                        } else {
                            m.forward(&Tokens::single(&guesses), Some(&mut cache));
                        }
                        assert_eq!(cache.truncate(prefix.len() + keep), prefix.len() + keep);
                        assert_eq!(linear_states(&mut cache, &cfg), want, "keep {keep}, per token {per_token}");
                        if keep < guesses.len() {
                            assert_eq!(cache.truncate(prefix.len()), prefix.len(), "back to the checkpoint");
                        }
                        if keep > 0 && keep < guesses.len() {
                            m.forward(&Tokens::single(&guesses[..keep]), Some(&mut cache));
                        }
                    }
                    let got = m.forward(&Tokens::single(&[next]), Some(&mut cache));
                    assert_eq!(got.to_vec(), want_next.to_vec(), "keep {keep}, per token {per_token}");
                }
            }
        });
    }

    #[test]
    fn moe_cache_matches_full_forward() {
        crate::rng::manual_seed(13);
        let m = Transformer::new(tiny_moe()).unwrap();
        let ids = [1u32, 5, 9, 3, 7, 2, 11, 4];
        no_grad(|| {
            let full = m.forward(&Tokens::single(&ids), None);
            let mut cache = m.new_cache(1, 16, DType::F32).unwrap();
            let first = m.forward(&Tokens::single(&ids[..5]), Some(&mut cache));
            assert!(first.allclose(&full.narrow(1, 0, 5), 1e-4, 1e-4));
            for (i, &t) in ids[5..].iter().enumerate() {
                let step = m.forward(&Tokens::single(&[t]), Some(&mut cache));
                assert!(step.allclose(&full.narrow(1, 5 + i, 1), 1e-4, 1e-4), "position {}", 5 + i);
            }
        });
        let names: Vec<String> = m.named_parameters().into_iter().map(|(n, _)| n).collect();
        assert!(names.contains(&"layers.0.mlp.gate.weight".to_string()));
        assert!(names.contains(&"layers.2.mlp.experts.5.down_proj.weight".to_string()));
    }

    #[test]
    fn parameter_names_follow_llama_layout() {
        let m = Transformer::new(tiny()).unwrap();
        let params = m.named_params();
        let names: Vec<&str> = params.iter().map(|p| p.name.as_str()).collect();
        assert!(names.contains(&"embed_tokens.weight"));
        assert!(names.contains(&"layers.1.self_attn.k_proj.weight"));
        assert!(names.contains(&"layers.0.mlp.down_proj.weight"));
        assert!(names.contains(&"norm.weight"));
        let ternary = params.iter().filter(|p| p.kind == ParamKind::Ternary).count();
        assert_eq!(ternary, 2 * 7);
        assert_eq!(m.num_parameters(), m.config().num_params());
    }

    #[test]
    fn kv_cache_matches_full_forward() {
        crate::rng::manual_seed(3);
        let m = Transformer::new(tiny()).unwrap();
        let ids = [1u32, 5, 9, 3, 7, 2];
        no_grad(|| {
            let full = m.forward(&Tokens::single(&ids), None);
            for (dtype, tol) in [(DType::F32, 1e-4), (DType::F16, 1e-2), (DType::BF16, 5e-2)] {
                let mut cache = m.new_cache(1, 16, dtype).unwrap();
                let first = m.forward(&Tokens::single(&ids[..4]), Some(&mut cache));
                assert!(first.allclose(&full.narrow(1, 0, 4), tol, tol), "{dtype}");
                for (i, &t) in ids[4..].iter().enumerate() {
                    let step = m.forward(&Tokens::single(&[t]), Some(&mut cache));
                    assert!(step.allclose(&full.narrow(1, 4 + i, 1), tol, tol), "{dtype}");
                }
                assert_eq!(cache.len(), 6);
            }
            assert!(m.new_cache(1, 16, DType::Ternary2).is_err());
        });
    }

    #[test]
    fn loss_backward_reaches_all_params() {
        let m = Transformer::new(tiny()).unwrap();
        let batch = Batch::from_windows(&[vec![1, 2, 3, 4, 5], vec![6, 7, 8, 9, 10]]);
        let loss = m.loss(&batch);
        assert!((loss.item() - (17f32).ln()).abs() < 0.5);
        loss.backward();
        for (name, p) in m.named_parameters() {
            assert!(p.grad().is_some(), "{name} has no gradient");
        }
    }

    #[test]
    fn lora_config_wraps_targets_and_untied_head() {
        let mut c = tiny();
        c.tie_embeddings = false;
        c.lora = Some(LoraConfig { rank: 2, alpha: 4.0, targets: vec!["q_proj".into(), "v_proj".into()] });
        let m = Transformer::new(c).unwrap();
        let names = m.parameter_names();
        assert!(names.contains(&"layers.0.self_attn.q_proj.lora_a".to_string()));
        assert!(names.contains(&"layers.0.self_attn.q_proj.weight".to_string()));
        assert!(!names.contains(&"layers.0.self_attn.k_proj.lora_a".to_string()));
        assert!(names.contains(&"lm_head.weight".to_string()));
    }
}
