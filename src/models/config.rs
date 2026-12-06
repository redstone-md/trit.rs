//! Decoder-only transformer configuration.

use serde::{Deserialize, Serialize};

use super::vision::VisionConfig;
use crate::dtype::DType;
use crate::nn::{LoraConfig, Mrope, ProjectionKind, RopeScaling};
use crate::quant::{ActQuant, TernaryLayout};
use crate::{bail, Result};

// serde needs functions for field defaults; they all read `TransformerConfig::DEFAULTS`.
fn default_rope_theta() -> f32 {
    TransformerConfig::DEFAULTS.rope_theta
}

fn default_norm_eps() -> f32 {
    TransformerConfig::DEFAULTS.norm_eps
}

fn default_tie_embeddings() -> bool {
    TransformerConfig::DEFAULTS.tie_embeddings
}

fn default_lm_head() -> ProjectionKind {
    TransformerConfig::DEFAULTS.lm_head
}

fn default_rotary_fraction() -> f32 {
    1.0
}

fn is_one(x: &f32) -> bool {
    *x == 1.0
}

fn is_zero(x: &usize) -> bool {
    *x == 0
}

fn default_quantize_activations() -> bool {
    TransformerConfig::DEFAULTS.quantize_activations
}

/// Named size presets: `(name, hidden, layers, heads, kv_heads, context)`.
pub const PRESETS: &[(&str, usize, usize, usize, usize, usize)] = &[
    ("nano", 64, 2, 4, 2, 256),
    ("tiny", 128, 4, 4, 2, 512),
    ("small", 256, 6, 8, 4, 1024),
    ("base", 512, 8, 8, 4, 2048),
    ("medium", 1024, 16, 16, 8, 2048),
    ("large", 2048, 24, 32, 8, 4096),
];

/// Names of all [`PRESETS`].
pub fn preset_names() -> Vec<&'static str> {
    PRESETS.iter().map(|p| p.0).collect()
}

/// Mixture-of-experts feed-forward layers (Qwen3-MoE, Maple): a router picks
/// `experts_per_token` of `num_experts` SwiGLU experts per token.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MoeConfig {
    pub num_experts: usize,
    pub experts_per_token: usize,
    /// Hidden size of every expert.
    pub expert_intermediate_size: usize,
    /// Rescale the selected routing weights to sum to one.
    #[serde(default = "default_true")]
    pub normalize_weights: bool,
    /// Routing function (softmax or sigmoid with bias correction).
    #[serde(default)]
    pub routing: Routing,
    /// The first layers use the dense MLP instead of experts
    /// (`first_k_dense_replace` of DeepSeek/GLM checkpoints).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub dense_layers: usize,
    /// Hidden size of the always-on shared expert added to the routed output
    /// (0: none; DeepSeek/GLM share one or more expert-sized MLPs).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub shared_intermediate_size: usize,
    /// Multiply the (normalised) routing weights by this (DeepSeek/GLM 2.5).
    #[serde(default = "default_one", skip_serializing_if = "is_one")]
    pub routed_scaling_factor: f32,
    /// Expert groups of group-limited routing (DeepSeek-V3/GLM-5 `n_group`;
    /// 0 or 1: no group restriction). Experts are selected only inside the
    /// `topk_group` best groups, scored by the sum of their top-2 experts.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub n_group: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub topk_group: usize,
}

impl MoeConfig {
    /// Defaults of the routing fields (dimensions are zero).
    pub const DEFAULTS: Self = Self {
        num_experts: 0,
        experts_per_token: 0,
        expert_intermediate_size: 0,
        normalize_weights: true,
        n_group: 0,
        topk_group: 0,
        routing: Routing::Softmax,
        dense_layers: 0,
        shared_intermediate_size: 0,
        routed_scaling_factor: 1.0,
    };
}

fn default_one() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

/// Attention span of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LayerAttention {
    /// Every previous position.
    #[default]
    Full,
    /// Only the last `sliding_window` positions.
    Sliding,
    /// Gated DeltaNet linear attention (Qwen3.5 / Qwen3-Next hybrids): a
    /// fixed-size recurrent state instead of a KV cache.
    Linear,
}

/// Gated DeltaNet layers of hybrid models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinearAttentionConfig {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    /// Width of the causal depthwise convolution over `q`, `k` and `v`.
    pub conv_kernel: usize,
}

impl LinearAttentionConfig {
    pub fn key_size(&self) -> usize {
        self.key_heads * self.key_dim
    }

    pub fn value_size(&self) -> usize {
        self.value_heads * self.value_dim
    }

    /// Channels of the convolution: queries, keys and values.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_size() + self.value_size()
    }

    /// `f32` values of one sequence's state: convolution history and the
    /// `key_dim × value_dim` matrix of every value head.
    pub fn state_len(&self) -> usize {
        self.conv_dim() * (self.conv_kernel - 1) + self.value_heads * self.key_dim * self.value_dim
    }
}

/// Hidden activation of the feed-forward layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ActivationKind {
    /// `silu(gate) · up` (Llama, Qwen, most models).
    #[default]
    Silu,
    /// `gelu_tanh(gate) · up` (Gemma).
    Gelu,
}

impl ActivationKind {
    /// `act(gate) · up` of one hidden unit.
    pub fn apply(&self, gate: f32, up: f32) -> f32 {
        match self {
            Self::Silu => gate / (1.0 + (-gate).exp()) * up,
            Self::Gelu => {
                let inner = gate + 0.044_715 * gate * gate * gate;
                0.5 * gate * (1.0 + (0.797_884_560_802_865_4 * inner).tanh()) * up
            }
        }
    }
}

/// Attention geometry of full-attention layers when it differs from the
/// model's other layers (Gemma 4 hybrids, whose sliding-window layers carry
/// the default geometry).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AttentionOverride {
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Values reuse the keys (`v_proj` absent, Gemma 4 global layers).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub k_eq_v: bool,
    /// RoPE base frequency of these layers, if different.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_theta: Option<f32>,
    /// Fraction of every head's dimensions rotated by RoPE on these layers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotary_fraction: Option<f32>,
    /// Gemma 4 "proportional" frequencies: the rotated slots use the spectrum
    /// of the full head width and the rest is zero-frequency passthrough,
    /// rather than a contiguous partial rotary block.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub rope_proportional: bool,
}

/// Multi-head latent attention (DeepSeek-V2/V3, GLM-5, Kimi, GLM-4.7-Flash):
/// keys and values share a compressed latent cache of `kv_lora_rank + qk_rope_head_dim`
/// elements per token instead of per-head K/V.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MlaConfig {
    /// Query low-rank dimension (`q_lora_rank`); 0: direct query projection.
    pub q_lora_rank: usize,
    /// Key/value latent dimension (`kv_lora_rank`).
    pub kv_lora_rank: usize,
    /// Non-positional part of every query/key head (`qk_nope_head_dim`).
    pub qk_nope_head_dim: usize,
    /// Rotary part of every query/key head (`qk_rope_head_dim`), interleaved layout.
    pub qk_rope_head_dim: usize,
    /// Value head width (`v_head_dim`).
    pub v_head_dim: usize,
}

impl MlaConfig {
    /// Cache elements per token: latent plus the shared rope key.
    pub fn cache_width(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }

    /// Width of every query/key head.
    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }
}

/// DeepSeek Sparse Attention indexer of GLM-5/DeepSeek-V3.2: a small per-layer
/// network scoring every cached position against the current queries, so that
/// the (much more expensive) MLA attention runs over the top-k positions only.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IndexerConfig {
    /// Indexer heads (`index_n_heads`, 32 at GLM-5).
    pub heads: usize,
    /// Width of every indexer head and of the single shared key (`index_head_dim`, 128).
    pub head_dim: usize,
    /// Positions selected per query (`index_topk`, 2048); longer caches are sparse.
    pub topk: usize,
}

/// Routing function of mixture-of-experts layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Routing {
    /// Softmax probabilities over all experts (Qwen3-MoE).
    #[default]
    Softmax,
    /// Independent sigmoid scores (DeepSeek-V3, GLM-4.5+): tokens are picked
    /// by `sigmoid(logit) + bias` but weighted by the plain sigmoid, with the
    /// bias balancing the load at training time (inference only reads it).
    Sigmoid,
}

/// Hyper-parameters of a Llama-style model (GQA, RoPE, SwiGLU, RMSNorm) whose
/// projections are BitNet ternary layers by default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f32,
    /// Context extension of the rotary embedding (e.g. YaRN).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_scaling: Option<RopeScaling>,
    /// RMS-normalise every query and key head before RoPE (Qwen3).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub qk_norm: bool,
    /// Fraction of every head's dimensions rotated by RoPE (partial rotary).
    #[serde(default = "default_rotary_fraction", skip_serializing_if = "is_one")]
    pub rotary_fraction: f32,
    /// Attention span of every layer; empty means all [`LayerAttention::Full`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layer_types: Vec<LayerAttention>,
    /// Window of [`LayerAttention::Sliding`] layers (keys before the query).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sliding_window: Option<usize>,
    /// Full-attention layers use no positional encoding (Maple's NoPE layers).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub nope_full_attention: bool,
    /// Clamp the gate (`≤ c`) and up (`|·| ≤ c`) projections of SwiGLU (Maple).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mlp_clamp: Option<f32>,
    /// Mixture-of-experts feed-forward layers instead of dense SwiGLU.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe: Option<MoeConfig>,
    /// Shape of [`LayerAttention::Linear`] layers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_attention: Option<LinearAttentionConfig>,
    /// Block size of signed Walsh–Hadamard input rotations of projections
    /// that carry a `<module>.signs` vector (PrismML folded packs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hadamard_block: Option<usize>,
    /// Full-attention outputs are multiplied by `sigmoid` of a per-head gate
    /// produced by `q_proj` alongside the queries (Qwen3.5 / Qwen3-Next).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub attn_output_gate: bool,
    /// Hidden activation of the feed-forward layers.
    #[serde(default)]
    pub activation: ActivationKind,
    /// Attention geometry of full-attention layers when it differs from the
    /// rest (Gemma 4 hybrids); the base fields describe the other layers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_attention: Option<AttentionOverride>,
    /// Multi-head latent attention on every layer (GLM-5, DeepSeek, Kimi).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mla: Option<MlaConfig>,
    /// DSA indexer of MLA layers (GLM-5/DeepSeek-V3.2); absent: full attention.
    #[serde(default)]
    pub indexer: Option<IndexerConfig>,
    /// Per-layer indexer kind of GLM-5.2/5.3: `true` computes fresh indices,
    /// `false` reuses the most recent full layer's. Absent: every layer full.
    #[serde(default)]
    pub indexer_types: Option<Vec<bool>>,
    /// Multiply input embeddings by this (Gemma scales by `sqrt(hidden)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_scale: Option<f32>,
    /// Soft-cap the final logits: `cap · tanh(logits / cap)` (Gemma).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_logit_softcap: Option<f32>,
    /// Attention score scale override (default `1/sqrt(head_dim)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention_scale: Option<f32>,
    /// RMS-normalise attention and MLP outputs again before the residual
    /// addition (Gemma 3/4 "sandwich" norms).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sandwich_norms: bool,
    /// RMS-normalise every value head (without a learned weight, Gemma 4).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub v_norm: bool,
    /// Trained per-layer scalar multiplying the whole residual stream at the
    /// end of every decoder layer (Gemma 4 `layer_scalar` buffer).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub layer_scalar: bool,
    /// Share the embedding matrix with the output projection.
    #[serde(default = "default_tie_embeddings")]
    pub tie_embeddings: bool,
    /// Weight type of attention/MLP projections.
    #[serde(default)]
    pub projection: ProjectionKind,
    /// Weight type of the (untied) output head.
    #[serde(default = "default_lm_head")]
    pub lm_head: ProjectionKind,
    /// Quantise projection inputs to int8 (BitNet b1.58 "W1.58A8").
    #[serde(default = "default_quantize_activations")]
    pub quantize_activations: bool,
    /// With `quantize_activations`, use one scale per 128 inputs instead of
    /// one per token (for models trained with ternary weights only).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub activation_blocks: bool,
    #[serde(default)]
    pub dropout: f32,
    /// Low-rank adapters attached to projections.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora: Option<LoraConfig>,
    /// Multimodal rotary positions of image tokens (Qwen3-VL / Qwen3.5);
    /// text alone rotates exactly as without it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mrope: Option<Mrope>,
    /// Vision tower turning images into input embeddings (vision-language models).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<VisionConfig>,
    /// Decoder layers of the multi-token prediction head (Qwen3.5 `mtp.*`;
    /// 0: none), see [`crate::models::MtpHead`].
    #[serde(default, skip_serializing_if = "is_zero")]
    pub mtp_layers: usize,
}

/// SwiGLU hidden size rounded up to a multiple of 64 (≈ 8/3 · hidden).
pub fn swiglu_hidden(hidden: usize) -> usize {
    (hidden * 8 / 3).div_ceil(64) * 64
}

impl TransformerConfig {
    /// Defaults of every non-dimensional field (dimensions are zero).
    pub const DEFAULTS: Self = Self {
        vocab_size: 0,
        hidden_size: 0,
        intermediate_size: 0,
        num_layers: 0,
        num_heads: 0,
        num_kv_heads: 0,
        head_dim: 0,
        max_seq_len: 0,
        rope_theta: 10_000.0,
        norm_eps: 1e-5,
        rope_scaling: None,
        qk_norm: false,
        rotary_fraction: 1.0,
        layer_types: Vec::new(),
        sliding_window: None,
        nope_full_attention: false,
        mlp_clamp: None,
        moe: None,
        linear_attention: None,
        attn_output_gate: false,
        activation: ActivationKind::Silu,
        full_attention: None,
        mla: None,
        indexer: None,
        indexer_types: None,
        embedding_scale: None,
        final_logit_softcap: None,
        attention_scale: None,
        sandwich_norms: false,
        v_norm: false,
        layer_scalar: false,
        hadamard_block: None,
        tie_embeddings: true,
        projection: ProjectionKind::Ternary,
        lm_head: ProjectionKind::Dense,
        quantize_activations: true,
        activation_blocks: false,
        dropout: 0.0,
        lora: None,
        mrope: None,
        vision: None,
        mtp_layers: 0,
    };

    /// Standard layout derived from width, depth and head counts.
    pub fn new(
        vocab_size: usize,
        hidden_size: usize,
        num_layers: usize,
        num_heads: usize,
        num_kv_heads: usize,
        max_seq_len: usize,
    ) -> Self {
        Self {
            vocab_size,
            hidden_size,
            intermediate_size: swiglu_hidden(hidden_size),
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim: Self::default_head_dim(hidden_size, num_heads),
            max_seq_len,
            ..Self::DEFAULTS
        }
    }

    /// Head size when it is not given explicitly: `hidden / heads`.
    pub fn default_head_dim(hidden_size: usize, num_heads: usize) -> usize {
        hidden_size / num_heads.max(1)
    }

    /// One of the named [`PRESETS`].
    pub fn preset(name: &str, vocab_size: usize) -> Result<Self> {
        match PRESETS.iter().find(|p| p.0 == name) {
            Some(&(_, hidden, layers, heads, kv, ctx)) => Ok(Self::new(vocab_size, hidden, layers, heads, kv, ctx)),
            None => bail!(Config, "unknown preset '{name}' ({})", preset_names().join(", ")),
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    pub fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    /// Whether layer `i` computes its own DSA indices (vs reusing the last
    /// computing layer's). Without an indexer types list every layer does.
    pub fn indexer_full(&self, i: usize) -> bool {
        self.indexer_types.as_ref().map_or(true, |types| types.get(i).copied().unwrap_or(true))
    }

    pub fn validate(&self) -> Result<()> {
        if self.indexer.is_some() {
            match &self.mla {
                Some(m) if m.q_lora_rank > 0 => {}
                Some(_) => bail!(Config, "the DSA indexer scores queries from the low-rank latent: q_lora_rank must be positive"),
                None => bail!(Config, "the DSA indexer requires MLA attention"),
            }
        }
        if self.vocab_size == 0 || self.hidden_size == 0 || self.num_layers == 0 {
            bail!(Config, "vocab_size, hidden_size and num_layers must be positive");
        }
        if self.num_heads == 0 || self.num_kv_heads == 0 || !self.num_heads.is_multiple_of(self.num_kv_heads) {
            bail!(Config, "num_heads ({}) must be a positive multiple of num_kv_heads ({})", self.num_heads, self.num_kv_heads);
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            bail!(Config, "head_dim ({}) must be positive and even for RoPE", self.head_dim);
        }
        if !(self.rotary_fraction > 0.0 && self.rotary_fraction <= 1.0) || self.rotary_dim() == 0 {
            bail!(Config, "rotary_fraction {} must leave a positive even rotary dimension", self.rotary_fraction);
        }
        if !self.layer_types.is_empty() && self.layer_types.len() != self.num_layers {
            bail!(Config, "{} layer types for {} layers", self.layer_types.len(), self.num_layers);
        }
        if self.layer_types.contains(&LayerAttention::Sliding) && self.sliding_window.is_none() {
            bail!(Config, "sliding-window layers need sliding_window");
        }
        if self.layer_types.contains(&LayerAttention::Linear) {
            match &self.linear_attention {
                Some(l)
                    if l.key_heads > 0
                        && l.value_heads.is_multiple_of(l.key_heads)
                        && l.key_dim > 0
                        && l.value_dim > 0
                        && l.conv_kernel > 0 => {}
                _ => bail!(Config, "linear-attention layers need a valid linear_attention section"),
            }
        }
        if let Some(m) = &self.moe {
            if m.num_experts == 0 || m.experts_per_token == 0 || m.experts_per_token > m.num_experts || m.expert_intermediate_size == 0 {
                bail!(
                    Config,
                    "invalid mixture of experts: {} of {} experts, size {}",
                    m.experts_per_token,
                    m.num_experts,
                    m.expert_intermediate_size
                );
            }
            if m.dense_layers >= self.num_layers {
                bail!(Config, "moe.dense_layers ({}) must be below num_layers ({})", m.dense_layers, self.num_layers);
            }
        }
        if let Some(o) = &self.full_attention {
            if o.num_kv_heads == 0 || !self.num_heads.is_multiple_of(o.num_kv_heads) {
                bail!(Config, "full_attention: num_heads ({}) must be a multiple of num_kv_heads ({})", self.num_heads, o.num_kv_heads);
            }
            if o.head_dim == 0 || !o.head_dim.is_multiple_of(2) {
                bail!(Config, "full_attention head_dim ({}) must be positive and even", o.head_dim);
            }
            if !self.layer_types.contains(&LayerAttention::Full) && !self.layer_types.is_empty() {
                bail!(Config, "full_attention override without full-attention layers");
            }
            if let Some(f) = o.rotary_fraction {
                if !(f > 0.0 && f <= 1.0) || ((o.head_dim as f32 * f) as usize) & !1 == 0 {
                    bail!(Config, "full_attention rotary_fraction {f} leaves no rotary dimensions");
                }
            }
        }
        if self.attention_scale.is_some_and(|x| !(x > 0.0 && x.is_finite())) {
            bail!(Config, "attention_scale must be positive");
        }
        if self.final_logit_softcap.is_some_and(|x| !(x > 0.0 && x.is_finite())) {
            bail!(Config, "final_logit_softcap must be positive");
        }
        if !(0.0..1.0).contains(&self.dropout) {
            bail!(Config, "dropout {} must be in [0, 1)", self.dropout);
        }
        if let Some(l) = &self.lora {
            if l.rank == 0 {
                bail!(Config, "LoRA rank must be positive");
            }
        }
        if let Some(v) = &self.vision {
            v.validate()?;
            if v.out_hidden_size != self.hidden_size {
                bail!(Config, "vision tower output {} does not match the hidden size {}", v.out_hidden_size, self.hidden_size);
            }
        }
        if let Some(m) = &self.mrope {
            if m.section.iter().sum::<usize>() > self.rotary_dim() / 2 {
                bail!(Config, "M-RoPE sections {:?} exceed the {} rotary frequencies", m.section, self.rotary_dim() / 2);
            }
        }
        Ok(())
    }

    /// `[out, in]` shapes of the ternary projections of one block: q, k, v, o,
    /// then gate, up, down of the MLP or of every expert.
    pub fn projection_shapes(&self) -> Vec<(usize, usize)> {
        self.layer_projection_shapes(0)
    }

    /// [`Self::projection_shapes`] of layer `i` (heterogeneous hybrids differ).
    pub fn layer_projection_shapes(&self, i: usize) -> Vec<(usize, usize)> {
        let h = self.hidden_size;
        let (q, kv) = (self.layer_q_dim(i), self.layer_kv_dim(i));
        let (f, mlps) = self.moe.map_or((self.intermediate_size, 1), |m| (m.expert_intermediate_size, m.num_experts));
        let q_out = if self.attn_output_gate { 2 * q } else { q };
        let k_eq_v = matches!((&self.full_attention, self.layer_attention(i)), (Some(o), LayerAttention::Full) if o.k_eq_v);
        let mut shapes = vec![(q_out, h), (kv, h)];
        if !k_eq_v {
            shapes.push((kv, h));
        }
        shapes.push((h, q));
        for _ in 0..mlps {
            shapes.extend([(f, h), (f, h), (h, f)]);
        }
        if self.moe.is_some_and(|m| m.shared_intermediate_size > 0) {
            let sf = self.moe.expect("checked").shared_intermediate_size;
            shapes.extend([(sf, h), (sf, h), (h, sf)]);
        }
        shapes
    }

    /// Attention span of layer `i`.
    pub fn layer_attention(&self, i: usize) -> LayerAttention {
        self.layer_types.get(i).copied().unwrap_or_default()
    }

    /// Head width of layer `i` (overridden on full-attention layers of hybrids).
    pub fn layer_head_dim(&self, i: usize) -> usize {
        match (&self.full_attention, self.layer_attention(i)) {
            (Some(o), LayerAttention::Full) => o.head_dim,
            _ => self.head_dim,
        }
    }

    /// KV head count of layer `i`.
    pub fn layer_kv_heads(&self, i: usize) -> usize {
        match (&self.full_attention, self.layer_attention(i)) {
            (Some(o), LayerAttention::Full) => o.num_kv_heads,
            _ => self.num_kv_heads,
        }
    }

    /// `kv_heads × head_dim` of layer `i` (the width of its K and V projections each).
    pub fn layer_kv_dim(&self, i: usize) -> usize {
        match self.mla {
            // MLA cache rows are the compressed latent plus the shared rotary key.
            Some(mla) if self.layer_attention(i) != LayerAttention::Linear => mla.cache_width(),
            _ => self.layer_kv_heads(i) * self.layer_head_dim(i),
        }
    }

    /// Query width of layer `i`.
    pub fn layer_q_dim(&self, i: usize) -> usize {
        self.num_heads * self.layer_head_dim(i)
    }

    /// Rotary dimensions of layer `i`'s heads.
    pub fn layer_rotary_dim(&self, i: usize) -> usize {
        let (dim, fraction) = match (&self.full_attention, self.layer_attention(i)) {
            (Some(o), LayerAttention::Full) => (o.head_dim, o.rotary_fraction.unwrap_or(self.rotary_fraction)),
            _ => (self.head_dim, self.rotary_fraction),
        };
        ((dim as f32 * fraction) as usize) & !1
    }

    /// RoPE base frequency of layer `i`.
    pub fn layer_rope_theta(&self, i: usize) -> f32 {
        match (&self.full_attention, self.layer_attention(i)) {
            (Some(o), LayerAttention::Full) => o.rope_theta.unwrap_or(self.rope_theta),
            _ => self.rope_theta,
        }
    }

    /// Whether attention layers come in more than one shape.
    pub fn heterogeneous_attention(&self) -> bool {
        self.full_attention.is_some()
            && self.layer_types.iter().any(|t| *t == LayerAttention::Full)
            && self.layer_types.iter().any(|t| *t != LayerAttention::Full)
    }

    /// Dimensions of every head rotated by RoPE.
    pub fn rotary_dim(&self) -> usize {
        ((self.head_dim as f32 * self.rotary_fraction) as usize) & !1
    }

    /// Projection parameters of one block.
    pub fn block_projection_params(&self) -> usize {
        self.layer_projection_shapes(0).iter().map(|(r, c)| r * c).sum()
    }

    /// Parameters of one transformer block (projections, router, norms).
    pub fn block_params(&self) -> usize {
        self.layer_block_params(0)
    }

    /// [`Self::block_params`] of layer `i`.
    pub fn layer_block_params(&self, i: usize) -> usize {
        let router = self.moe.map_or(0, |m| if i < m.dense_layers { 0 } else { m.num_experts * self.hidden_size });
        let qk_norm = if self.qk_norm { 2 * self.layer_head_dim(i) } else { 0 };
        let norms = if self.sandwich_norms { 4 } else { 2 } * self.hidden_size;
        self.layer_projection_shapes(i).iter().map(|(r, c)| r * c).sum::<usize>() + router + qk_norm + norms
    }

    /// Parameters stored as ternary weights.
    pub fn ternary_params(&self) -> usize {
        if self.projection == ProjectionKind::Ternary {
            (0..self.num_layers).map(|i| self.layer_projection_shapes(i).iter().map(|(r, c)| r * c).sum::<usize>()).sum()
        } else {
            0
        }
    }

    /// Total parameter count (excluding LoRA adapters), vision tower and
    /// multi-token prediction head included.
    pub fn num_params(&self) -> usize {
        let emb = self.vocab_size * self.hidden_size;
        let head = if self.tie_embeddings { 0 } else { emb };
        let vision = self.vision.as_ref().map_or(0, VisionConfig::num_params);
        let blocks: usize = (0..self.num_layers).map(|i| self.layer_block_params(i)).sum();
        emb + head + blocks + self.hidden_size + vision + self.mtp_params()
    }

    /// The layers of the multi-token prediction head as a model of their
    /// own: full attention everywhere and dense weights (see [`crate::models::MtpHead`]).
    pub fn mtp_config(&self) -> Self {
        Self {
            num_layers: self.mtp_layers,
            layer_types: Vec::new(),
            linear_attention: None,
            projection: ProjectionKind::Dense,
            hadamard_block: None,
            lora: None,
            vision: None,
            mtp_layers: 0,
            ..self.clone()
        }
    }

    /// Parameters of the multi-token prediction head: input projection,
    /// three norms and its layers.
    fn mtp_params(&self) -> usize {
        let h = self.hidden_size;
        if self.mtp_layers == 0 {
            0
        } else {
            2 * h * h + 3 * h + self.mtp_layers * self.block_params()
        }
    }

    /// Activation quantisation of ternary projections.
    pub fn act_quant(&self) -> ActQuant {
        ActQuant::new(self.quantize_activations, self.activation_blocks)
    }

    /// Bytes of a KV cache for `batch × seq` tokens stored as `dtype`,
    /// including the recurrent states of linear-attention layers, as many
    /// checkpoint copies of them as `checkpoints` (see
    /// [`crate::models::KvCache::set_max_checkpoints`]) and the spare slots
    /// used by speculative decoding.
    ///
    /// # Panics
    /// If `dtype` is not a float type (see [`crate::models::KvCache::check_dtype`]).
    pub fn kv_cache_bytes(&self, batch: usize, seq: usize, dtype: DType, checkpoints: usize) -> u64 {
        let element = dtype.float_size().expect("KV cache dtype is a float type");
        let linear = (0..self.num_layers).filter(|&i| self.layer_attention(i) == LayerAttention::Linear).count();
        let state = self.linear_attention.map_or(0, |l| l.state_len()) * crate::dtype::F32_BYTES;
        let copies = 2 + checkpoints;
        let attn_kv: usize =
            (0..self.num_layers).filter(|&i| self.layer_attention(i) != LayerAttention::Linear).map(|i| self.layer_kv_dim(i)).sum();
        (2 * attn_kv * batch * seq * element + copies * linear * batch * state) as u64
    }

    /// Bytes of packed inference weights: ternary projections in the compute
    /// layout, everything else at `dense_bytes` per element.
    pub fn packed_bytes(&self, dense_bytes: usize) -> u64 {
        let ternary = if self.projection == ProjectionKind::Ternary {
            (0..self.num_layers)
                .map(|i| self.layer_projection_shapes(i).iter().map(|&(r, c)| TernaryLayout::COMPUTE.packed_len(r, c)).sum::<usize>())
                .sum()
        } else {
            0
        };
        (ternary + (self.num_params() - self.ternary_params()) * dense_bytes) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_validate_and_roundtrip_json() {
        for p in preset_names() {
            let c = TransformerConfig::preset(p, 1000).unwrap();
            c.validate().unwrap();
            let back: TransformerConfig = serde_json::from_str(&serde_json::to_string(&c).unwrap()).unwrap();
            assert_eq!(back, c);
        }
        assert!(TransformerConfig::preset("huge", 10).is_err());
    }

    #[test]
    fn invalid_heads_are_rejected() {
        let mut c = TransformerConfig::new(10, 64, 1, 4, 3, 16);
        assert!(c.validate().is_err());
        c.num_kv_heads = 2;
        assert!(c.validate().is_ok());
    }

    #[test]
    fn sizes() {
        let c = TransformerConfig::new(100, 64, 2, 4, 2, 32);
        assert_eq!(c.intermediate_size, 192);
        assert_eq!(c.kv_cache_bytes(1, 10, DType::F32, 4), 2 * 2 * 10 * 32 * 4);
        assert_eq!(c.kv_cache_bytes(1, 10, DType::F16, 4), 2 * 2 * 10 * 32 * 2);
        assert!(c.packed_bytes(2) < (c.num_params() * 4) as u64);
    }
}
