//! Decoder-only transformer configuration.

mod parts;
mod sizes;
#[cfg(test)]
mod tests;
mod validate;

use serde::{Deserialize, Serialize};

pub use parts::{
    ActivationKind, AttentionOverride, HyperConnectionConfig, IndexerConfig, LayerAttention, LinearAttentionConfig, LinearKind, MlaConfig,
    MoeConfig, NgramConfig, PerLayerInputs, Routing,
};

use super::vision::VisionConfig;
use crate::nn::{LoraConfig, Mrope, ProjectionKind, RopeScaling};
use crate::quant::ActQuant;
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

fn is_unit(x: &usize) -> bool {
    *x == 1
}

fn default_unit() -> usize {
    1
}

fn default_one() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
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
    /// Full-attention layers use no positional encoding (Maple's NoPE layers,
    /// the MLA layers of Kimi Linear).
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
    /// The last `kv_shared_layers` layers compute no keys and values: each
    /// attends over those of the last earlier layer of its attention span and
    /// caches nothing itself (Gemma 4 E2B/E4B `num_kv_shared_layers`).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub kv_shared_layers: usize,
    /// The MLPs of the KV-shared layers are twice as wide (Gemma 4 E2B
    /// `use_double_wide_mlp`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub double_wide_shared_mlp: bool,
    /// Per-layer embeddings (Gemma 4 E2B/E4B).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_layer_inputs: Option<PerLayerInputs>,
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
    /// Several hyper-connected residual streams (GLM-5.3-Flash, Qwen4); absent: one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hyper_connections: Option<HyperConnectionConfig>,
    /// Hashed n-gram embeddings (Qwen4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ngrams: Option<NgramConfig>,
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
    /// RMS-normalise the merged attention heads before `o_proj` and the gated
    /// product of the MLP before `down_proj` (BitNet b1.58).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sub_norms: bool,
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
        kv_shared_layers: 0,
        double_wide_shared_mlp: false,
        per_layer_inputs: None,
        mla: None,
        indexer: None,
        indexer_types: None,
        hyper_connections: None,
        ngrams: None,
        embedding_scale: None,
        final_logit_softcap: None,
        attention_scale: None,
        sandwich_norms: false,
        v_norm: false,
        sub_norms: false,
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
        self.indexer_types.as_ref().is_none_or(|types| types.get(i).copied().unwrap_or(true))
    }

    /// The layers of the multi-token prediction head as a model of their
    /// own: full attention everywhere and dense weights (see [`crate::models::MtpHead`]).
    pub fn mtp_config(&self) -> Self {
        Self {
            num_layers: self.mtp_layers,
            layer_types: Vec::new(),
            linear_attention: None,
            // Only gated streams reach the head.
            hyper_connections: self.hyper_connections.filter(|c| c.low_rank > 0),
            ngrams: None,
            kv_shared_layers: 0,
            double_wide_shared_mlp: false,
            per_layer_inputs: None,
            projection: ProjectionKind::Dense,
            hadamard_block: None,
            lora: None,
            vision: None,
            mtp_layers: 0,
            ..self.clone()
        }
    }

    /// Activation quantisation of ternary projections.
    pub fn act_quant(&self) -> ActQuant {
        ActQuant::new(self.quantize_activations, self.activation_blocks)
    }
}
