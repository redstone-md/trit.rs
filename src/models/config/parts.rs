//! Sections of a [`super::TransformerConfig`]: attention variants, mixture
//! of experts and activations.

use serde::{Deserialize, Serialize};

use super::{default_one, default_true, default_unit, is_one, is_unit, is_zero};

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
    /// The output of the shared expert is multiplied by a `sigmoid` gate
    /// predicted for every token (Qwen4).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub shared_gate: bool,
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
        shared_gate: false,
    };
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
    /// Delta-rule linear attention (Gated DeltaNet of Qwen3.5 / Qwen3-Next,
    /// Kimi Delta Attention of Kimi Linear): a fixed-size recurrent state
    /// instead of a KV cache.
    Linear,
}

/// Recurrence of the [`LayerAttention::Linear`] layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinearKind {
    /// Gated DeltaNet (Qwen3.5 / Qwen3-Next): one decay rate per head and
    /// token, fused `in_proj_*` projections, `silu`-gated output norm.
    #[default]
    GatedDeltaNet,
    /// Kimi Delta Attention (Kimi Linear): one decay rate per key channel,
    /// separate `q`/`k`/`v` projections and convolutions, low-rank decay and
    /// output gates, `sigmoid`-gated output norm.
    Kda,
}

impl LinearKind {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// Delta-rule linear-attention layers of hybrid models.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LinearAttentionConfig {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    /// Width of the causal depthwise convolution over `q`, `k` and `v`.
    pub conv_kernel: usize,
    #[serde(default, skip_serializing_if = "LinearKind::is_default")]
    pub kind: LinearKind,
    /// Decay rates are `exp(bound · sigmoid(exp(A) · (a + dt_bias)))`, i.e.
    /// at least `exp(bound)`, instead of `exp(−exp(A) · softplus(a + dt_bias))`
    /// (GLM-5.3-Flash's KDA, −5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_lower_bound: Option<f32>,
    /// Gated DeltaNet gates its outputs with `sigmoid(z)` (Qwen4), as KDA
    /// always does, instead of `silu(z)`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sigmoid_gate: bool,
}

impl LinearAttentionConfig {
    /// Decay rates of one head at one position: one for the whole state
    /// (Gated DeltaNet) or one per key channel, i.e. per state row (KDA).
    pub fn decay_width(&self) -> usize {
        match self.kind {
            LinearKind::GatedDeltaNet => 1,
            LinearKind::Kda => self.key_dim,
        }
    }

    /// Gate values of one head at one position: the decay rates, then the
    /// write strength `β`.
    pub fn gate_stride(&self) -> usize {
        self.decay_width() + 1
    }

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

    /// `[out, in]` shapes of the projections of a layer of width `hidden` that
    /// are ternary when the model's are.
    pub fn projection_shapes(&self, hidden: usize) -> Vec<(usize, usize)> {
        let (k, v) = (self.key_size(), self.value_size());
        match self.kind {
            LinearKind::GatedDeltaNet => vec![(self.conv_dim(), hidden), (v, hidden), (hidden, v)],
            LinearKind::Kda => vec![(k, hidden), (k, hidden), (v, hidden), (hidden, v)],
        }
    }

    /// Other parameters of a layer of width `hidden`: the convolution, the
    /// decay parameters, the norm and the projections to the gates.
    pub fn dense_params(&self, hidden: usize) -> usize {
        let (heads, decay) = (self.value_heads, self.value_heads * self.decay_width());
        let gates = match self.kind {
            LinearKind::GatedDeltaNet => 2 * heads * hidden,
            LinearKind::Kda => heads * hidden + self.value_dim * (2 * hidden + decay + self.value_size()),
        };
        self.conv_dim() * self.conv_kernel + decay + heads + self.value_dim + gates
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
    /// `max(gate, 0)² · up` (BitNet b1.58 2B4T).
    Relu2,
}

impl ActivationKind {
    /// The activation of a HuggingFace name (`hidden_act`), if supported.
    pub fn from_hf(name: &str) -> Option<Self> {
        Some(match name {
            "silu" | "swish" => Self::Silu,
            "gelu_pytorch_tanh" | "gelu_new" => Self::Gelu,
            "relu2" => Self::Relu2,
            _ => return None,
        })
    }

    /// `act(gate) · up` of one hidden unit.
    pub fn apply(&self, gate: f32, up: f32) -> f32 {
        match self {
            Self::Silu => gate / (1.0 + (-gate).exp()) * up,
            Self::Gelu => {
                let inner = gate + 0.044_715 * gate * gate * gate;
                0.5 * gate * (1.0 + (0.797_884_6 * inner).tanh()) * up
            }
            Self::Relu2 => gate.max(0.0) * gate.max(0.0) * up,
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

/// Per-layer embeddings of Gemma 4 E2B/E4B: every decoder layer adds a gated
/// signal built from its own slice of a second token embedding table and of a
/// projection of the input embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerLayerInputs {
    /// Width of every layer's input (`hidden_size_per_layer_input`).
    pub width: usize,
    /// Rows of the per-layer embedding table (`vocab_size_per_layer_input`).
    pub vocab_size: usize,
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
/// the (much more expensive) attention runs over the top-k positions only.
/// Beside grouped-query attention it is Qwen4's, which averages the keys of
/// a group without gates and weighs its heads alike.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IndexerConfig {
    /// Indexer heads (`index_n_heads`, 32 at GLM-5).
    pub heads: usize,
    /// Width of every indexer head and of the single shared key (`index_head_dim`, 128).
    pub head_dim: usize,
    /// Positions selected per query (`index_topk`, 2048); longer caches are sparse.
    pub topk: usize,
    /// Consecutive tokens scored and selected together under one key pooled
    /// from theirs (`index_kpool`, 4 at GLM-5.3-Flash; 1: every token has its
    /// own). The tokens of the last, unfinished group are always selected.
    #[serde(default = "default_unit", skip_serializing_if = "is_unit")]
    pub pool: usize,
}

impl IndexerConfig {
    /// Values an MLA layer caches per token: its key and, to pool it, its gate.
    pub fn row_width(&self) -> usize {
        if self.pool > 1 {
            2 * self.head_dim
        } else {
            self.head_dim
        }
    }

    /// Parameters beside grouped-query attention, in a layer of width `hidden`:
    /// the projections to its queries and its one key, and their norms.
    pub fn pooled_params(&self, hidden: usize) -> usize {
        (self.heads + 1) * self.head_dim * hidden + 2 * self.head_dim
    }
}

/// Hyper-connections: several residual streams instead of one. Every
/// attention and MLP reads a gated sum of them and adds its output to a doubly
/// stochastic mix of them (mHC, GLM-5.3-Flash) or, with [`Self::low_rank`],
/// to the streams themselves (Qwen4).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HyperConnectionConfig {
    /// Residual streams (`hc_mult`).
    pub streams: usize,
    /// Rounds of Sinkhorn normalisation of the mix (`hc_sinkhorn_iters`).
    #[serde(default)]
    pub sinkhorn_iterations: usize,
    /// Floor of the gates and of the sums divided by (`hc_eps`).
    #[serde(default)]
    pub epsilon: f32,
    /// Rank of the projection that predicts a gate for every channel of every
    /// stream (`hc_lowrank` of Qwen4, whose layers have no other norms and
    /// use neither the mix nor the floor); 0: one gate per stream.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub low_rank: usize,
}

impl HyperConnectionConfig {
    /// Gates of one token: the weights of the sum read, those of the output
    /// added to every stream, and the mix of the streams.
    pub fn gates(&self) -> usize {
        (2 + self.streams) * self.streams
    }

    /// Parameters around one attention or MLP of width `hidden`.
    pub fn params(&self, hidden: usize) -> usize {
        let width = self.streams * hidden;
        match self.low_rank {
            0 => self.gates() * (width + 1) + 3,
            _ => self.output_params(hidden) + self.streams * width,
        }
    }

    /// Parameters of what joins the streams after the last layer: a norm, and
    /// with [`Self::low_rank`] gates like the layers'.
    pub fn output_params(&self, hidden: usize) -> usize {
        match self.low_rank {
            0 => hidden,
            rank => (2 * rank + 1) * self.streams * hidden,
        }
    }
}

/// Hashed n-gram embeddings that one layer adds to its residual streams
/// (`ple` of Qwen4): every token looks up a row per hash of the last two, of
/// the last three, … tokens in a table far larger than the rest of the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NgramConfig {
    /// The layer that adds them, at its start.
    pub layer: usize,
    /// Hashes of the n-grams of each length.
    pub heads: usize,
    /// Width of a row of the table.
    pub width: usize,
    /// Taps of the depthwise convolution over the gated embeddings, which are
    /// as many tokens apart as the longest n-gram has.
    pub conv_kernel: usize,
    /// Token that n-grams do not reach across (nor beyond the start of the
    /// text), and that stands for those before it.
    pub boundary: u32,
    /// Factors of the tokens in the hash, the latest token's first: as many
    /// as the longest n-gram has tokens.
    pub multipliers: Vec<u64>,
    /// Rows of the table for each hash, those of the shortest n-grams first.
    pub rows: Vec<u64>,
}

impl NgramConfig {
    /// Tokens of the longest n-gram.
    pub fn longest(&self) -> usize {
        self.multipliers.len()
    }

    /// Width of all rows of one token.
    pub fn embedding(&self) -> usize {
        self.rows.len() * self.width
    }

    /// Earlier tokens the hash of a token depends on.
    pub fn context(&self) -> usize {
        self.longest() - 1
    }

    /// Earlier positions the convolution of a position reads.
    pub fn history(&self) -> usize {
        (self.conv_kernel - 1) * self.longest()
    }

    /// Rows of the whole table (those of the hashes one after another).
    pub fn table_rows(&self) -> usize {
        self.rows.iter().sum::<u64>() as usize
    }

    /// Floats of the state of one sequence whose streams are `width` wide:
    /// the convolution's inputs and the tokens.
    pub fn state_len(&self, width: usize) -> usize {
        self.history() * width + self.context()
    }

    /// Parameters, for streams `width` wide with `hidden` channels each.
    pub fn params(&self, width: usize, hidden: usize) -> usize {
        self.table_rows() * self.width + self.embedding() * (width + hidden) + (3 + self.conv_kernel) * width
    }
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
