//! Decoder-only transformer configuration.

use serde::{Deserialize, Serialize};

use crate::nn::{LoraConfig, ProjectionKind};
use crate::{Result, TritError};

fn default_rope_theta() -> f32 {
    10_000.0
}

fn default_norm_eps() -> f32 {
    1e-5
}

fn default_true() -> bool {
    true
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
    /// Share the embedding matrix with the output projection.
    #[serde(default = "default_true")]
    pub tie_embeddings: bool,
    /// Weight type of attention/MLP projections.
    #[serde(default)]
    pub projection: ProjectionKind,
    /// Weight type of the (untied) output head.
    #[serde(default = "dense_kind")]
    pub lm_head: ProjectionKind,
    /// Quantise projection inputs to int8 (BitNet b1.58 "W1.58A8").
    #[serde(default = "default_true")]
    pub quantize_activations: bool,
    #[serde(default)]
    pub dropout: f32,
    /// Low-rank adapters attached to projections.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora: Option<LoraConfig>,
}

fn dense_kind() -> ProjectionKind {
    ProjectionKind::Dense
}

/// SwiGLU hidden size rounded up to a multiple of 64 (≈ 8/3 · hidden).
pub fn swiglu_hidden(hidden: usize) -> usize {
    (hidden * 8 / 3).div_ceil(64) * 64
}

impl TransformerConfig {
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
            head_dim: hidden_size / num_heads.max(1),
            max_seq_len,
            rope_theta: default_rope_theta(),
            norm_eps: default_norm_eps(),
            tie_embeddings: true,
            projection: ProjectionKind::Ternary,
            lm_head: ProjectionKind::Dense,
            quantize_activations: true,
            dropout: 0.0,
            lora: None,
        }
    }

    /// Named size presets.
    pub fn preset(name: &str, vocab_size: usize) -> Result<Self> {
        let cfg = match name {
            "nano" => Self::new(vocab_size, 64, 2, 4, 2, 256),
            "tiny" => Self::new(vocab_size, 128, 4, 4, 2, 512),
            "small" => Self::new(vocab_size, 256, 6, 8, 4, 1024),
            "base" => Self::new(vocab_size, 512, 8, 8, 4, 2048),
            "medium" => Self::new(vocab_size, 1024, 16, 16, 8, 2048),
            "large" => Self::new(vocab_size, 2048, 24, 32, 8, 4096),
            other => return Err(TritError::config(format!("unknown preset '{other}' (nano, tiny, small, base, medium, large)"))),
        };
        Ok(cfg)
    }

    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    pub fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    pub fn validate(&self) -> Result<()> {
        let fail = |m: String| Err(TritError::config(m));
        if self.vocab_size == 0 || self.hidden_size == 0 || self.num_layers == 0 {
            return fail("vocab_size, hidden_size and num_layers must be positive".into());
        }
        if self.num_heads == 0 || self.num_kv_heads == 0 || !self.num_heads.is_multiple_of(self.num_kv_heads) {
            return fail(format!("num_heads ({}) must be a positive multiple of num_kv_heads ({})", self.num_heads, self.num_kv_heads));
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return fail(format!("head_dim ({}) must be positive and even for RoPE", self.head_dim));
        }
        if !(0.0..1.0).contains(&self.dropout) {
            return fail(format!("dropout {} must be in [0, 1)", self.dropout));
        }
        if let Some(l) = &self.lora {
            if l.rank == 0 {
                return fail("LoRA rank must be positive".into());
            }
        }
        Ok(())
    }

    /// Parameters of one transformer block.
    pub fn block_params(&self) -> usize {
        let h = self.hidden_size;
        let attn = h * self.q_dim() + 2 * h * self.kv_dim() + self.q_dim() * h;
        let mlp = 3 * h * self.intermediate_size;
        attn + mlp + 2 * h
    }

    /// Total parameter count (excluding LoRA adapters).
    pub fn num_params(&self) -> usize {
        let emb = self.vocab_size * self.hidden_size;
        let head = if self.tie_embeddings { 0 } else { emb };
        emb + head + self.num_layers * self.block_params() + self.hidden_size
    }

    /// Bytes of a KV cache for `batch × seq` tokens (`f32`).
    pub fn kv_cache_bytes(&self, batch: usize, seq: usize) -> u64 {
        (2 * self.num_layers * batch * seq * self.kv_dim() * 4) as u64
    }

    /// Approximate bytes of packed inference weights (ternary blocks at 4 bits,
    /// dense tensors at `dense_bytes` per element).
    pub fn packed_bytes(&self, dense_bytes: usize) -> u64 {
        let ternary =
            if self.projection == ProjectionKind::Ternary { self.num_layers * (self.block_params() - 2 * self.hidden_size) } else { 0 };
        let dense = self.num_params() - ternary;
        (ternary.div_ceil(2) + dense * dense_bytes) as u64
    }

    /// Approximate bytes needed to train with AdamW (weights, grads, two moments).
    pub fn training_bytes(&self) -> u64 {
        (self.num_params() * 4 * 4) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_validate_and_roundtrip_json() {
        for p in ["nano", "tiny", "small", "base", "medium", "large"] {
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
        assert_eq!(c.kv_cache_bytes(1, 10), 2 * 2 * 10 * 32 * 4);
        assert!(c.packed_bytes(2) < (c.num_params() * 4) as u64);
    }
}
