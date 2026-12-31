//! Consistency checks of a [`TransformerConfig`].

use super::{LayerAttention, TransformerConfig};
use crate::{bail, Result};

/// Upper bound of every MLA rank and head width (real models use at most a
/// few thousand): larger values from a corrupt header would only overflow
/// the sizes derived from them, or allocate rotary tables without limit.
const MAX_MLA_WIDTH: usize = 1 << 16;
/// Largest head count, head width and kernel of linear-attention layers: the
/// products of three of them that size their states cannot overflow.
const MAX_LINEAR_WIDTH: usize = 1 << 16;
/// Most residual streams and Sinkhorn rounds of hyper-connections (4 and 20
/// in GLM-5.3-Flash): they multiply the work of every token.
const MAX_STREAMS: usize = 64;
const MAX_SINKHORN: usize = 1000;

impl TransformerConfig {
    /// Longest supported context. The rotary tables are built for every
    /// position up front, so a header's `max_seq_len` decides an allocation
    /// that no tensor data in the file bounds.
    pub const MAX_SEQ_LEN: usize = 1 << 20;

    /// Deepest supported stack (real models have a few hundred layers at
    /// most): building a layer looks over the layers after it, so a header's
    /// `num_layers` must not decide that cost before any tensor is read.
    pub const MAX_LAYERS: usize = 1 << 16;

    pub fn validate(&self) -> Result<()> {
        for (name, value, max) in [("max_seq_len", self.max_seq_len, Self::MAX_SEQ_LEN), ("num_layers", self.num_layers, Self::MAX_LAYERS)]
        {
            if value == 0 || value > max {
                bail!(Config, "{name} {value} must be between 1 and {max}");
            }
        }
        if let Some(i) = &self.indexer {
            if i.pool == 0 || !i.topk.is_multiple_of(i.pool) {
                bail!(Config, "the DSA indexer cannot select {} positions in groups of {}", i.topk, i.pool);
            }
            match &self.mla {
                Some(m) if i.pool > 1 && m.qk_rope_head_dim > 0 => {
                    bail!(Config, "the DSA indexer only pools keys without rotary positions")
                }
                Some(m) if m.q_lora_rank > 0 => {}
                Some(_) => bail!(Config, "the DSA indexer scores queries from the low-rank latent: q_lora_rank must be positive"),
                None => bail!(Config, "the DSA indexer requires MLA attention"),
            }
        }
        if let Some(m) = &self.mla {
            let widths = [m.q_lora_rank, m.kv_lora_rank, m.qk_nope_head_dim, m.qk_rope_head_dim, m.v_head_dim];
            // Without positions the rotary part may be missing, but not the whole key.
            let rotary = if self.nope_full_attention { m.qk_head_dim() > 0 } else { m.qk_rope_head_dim > 0 };
            if m.kv_lora_rank == 0 || m.v_head_dim == 0 || !rotary || !m.qk_rope_head_dim.is_multiple_of(2) {
                bail!(Config, "MLA needs positive kv_lora_rank and v_head_dim and a positive even qk_rope_head_dim: {m:?}");
            }
            if widths.iter().any(|&w| w > MAX_MLA_WIDTH) {
                bail!(Config, "MLA ranks and head widths must not exceed {MAX_MLA_WIDTH}: {m:?}");
            }
        }
        if let Some(h) = &self.hyper_connections {
            let sizes = (1..=MAX_STREAMS).contains(&h.streams) && (1..=MAX_SINKHORN).contains(&h.sinkhorn_iterations);
            if !sizes || !(h.epsilon > 0.0 && h.epsilon < 1.0) {
                bail!(Config, "invalid hyper-connections: {h:?}");
            }
            if self.sandwich_norms || self.layer_scalar || self.per_layer_inputs.is_some() {
                bail!(Config, "hyper-connections cannot be combined with sandwich norms, layer scalars or per-layer inputs");
            }
        }
        if self.vocab_size == 0 || self.hidden_size == 0 {
            bail!(Config, "vocab_size and hidden_size must be positive");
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
                    if [l.key_heads, l.value_heads, l.key_dim, l.value_dim, l.conv_kernel]
                        .iter()
                        .all(|n| (1..=MAX_LINEAR_WIDTH).contains(n))
                        && l.value_heads.is_multiple_of(l.key_heads) => {}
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
        if self.sub_norms && (self.moe.is_some() || self.mla.is_some() || self.layer_types.contains(&LayerAttention::Linear)) {
            bail!(Config, "sub-norms are only supported with softmax attention and dense MLPs");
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
        if self.kv_shared_layers > 0 {
            if self.kv_shared_layers >= self.num_layers {
                bail!(
                    Config,
                    "{} KV-shared layers leave no layer of {} to compute keys and values",
                    self.kv_shared_layers,
                    self.num_layers
                );
            }
            if self.mla.is_some() || self.layer_types.contains(&LayerAttention::Linear) {
                bail!(Config, "KV sharing is only supported between softmax attention layers");
            }
            if let Some(i) = (self.first_kv_shared_layer()..self.num_layers).find(|&i| self.kv_source(i).is_none()) {
                bail!(Config, "KV-shared layer {i} has no earlier {:?} layer to take keys and values from", self.layer_attention(i));
            }
        }
        if self.double_wide_shared_mlp && self.moe.is_some() {
            bail!(Config, "double-wide MLPs of KV-shared layers are only supported with dense MLPs");
        }
        if self.per_layer_inputs.is_some_and(|p| p.width == 0 || p.vocab_size == 0) {
            bail!(Config, "per-layer inputs need a positive width and vocabulary");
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
            l.validate()?;
            if let Some(range) = l.layers.filter(|r| r.start >= self.num_layers) {
                bail!(Config, "LoRA layers {range} select none of the {} layers", self.num_layers);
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
}
