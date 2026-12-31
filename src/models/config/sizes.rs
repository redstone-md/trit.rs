//! Per-layer geometry, parameter counts and memory estimates of a [`TransformerConfig`].

use super::{LayerAttention, LinearAttentionConfig, TransformerConfig};
use crate::dtype::DType;
use crate::models::vision::VisionConfig;
use crate::nn::ProjectionKind;
use crate::quant::TernaryLayout;

impl TransformerConfig {
    /// `[out, in]` shapes of the ternary projections of one block: q, k, v, o,
    /// then gate, up, down of the MLP or of every expert.
    pub fn projection_shapes(&self) -> Vec<(usize, usize)> {
        self.layer_projection_shapes(0)
    }

    /// [`Self::projection_shapes`] of layer `i` (heterogeneous hybrids differ).
    pub fn layer_projection_shapes(&self, i: usize) -> Vec<(usize, usize)> {
        let h = self.hidden_size;
        let (q, kv) = (self.layer_q_dim(i), self.layer_kv_dim(i));
        let (f, mlps) = self.moe.map_or((self.layer_intermediate_size(i), 1), |m| (m.expert_intermediate_size, m.num_experts));
        let mut shapes = match self.linear_layer(i) {
            Some(l) => l.projection_shapes(h),
            None => {
                let q_out = if self.attn_output_gate { 2 * q } else { q };
                let keys = match () {
                    // KV-shared layers have no key and value projections.
                    _ if self.kv_shared(i) => 0,
                    _ if self.layer_k_eq_v(i) => 1,
                    _ => 2,
                };
                [vec![(q_out, h)], vec![(kv, h); keys], vec![(h, q)]].concat()
            }
        };
        for _ in 0..mlps {
            shapes.extend([(f, h), (f, h), (h, f)]);
        }
        if self.moe.is_some_and(|m| m.shared_intermediate_size > 0) {
            let sf = self.moe.expect("checked").shared_intermediate_size;
            shapes.extend([(sf, h), (sf, h), (h, sf)]);
        }
        // Gate and projection of the layer's per-layer input.
        if let Some(p) = self.per_layer_inputs {
            shapes.extend([(p.width, h), (h, p.width)]);
        }
        shapes
    }

    /// `[out, in]` shapes of every projection of the model that is ternary
    /// when its projections are: those of the blocks, then the projection of
    /// the input embeddings to the per-layer inputs.
    fn all_projection_shapes(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let per_layer = self.per_layer_inputs.map(|p| (self.num_layers * p.width, self.hidden_size));
        (0..self.num_layers).flat_map(|i| self.layer_projection_shapes(i)).chain(per_layer)
    }

    /// Whether layer `i`'s values are its keys (`v_proj` absent, Gemma 4 global layers).
    pub fn layer_k_eq_v(&self, i: usize) -> bool {
        matches!((&self.full_attention, self.layer_attention(i)), (Some(o), LayerAttention::Full) if o.k_eq_v)
    }

    /// Index of the first KV-shared layer (`num_layers` without KV sharing).
    pub fn first_kv_shared_layer(&self) -> usize {
        self.num_layers.saturating_sub(self.kv_shared_layers)
    }

    /// Whether layer `i` reuses the keys and values of an earlier layer
    /// ([`Self::kv_source`]) instead of computing and caching its own.
    pub fn kv_shared(&self, i: usize) -> bool {
        i >= self.first_kv_shared_layer()
    }

    /// The layer whose keys and values the KV-shared layer `i` attends over:
    /// the last layer of the same attention span before the shared ones
    /// (`None` for the other layers).
    pub fn kv_source(&self, i: usize) -> Option<usize> {
        let first = self.first_kv_shared_layer();
        let span = self.layer_attention(i);
        (i >= first).then(|| (0..first).rev().find(|&j| self.layer_attention(j) == span)).flatten()
    }

    /// Hidden size of layer `i`'s dense MLP (doubled on the KV-shared layers
    /// of Gemma 4 E2B).
    pub fn layer_intermediate_size(&self, i: usize) -> usize {
        if self.double_wide_shared_mlp && self.kv_shared(i) {
            2 * self.intermediate_size
        } else {
            self.intermediate_size
        }
    }

    /// Attention span of layer `i`.
    pub fn layer_attention(&self, i: usize) -> LayerAttention {
        self.layer_types.get(i).copied().unwrap_or_default()
    }

    /// The shape of layer `i`'s linear attention, if that is what it has.
    fn linear_layer(&self, i: usize) -> Option<&LinearAttentionConfig> {
        self.linear_attention.as_ref().filter(|_| self.layer_attention(i) == LayerAttention::Linear)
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
            && self.layer_types.contains(&LayerAttention::Full)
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

    /// Parameters of one transformer block (projections, router, norms,
    /// residual scalar).
    pub fn block_params(&self) -> usize {
        self.layer_block_params(0)
    }

    /// [`Self::block_params`] of layer `i`.
    pub fn layer_block_params(&self, i: usize) -> usize {
        let router =
            self.moe.map_or(0, |m| if i < m.dense_layers { 0 } else { (m.num_experts + usize::from(m.shared_gate)) * self.hidden_size });
        let attention = match (self.linear_layer(i), &self.indexer) {
            (Some(l), _) => l.dense_params(self.hidden_size),
            (None, indexer) => {
                // KV-shared layers normalise queries only.
                let qk_norm = if self.qk_norm { (if self.kv_shared(i) { 1 } else { 2 }) * self.layer_head_dim(i) } else { 0 };
                qk_norm + indexer.filter(|_| self.mla.is_none()).map_or(0, |x| x.pooled_params(self.hidden_size))
            }
        };
        // Gated hyper-connections normalise the streams themselves.
        let own_norms = self.hyper_connections.is_some_and(|c| c.low_rank > 0);
        let norms = match () {
            _ if own_norms => 0,
            _ if self.sandwich_norms => 4,
            _ => 2,
        };
        let norms = (norms + usize::from(self.per_layer_inputs.is_some())) * self.hidden_size;
        let sub_norms = if self.sub_norms { self.layer_q_dim(i) + self.layer_intermediate_size(i) } else { 0 };
        let scalar = usize::from(self.layer_scalar);
        let hyper = self.hyper_connections.map_or(0, |c| 2 * c.params(self.hidden_size));
        self.layer_projection_shapes(i).iter().map(|(r, c)| r * c).sum::<usize>() + router + attention + norms + sub_norms + scalar + hyper
    }

    /// Parameters stored as ternary weights.
    pub fn ternary_params(&self) -> usize {
        if self.projection == ProjectionKind::Ternary {
            self.all_projection_shapes().map(|(r, c)| r * c).sum()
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
        emb + head + blocks + self.output_params() + vision + self.mtp_params() + self.per_layer_params()
    }

    /// Parameters between the last layer and the output head, and of the
    /// n-gram embeddings.
    fn output_params(&self) -> usize {
        let h = self.hidden_size;
        self.hyper_connections.map_or(h, |c| c.output_params(h)) + self.ngrams.as_ref().map_or(0, |n| n.params(self.streams() * h, h))
    }

    /// Residual streams between the layers.
    pub fn streams(&self) -> usize {
        self.hyper_connections.map_or(1, |c| c.streams)
    }

    /// Width of the final hidden states: of all residual streams, where gates
    /// read them apart (Qwen4), else of one.
    pub fn state_width(&self) -> usize {
        self.hidden_size * self.hyper_connections.filter(|c| c.low_rank > 0).map_or(1, |c| c.streams)
    }

    /// Parameters of the per-layer inputs outside the blocks: their embedding
    /// table, the projection of the input embeddings and its norm.
    fn per_layer_params(&self) -> usize {
        self.per_layer_inputs.map_or(0, |p| {
            let all = self.num_layers * p.width;
            p.vocab_size * all + all * self.hidden_size + p.width
        })
    }

    /// Parameters of the multi-token prediction head: input projection,
    /// norms, its layers and what follows them.
    fn mtp_params(&self) -> usize {
        let h = self.hidden_size;
        if self.mtp_layers == 0 {
            0
        } else {
            let head = self.mtp_config();
            2 * h * h + h + head.state_width() + self.mtp_layers * head.block_params() + head.output_params()
        }
    }

    /// Bytes of a KV cache for `batch × seq` tokens stored as `dtype` (none
    /// for KV-shared layers, keys only for MLA layers), including the recurrent states of linear-attention layers, as many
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
        // KV-shared layers read another layer's cache and store nothing; MLA
        // rows are their own values, with the f32 DSA indexer keys beside them.
        let per_token: usize = (0..self.num_layers)
            .filter(|&i| self.layer_attention(i) != LayerAttention::Linear && !self.kv_shared(i))
            .map(|i| match self.mla {
                Some(_) => self.layer_kv_dim(i) * element + self.layer_indexer_dim(i) * crate::dtype::F32_BYTES,
                None => 2 * self.layer_kv_dim(i) * element + self.layer_indexer_dim(i) * crate::dtype::F32_BYTES,
            })
            .sum();
        let ngrams = self.ngrams.as_ref().map_or(0, |n| n.state_len(self.streams() * self.hidden_size)) * crate::dtype::F32_BYTES;
        (per_token * batch * seq + copies * batch * (linear * state + ngrams)) as u64
    }

    /// Width of the indexer row layer `i` caches per token (0 without an
    /// indexer or where the layer reuses another layer's indices).
    pub fn layer_indexer_dim(&self, i: usize) -> usize {
        match (&self.indexer, &self.mla) {
            (Some(idx), Some(_)) if self.indexer_full(i) => idx.row_width(),
            (Some(idx), None) => idx.head_dim,
            _ => 0,
        }
    }

    /// Bytes of packed inference weights: ternary projections in the compute
    /// layout, everything else at `dense_bytes` per element.
    pub fn packed_bytes(&self, dense_bytes: usize) -> u64 {
        let ternary = if self.projection == ProjectionKind::Ternary {
            self.all_projection_shapes().map(|(r, c)| TernaryLayout::COMPUTE.packed_len(r, c)).sum()
        } else {
            0
        };
        (ternary + (self.num_params() - self.ternary_params()) * dense_bytes) as u64
    }
}
