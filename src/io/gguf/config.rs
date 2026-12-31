//! Typed metadata accessors and the architecture-to-config mapping.

use super::meta::MetaValue;
use super::names::{block, BITNET, BITNET_B158, GLM5_NEXT, KIMI_LINEAR, QWEN35, QWEN4};
use super::tensor::I2_S;
use super::{GgufModel, MAX_IMPORTED_CONTEXT};
use crate::models::{
    ActivationKind, HyperConnectionConfig, LayerAttention, LinearAttentionConfig, LinearKind, NgramConfig, TransformerConfig,
};
use crate::nn::{ProjectionKind, RopeScaling};
use crate::{Result, TritError};

impl GgufModel {
    pub(super) fn meta(&self, suffix: &str) -> Option<&MetaValue> {
        self.metadata.get(&format!("{}.{suffix}", self.arch))
    }

    pub(super) fn need_u64(&self, suffix: &str) -> Result<usize> {
        self.meta(suffix)
            .and_then(MetaValue::as_u64)
            .map(|x| x as usize)
            .ok_or_else(|| self.error(format!("missing metadata {}.{suffix}", self.arch)))
    }

    /// A configuration error about the metadata, naming the file (as
    /// `self.error` does format errors).
    fn config_error(&self, msg: String) -> TritError {
        TritError::config(msg).at(&self.path)
    }

    pub(super) fn opt_u64(&self, suffix: &str) -> Option<usize> {
        self.meta(suffix).and_then(MetaValue::as_u64).map(|x| x as usize)
    }

    /// A flag, stored as such or as a number.
    fn opt_bool(&self, suffix: &str) -> Option<bool> {
        self.meta(suffix).and_then(MetaValue::as_bool)
    }

    pub(super) fn opt_f64(&self, suffix: &str) -> Option<f64> {
        self.meta(suffix).and_then(MetaValue::as_f64)
    }

    /// An array metadata entry, if every item converts.
    fn opt_array<T>(&self, suffix: &str, item: impl Fn(&MetaValue) -> Option<T>) -> Option<Vec<T>> {
        match self.meta(suffix)? {
            MetaValue::Array(items) => items.iter().map(item).collect(),
            _ => None,
        }
    }

    /// A bool array metadata entry (`indexer.types` of GLM-5.2/5.3 GGUF).
    pub(super) fn opt_bools(&self, suffix: &str) -> Option<Vec<bool>> {
        self.opt_array(suffix, MetaValue::as_bool)
    }

    /// The pattern of the first `layers` layers of Kimi Linear and
    /// GLM-5.3-Flash: llama.cpp marks the KDA layers by a per-layer
    /// `attention.head_count_kv` of zero.
    fn kimi_layers(&self, layers: usize, heads: usize) -> Result<(Vec<LayerAttention>, LinearAttentionConfig)> {
        let kv = self
            .opt_array("attention.head_count_kv", MetaValue::as_u64)
            .ok_or_else(|| self.error("missing per-layer attention.head_count_kv"))?;
        let types = kv.iter().take(layers).map(|&n| if n == 0 { LayerAttention::Linear } else { LayerAttention::Full }).collect();
        let dim = self.need_u64("kda.head_dim")?;
        let conv_kernel = self.need_u64("ssm.conv_kernel")?;
        let shape = LinearAttentionConfig {
            key_heads: heads,
            key_dim: dim,
            value_heads: heads,
            value_dim: dim,
            conv_kernel,
            kind: LinearKind::Kda,
            gate_lower_bound: self.opt_f64("kda.gate_lower_bound").map(|b| b as f32),
            sigmoid_gate: false,
        };
        Ok((types, shape))
    }

    /// The layer pattern of Qwen3.5 and Qwen4: Gated DeltaNet, with full attention at every
    /// `full_attention_interval`-th of the `layers` layers.
    fn qwen35_layers(&self, layers: usize) -> Result<(Vec<LayerAttention>, LinearAttentionConfig)> {
        let interval = self.opt_u64("full_attention_interval").unwrap_or(4);
        let recurrent = self.opt_bools("attention.recurrent_layers");
        if recurrent.as_ref().is_some_and(|r| r.len() < layers) {
            return Err(self.error("attention.recurrent_layers has fewer entries than the model layers"));
        }
        let linear = |i: usize| recurrent.as_ref().map_or(!(i + 1).is_multiple_of(interval), |r| r[i]);
        // A count beyond the limit is refused with the configuration.
        let layers = layers.min(TransformerConfig::MAX_LAYERS + 1);
        let types = (0..layers).map(|i| if linear(i) { LayerAttention::Linear } else { LayerAttention::Full }).collect();
        let dim = self.need_u64("ssm.state_size")?;
        let shape = LinearAttentionConfig {
            key_heads: self.need_u64("ssm.group_count")?,
            key_dim: dim,
            value_heads: self.need_u64("ssm.time_step_rank")?,
            value_dim: dim,
            conv_kernel: self.need_u64("ssm.conv_kernel")?,
            kind: LinearKind::GatedDeltaNet,
            gate_lower_bound: None,
            sigmoid_gate: self.arch == QWEN4,
        };
        Ok((types, shape))
    }

    /// The hyper-connections of GLM-5.3-Flash or Qwen4, if the model has any.
    fn hyper_connections(&self) -> Option<HyperConnectionConfig> {
        Some(HyperConnectionConfig {
            streams: self.opt_u64("hyper_connection.count")?,
            sinkhorn_iterations: self.opt_u64("hyper_connection.sinkhorn_iterations").unwrap_or(20),
            epsilon: self.opt_f64("hyper_connection.epsilon").map_or(1e-6, |e| e as f32),
            low_rank: self.opt_u64("hyper_connection.low_rank").unwrap_or(0),
        })
    }

    /// The hashed n-gram embeddings of Qwen4, if the model has any.
    fn ngrams(&self) -> Result<Option<NgramConfig>> {
        let Some(layers) = self.opt_array("ple.layers", MetaValue::as_u64) else { return Ok(None) };
        let &[layer] = layers.as_slice() else {
            return Err(self.config_error(format!("n-gram embeddings in layers {layers:?} are not supported, only in one")));
        };
        let need = |suffix: &str| {
            self.opt_array(suffix, MetaValue::as_u64).ok_or_else(|| self.error(format!("missing metadata {}.{suffix}", self.arch)))
        };
        let ngrams = NgramConfig {
            layer: layer as usize,
            heads: self.need_u64("ple.heads_per_ngram")?,
            width: self.need_u64("embedding_length_per_layer_input")?,
            conv_kernel: self.need_u64("ple.conv_kernel")?,
            boundary: self.need_u64("ple.eos_token_id")? as u32,
            multipliers: need("ple.layer_multipliers")?,
            rows: need("ple.head_vocab_sizes")?,
        };
        let starts = ngrams.rows.iter().scan(0u64, |next, &rows| {
            let first = *next;
            *next = first.saturating_add(rows);
            Some(first)
        });
        if ngrams.longest() != self.need_u64("ple.ngram_size")? || !starts.eq(need("ple.head_offsets")?) {
            return Err(self.config_error("n-gram embeddings whose tables do not follow one another".into()));
        }
        Ok(Some(ngrams))
    }

    /// The bound of the gate and up projections of every MLP, if there is
    /// one: per layer, but only one for all is supported.
    fn swiglu_clamp(&self) -> Result<Option<f32>> {
        let mut bounds = Vec::new();
        for key in ["swiglu_clamp_exp", "swiglu_clamp_shexp"] {
            bounds.extend(self.opt_array(key, MetaValue::as_f64).unwrap_or_default());
        }
        let Some(&bound) = bounds.first() else { return Ok(None) };
        if bounds.iter().any(|&b| b != bound) {
            return Err(self.config_error("SwiGLU bounds that differ between layers are not supported".into()));
        }
        Ok((bound > 0.0).then_some(bound as f32))
    }

    pub(super) fn read_config(&self) -> Result<TransformerConfig> {
        const MLA_ARCHS: &[&str] = &["deepseek2", "deepseek32", "glm4moe", KIMI_LINEAR, GLM5_NEXT];
        if !matches!(
            self.arch.as_str(),
            "llama"
                | "mistral"
                | "qwen2"
                | "qwen3"
                | BITNET
                | BITNET_B158
                | "glm4"
                | "glm4moe"
                | "deepseek2"
                | "deepseek32"
                | KIMI_LINEAR
                | GLM5_NEXT
                | QWEN35
                | QWEN4
        ) {
            return Err(self.config_error(format!("GGUF architecture '{}' is not supported yet (supported: llama, mistral, qwen2, qwen3, bitnet, bitnet-b1.58, glm4, glm4moe, deepseek2, deepseek32, kimi-linear, glm5-next, qwen35, qwen4exp)", self.arch)));
        }
        let moe_arch = self.opt_u64("expert_count").is_some_and(|n| n > 0);
        let mla_arch = MLA_ARCHS.contains(&self.arch.as_str());
        let glm5_next = self.arch == GLM5_NEXT;
        // KDA layers between MLA layers without positional encoding.
        let kimi = self.arch == KIMI_LINEAR || glm5_next;
        let hidden = self.need_u64("embedding_length")?;
        let heads = self.need_u64("attention.head_count")?;
        // Per layer (Kimi Linear: zero on the KDA layers), take the largest.
        let kv_heads = match self.opt_array("attention.head_count_kv", MetaValue::as_u64) {
            Some(kv) => kv.into_iter().max().map_or(heads, |n| n as usize),
            None => self.opt_u64("attention.head_count_kv").unwrap_or(heads),
        };
        let qwen4 = self.arch == QWEN4;
        // Gated DeltaNet between full attention with output gates.
        let qwen35 = self.arch == QWEN35 || qwen4;
        // Not a ternary model: its matrices are used as they are stored.
        let dense = glm5_next || qwen4;
        let bitnet = [BITNET, BITNET_B158].contains(&self.arch.as_str());
        // bitnet.cpp stores Falcon-E and the other 1.58-bit models without
        // sub-norms as `llama`; only it writes matrices of this type.
        let bitnet_weights = bitnet || self.tensors.iter().any(|(name, t)| t.ty == I2_S && block(name).is_some());
        let mut layers = self.need_u64("block_count")?;
        let mut mtp_layers = 0;
        // The blocks of the multi-token prediction head follow the model's.
        if let Some(mtp) = self.opt_u64("nextn_predict_layers").filter(|&n| (qwen35 || glm5_next) && n > 0) {
            layers = layers.checked_sub(mtp).ok_or_else(|| self.error(format!("{mtp} prediction layers of {layers} blocks")))?;
            if qwen4 && self.tensors.contains_key(&format!("blk.{layers}.nextn.eh_proj.weight")) {
                mtp_layers = mtp;
            } else {
                eprintln!("note: skipping the multi-token prediction head of {} (text model only)", self.path.display());
            }
        }
        let (layer_types, linear_attention) = match () {
            _ if kimi => self.kimi_layers(layers, heads).map(|(t, l)| (t, Some(l)))?,
            _ if qwen35 => self.qwen35_layers(layers).map(|(t, l)| (t, Some(l)))?,
            _ => (Vec::new(), None),
        };
        let head_dim = self
            .opt_u64("attention.key_length")
            .or_else(|| (self.arch == "llama" || self.arch == "mistral").then(|| self.opt_u64("rope.dimension_count")).flatten())
            .unwrap_or_else(|| TransformerConfig::default_head_dim(hidden, heads));
        let vocab = self
            .opt_u64("vocab_size")
            .or_else(|| self.tensors.get("token_embd.weight").and_then(|t| t.matrix_shape().ok()).map(|(rows, _)| rows))
            .ok_or_else(|| self.error("missing vocabulary size"))?;
        let rope_scaling = match self.meta("rope.scaling.type").and_then(MetaValue::as_str) {
            None | Some("none" | "default") => None,
            // llama.cpp's converter writes this for BitNet models.
            Some("linear") if self.opt_f64("rope.scaling.factor") == Some(1.0) => None,
            // llama.cpp writes YaRN as scaling factor + original context length,
            // with attention_factor / beta_fast / beta_slow when non-default.
            Some("yarn") => {
                let original = self
                    .opt_u64("rope.scaling.original_context_length")
                    .ok_or_else(|| self.error("YaRN scaling needs rope.scaling.original_context_length"))?;
                let factor = self.meta("rope.scaling.factor").and_then(MetaValue::as_f64).map(|f| f as f32).unwrap_or(1.0);
                let RopeScaling::Yarn { mut attention_factor, .. } = RopeScaling::yarn(factor, original);
                // llama.cpp stores the multiplier already scaled by 0.1, so the
                // DeepSeek attention factor is multiplier·ln(factor)+1 directly.
                let mscale = |m: f32| if factor <= 1.0 { 1.0 } else { m * factor.ln() + 1.0 };
                if let Some(a) = self.meta("rope.scaling.attn_factor").and_then(MetaValue::as_f64).map(|f| f as f32) {
                    attention_factor = a;
                } else if let Some(log) =
                    self.meta("rope.scaling.yarn_log_multiplier").and_then(MetaValue::as_f64).map(|f| f as f32).filter(|&m| m != 0.0)
                {
                    attention_factor = mscale(log);
                }
                Some(RopeScaling::Yarn {
                    factor,
                    original_max_positions: original,
                    beta_fast: self.meta("rope.scaling.beta_fast").and_then(MetaValue::as_f64).map(|f| f as f32).unwrap_or(32.0),
                    beta_slow: self.meta("rope.scaling.beta_slow").and_then(MetaValue::as_f64).map(|f| f as f32).unwrap_or(1.0),
                    attention_factor,
                    truncate: true,
                })
            }
            Some(other) => return Err(self.config_error(format!("GGUF RoPE scaling '{other}' is not supported"))),
        };
        // GLM-5.3-Flash rotates nothing, and says so with a zero.
        let rope_dim = self.opt_u64("rope.dimension_count").filter(|&d| d > 0).unwrap_or(head_dim);
        let cfg = TransformerConfig {
            vocab_size: vocab,
            hidden_size: hidden,
            // Every layer of Qwen4 has experts, and nothing states another width.
            intermediate_size: self.need_u64(if qwen4 { "expert_feed_forward_length" } else { "feed_forward_length" })?,
            num_layers: layers,
            mtp_layers,
            num_heads: heads,
            num_kv_heads: kv_heads,
            head_dim,
            max_seq_len: self.need_u64("context_length")?.min(MAX_IMPORTED_CONTEXT),
            rope_theta: self.opt_f64("rope.freq_base").map_or(TransformerConfig::DEFAULTS.rope_theta, |x| x as f32),
            norm_eps: self.opt_f64("attention.layer_norm_rms_epsilon").map_or(TransformerConfig::DEFAULTS.norm_eps, |x| x as f32),
            qk_norm: self.arch == "qwen3" || qwen35,
            attn_output_gate: qwen35,
            hadamard_block: self.hadamard.as_ref().map(|h| h.block),
            projection: if dense { ProjectionKind::Dense } else { TransformerConfig::DEFAULTS.projection },
            quantize_activations: !dense && TransformerConfig::DEFAULTS.quantize_activations,
            hyper_connections: self.hyper_connections(),
            ngrams: self.ngrams()?,
            mlp_clamp: self.swiglu_clamp()?,
            activation: if self.arch == BITNET_B158 { ActivationKind::Relu2 } else { ActivationKind::Silu },
            sub_norms: bitnet,
            activation_blocks: !bitnet_weights,
            rotary_fraction: (rope_dim as f32 / head_dim.max(1) as f32).min(1.0),
            rope_scaling,
            tie_embeddings: !self.tensors.contains_key("output.weight"),
            mla: if mla_arch {
                let kv_lora = self.need_u64("attention.kv_lora_rank")?;
                // The rotary share of the compressed projection is what remains
                // after the latent rows: derivable from the tensor shape itself,
                // which never lies about what the writer stored.
                let kv_a = self.tensors.iter().find(|(name, _)| name.ends_with(".attn_kv_a_mqa.weight"));
                let rope_dim = match kv_a.and_then(|(_, t)| t.matrix_shape().ok()) {
                    Some((rows, _)) => rows
                        .checked_sub(kv_lora)
                        .ok_or_else(|| self.error(format!("attn_kv_a_mqa has {rows} rows, fewer than kv_lora_rank {kv_lora}")))?,
                    None => self.opt_u64("attention.rope_head_dim").ok_or_else(|| self.error("missing MLA rotary head width"))?,
                };
                // Conversions for llama.cpp's absorbed MLA (split attn_k_b /
                // attn_v_b) give the per-head widths as *_length_mla and the
                // widths of the latent form as key/value_length.
                let (key_length, value_length) = match self.opt_u64("attention.key_length_mla") {
                    Some(k) => (k, self.opt_u64("attention.value_length_mla")),
                    None => (self.need_u64("attention.key_length")?, self.opt_u64("attention.value_length")),
                };
                let nope = key_length
                    .checked_sub(rope_dim)
                    .ok_or_else(|| self.error(format!("attention.key_length {key_length} is smaller than the rotary width {rope_dim}")))?;
                Some(crate::models::MlaConfig {
                    q_lora_rank: self.opt_u64("attention.q_lora_rank").unwrap_or(0),
                    kv_lora_rank: kv_lora,
                    qk_nope_head_dim: nope,
                    qk_rope_head_dim: rope_dim,
                    v_head_dim: value_length.unwrap_or(nope),
                })
            } else {
                None
            },
            layer_types,
            linear_attention,
            nope_full_attention: kimi,
            indexer_types: self.opt_bools("attention.indexer.types"),
            indexer: self
                .opt_u64("attention.indexer.top_k")
                .map(|topk| -> Result<_> {
                    Ok(crate::models::IndexerConfig {
                        heads: self.need_u64("attention.indexer.head_count")?,
                        head_dim: self.need_u64("attention.indexer.key_length")?,
                        topk,
                        // Qwen4 states the size of the groups for every layer.
                        pool: match self.opt_array("attention.compress_ratios", MetaValue::as_u64) {
                            Some(ratios) => ratios.into_iter().max().map_or(1, |n| n.max(1) as usize),
                            None => self.opt_u64("attention.indexer.kpool").unwrap_or(1),
                        },
                    })
                })
                .transpose()?,
            moe: if moe_arch {
                use crate::models::{MoeConfig, Routing};
                let sigmoid = self.opt_u64("expert_gating_func").is_some_and(|g| g == 2);
                let expert_width = self.need_u64("expert_feed_forward_length")?;
                let shared = match self.opt_u64("expert_shared_feed_forward_length") {
                    Some(width) => width,
                    None => {
                        let count = self.opt_u64("expert_shared_count").unwrap_or(0);
                        count
                            .checked_mul(expert_width)
                            .ok_or_else(|| self.error(format!("{count} shared experts of width {expert_width} overflow")))?
                    }
                };
                Some(MoeConfig {
                    num_experts: self.need_u64("expert_count")?,
                    experts_per_token: self.need_u64("expert_used_count")?,
                    expert_intermediate_size: expert_width,
                    dense_layers: self.opt_u64("leading_dense_block_count").unwrap_or(0),
                    shared_intermediate_size: shared,
                    routing: if sigmoid { Routing::Sigmoid } else { Routing::Softmax },
                    // llama.cpp always renormalises the expert weights of these.
                    normalize_weights: self.opt_bool("expert_weights_norm").unwrap_or(kimi || qwen4),
                    shared_gate: qwen4,
                    routed_scaling_factor: self.opt_f64("expert_weights_scale").map_or(1.0, |x| x as f32),
                    n_group: self.opt_u64("expert_group_count").unwrap_or(0),
                    topk_group: self.opt_u64("expert_group_used_count").unwrap_or(0),
                })
            } else {
                None
            },
            ..TransformerConfig::DEFAULTS
        };
        cfg.validate().map_err(|e| e.at(&self.path))?;
        Ok(cfg)
    }
}
