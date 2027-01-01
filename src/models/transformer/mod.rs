//! Llama-style decoder-only transformer with ternary projections.
//!
//! Parameter names mirror HuggingFace Llama checkpoints (without the `model.`
//! prefix), so converted weights map one-to-one.

mod attention;
mod block;
mod factory;
mod fingerprint;
mod gated_residual;
mod hyper;
mod mlp;
mod ngrams;
mod per_layer;
mod pooled_indexer;
mod streams;
#[cfg(test)]
mod tests;

pub use attention::Attention;
pub use block::Block;
pub(super) use block::{forward_blocks, Pass};
pub(super) use factory::LayerFactory;
pub use mlp::{FeedForward, Mlp};
use per_layer::PerLayerEmbeddings;
pub(super) use streams::{split, Readout};

use super::config::{LayerAttention, TransformerConfig};
use super::kv_cache::KvCache;
use super::mtp::MtpHead;
use super::vision::{names::VISUAL, VisionModel};
use crate::data::{Batch, Tokens, IGNORE_TARGET};
use crate::dtype::DType;
use crate::nn::functional as F;
use crate::nn::join_path;
use crate::nn::names::WEIGHT;
use crate::nn::{
    switch_adapters, Embedding, Forward, Init, InitBuilder, LoraConfig, Module, ModuleList, ParamBuilder, Positions, Projection,
    RotaryEmbedding, Shortlist,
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
    /// Norm of the merged heads, before `o_proj` (BitNet b1.58).
    pub const ATTN_SUB_NORM: &str = "attn_sub_norm";
    /// Selection of the positions attended over.
    pub const INDEXER: &str = "indexer";
    pub const GATE_PROJ: &str = "gate_proj";
    pub const UP_PROJ: &str = "up_proj";
    pub const DOWN_PROJ: &str = "down_proj";
    /// Norm of the gated product, before `down_proj` (BitNet b1.58).
    pub const FFN_SUB_NORM: &str = "ffn_sub_norm";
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
    /// Per-layer inputs (Gemma 4 E2B/E4B): embedding table `[vocab, layers ·
    /// width]`, projection of the input embeddings to them and its norm.
    pub const EMBED_TOKENS_PER_LAYER: &str = "embed_tokens_per_layer";
    pub const PER_LAYER_MODEL_PROJECTION: &str = "per_layer_model_projection";
    pub const PER_LAYER_PROJECTION_NORM: &str = "per_layer_projection_norm";
    /// Parts of every layer: gate, projection back to the hidden size, norm.
    pub const PER_LAYER_INPUT_GATE: &str = "per_layer_input_gate";
    pub const PER_LAYER_PROJECTION: &str = "per_layer_projection";
    pub const POST_PER_LAYER_INPUT_NORM: &str = "post_per_layer_input_norm";
    /// Hyper-connections around the attention and the MLP, and what gates
    /// the streams after the last layer (Qwen4).
    pub const ATTENTION_HC: &str = "hc_attn";
    pub const MLP_HC: &str = "hc_ffn";
    pub const HC_OUT: &str = "hc_out";
    /// Hashed n-gram embeddings of a layer (Qwen4), and their table.
    pub const NGRAMS: &str = "ngrams";
    pub const NGRAM_TABLE: &str = "table";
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

/// Complete language model.
pub struct Transformer {
    config: TransformerConfig,
    embed_tokens: Embedding,
    layers: ModuleList<Block>,
    readout: Readout,
    lm_head: Option<Box<dyn Projection>>,
    rope: RotaryEmbedding,
    /// RoPE of full-attention layers in hybrids (Gemma 4), if different.
    rope_full: Option<RotaryEmbedding>,
    /// Vision tower of a vision-language model (`visual.*`).
    visual: Option<VisionModel>,
    /// Multi-token prediction head (`mtp.*`).
    mtp: Option<MtpHead>,
    /// Per-layer inputs (Gemma 4 E2B/E4B).
    per_layer: Option<PerLayerEmbeddings>,
    /// Whether the LoRA adapters apply: they do, but inside
    /// [`Transformer::with_adapters_off`], the one place that sets it.
    adapters_enabled: bool,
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
        let readout = Readout::build(&mut f, "")?;
        let embed_rotation = f.rotation(EMBED_TOKENS, h)?;
        let lm_head = if config.tie_embeddings { None } else { Some(f.projection(LM_HEAD, h, v, config.lm_head, INIT_STD)?) };
        let per_layer = config.per_layer_inputs.map(|p| PerLayerEmbeddings::build(&mut f, p)).transpose()?;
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
            readout,
            lm_head,
            rope,
            rope_full,
            visual,
            mtp,
            per_layer,
            config,
            adapters_enabled: true,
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

    /// Whether the LoRA adapters apply (they do, but inside
    /// [`Transformer::with_adapters_off`]).
    pub fn adapters_enabled(&self) -> bool {
        self.adapters_enabled
    }

    /// Run `f` on the base model under the LoRA adapters, which are switched
    /// off meanwhile and on again afterwards, also when `f` panics. Switched
    /// off, the model computes bit for bit what its base without adapters
    /// does, and has its [`Transformer::fingerprint`]. Taking `&mut self`,
    /// no generator, cache or other thread can use the model meanwhile.
    pub fn with_adapters_off<T>(&mut self, f: impl FnOnce(&Self) -> T) -> T {
        /// Switches the adapters back on when dropped.
        struct On<'a>(&'a mut Transformer);
        impl Drop for On<'_> {
            fn drop(&mut self) {
                self.0.adapters_enabled = true;
                switch_adapters(&*self.0, true);
            }
        }
        self.adapters_enabled = false;
        switch_adapters(self, false);
        let on = On(self);
        f(on.0)
    }

    /// The vision tower, if the model has one.
    pub fn vision(&self) -> Option<&VisionModel> {
        self.visual.as_ref()
    }

    /// Final hidden states `[B, T, W]`, [`TransformerConfig::state_width`]
    /// wide, which [`Transformer::logits`] takes.
    pub fn forward_hidden(&self, tokens: &Tokens, cache: Option<&mut KvCache>) -> Tensor {
        let start = cache.as_ref().map_or(0, |c| c.next_position());
        assert!(
            start + tokens.seq <= self.config.max_seq_len,
            "sequence of {} tokens exceeds max_seq_len {}",
            start + tokens.seq,
            self.config.max_seq_len
        );
        let x = self.embed(tokens);
        let per_layer = self.per_layer.as_ref().map(|p| p.forward(tokens, &x));
        self.run_blocks(x, &Positions::From(start), cache, Pass { tokens: Some(tokens), per_layer: per_layer.as_ref(), ..Pass::default() })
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
    ///
    /// # Panics
    /// For models with per-layer inputs or n-gram embeddings, which need the
    /// token ids ([`Self::forward_hidden`]).
    pub fn forward_embedded(&self, x: Tensor, positions: &Positions<'_>, cache: Option<&mut KvCache>) -> Tensor {
        assert!(self.per_layer.is_none(), "per-layer inputs are computed from token ids, not embeddings");
        assert!(self.config.ngrams.is_none(), "n-gram embeddings are looked up by token ids, not embeddings");
        self.run_blocks(x, positions, cache, Pass::default())
    }

    /// Final hidden states for input embeddings `x` and what else the layers take.
    fn run_blocks(&self, x: Tensor, positions: &Positions<'_>, cache: Option<&mut KvCache>, pass: Pass<'_>) -> Tensor {
        self.readout.states(forward_blocks(&self.layers, self.config.streams(), x, self.ropes(), positions, cache, pass))
    }

    /// The rotary embeddings, for submodules running blocks of their own (MTP).
    pub(crate) fn ropes(&self) -> Ropes<'_> {
        Ropes { base: &self.rope, full: self.rope_full.as_ref() }
    }

    /// Project final hidden states to vocabulary logits.
    pub fn logits(&self, hidden: &Tensor) -> Tensor {
        self.vocabulary_logits(&self.readout.outputs(hidden))
    }

    /// Logits for `x: [B, T, H]`, as it leaves the readout.
    fn vocabulary_logits(&self, x: &Tensor) -> Tensor {
        let logits = match &self.lm_head {
            Some(head) => head.forward(x),
            None => self.embed_tokens.attend(x),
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
    /// `[B, T, W]` only (the vocabulary head, the largest single matrix,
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

    /// Output hidden states `[1, T, W]` of the multi-token prediction head
    /// for final hidden states `hidden` (`[1, T, W]`, of consecutive
    /// positions from `start`) paired with the `tokens` that follow them:
    /// the [`Transformer::mtp_logits`] of a row predict the token after its
    /// pair's. `cache` comes from [`Transformer::new_mtp_cache`].
    ///
    /// # Panics
    /// Without a head.
    pub fn forward_mtp(&self, tokens: &[u32], hidden: &Tensor, start: usize, cache: &mut KvCache) -> Tensor {
        let head = self.mtp.as_ref().expect("a multi-token prediction head");
        head.forward(&self.embed(&Tokens::single(tokens)), hidden, self.ropes(), &Positions::From(start), Some(cache))
    }

    /// Vocabulary logits of output hidden states of the multi-token prediction head.
    ///
    /// # Panics
    /// Without a head.
    pub fn mtp_logits(&self, hidden: &Tensor) -> Tensor {
        self.vocabulary_logits(&self.mtp_outputs(hidden))
    }

    /// What the vocabulary head takes for [`Self::mtp_logits`].
    pub(crate) fn mtp_outputs(&self, hidden: &Tensor) -> Tensor {
        self.mtp.as_ref().expect("a multi-token prediction head").outputs(hidden)
    }

    /// A cheaper way to the `keep` largest logits, if there is one (see
    /// [`Projection::shortlist`]).
    pub(crate) fn logits_shortlist(&self, keep: usize) -> Option<Result<Shortlist>> {
        self.lm_head.as_ref().filter(|_| self.config.final_logit_softcap.is_none())?.shortlist(keep)
    }

    /// Empty cache of the multi-token prediction head's layers for up to
    /// `capacity` pairs, stored as `dtype`.
    pub fn new_mtp_cache(&self, capacity: usize, dtype: DType) -> Result<KvCache> {
        KvCache::new(&self.config.mtp_config(), 1, capacity, dtype)
    }

    /// Mean next-token cross-entropy over the targets of a batch that count
    /// (all but [`IGNORE_TARGET`]). The vocabulary head, the largest matrix,
    /// only runs from the first to the last position with such a target, so
    /// the prompts of fine-tuning examples cost no logits.
    pub fn loss(&self, batch: &Batch) -> Tensor {
        let hidden = self.forward_hidden(&batch.inputs, None);
        let seq = batch.inputs.seq;
        let span = batch.supervised_span().unwrap_or(0..seq);
        let targets = batch.targets.columns(span.clone());
        let hidden = if span.len() == seq { hidden } else { hidden.narrow(1, span.start, span.len()) };
        let logits = self.logits(&hidden);
        F::cross_entropy(&logits.reshape([targets.len(), self.config.vocab_size]), &targets.ids, Some(IGNORE_TARGET))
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
    /// loaded into the model that wrote them). With its adapters switched
    /// off ([`Self::with_adapters_off`]) a model has the fingerprint of its
    /// base without them. See also [`Self::base_fingerprint`].
    pub fn fingerprint(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        /// Elements hashed at each end and in the middle of a weight.
        const SAMPLE: usize = 64;
        let windows = |len: usize| [0, len / 2, len.saturating_sub(SAMPLE)].map(|at| at..(at + SAMPLE).min(len));
        let counts = |name: &str| self.adapters_enabled || !LoraConfig::is_adapter_param(name);
        let config = match self.adapters_enabled {
            true => serde_json::to_string(&self.config),
            false => serde_json::to_string(&TransformerConfig { lora: None, ..self.config.clone() }),
        };
        let mut h = crate::storage::Fnv64::default();
        config.expect("configs serialize").hash(&mut h);
        for (name, buffer) in self.named_buffers().into_iter().filter(|(name, _)| counts(name)) {
            for data in buffer.data() {
                (&name, data.len()).hash(&mut h);
                for w in windows(data.len()) {
                    data[w].hash(&mut h);
                }
            }
        }
        for (name, tensor) in self.named_parameters().into_iter().filter(|(name, _)| counts(name)) {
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
            vec![(EMBED_TOKENS.into(), &self.embed_tokens), (LAYERS.into(), &self.layers), self.readout.child()];
        if let Some(head) = &self.lm_head {
            c.push((LM_HEAD.into(), head.as_ref() as &dyn Module));
        }
        if let Some(visual) = &self.visual {
            c.push((VISUAL.into(), visual));
        }
        if let Some(mtp) = &self.mtp {
            c.push((MTP.into(), mtp));
        }
        if let Some(per_layer) = &self.per_layer {
            c.extend(per_layer.children());
        }
        c
    }
}
