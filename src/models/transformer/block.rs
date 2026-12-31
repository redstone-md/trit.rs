//! Pre-norm decoder block and the loop running a stack of them.

use super::attention::Attention;
use super::factory::LayerFactory;
use super::mlp::{FeedForward, Mlp};
use super::names::*;
use super::ngrams::NgramEmbeddings;
use super::per_layer::LayerInput;
use super::streams::{self, Connection};
use super::Ropes;
use crate::data::Tokens;
use crate::kernels::buffers::Recycling;
use crate::models::config::LayerAttention;
use crate::models::deltanet::DeltaRule;
use crate::models::kv_cache::{AttentionKv, KvCache, SharedKv};
use crate::models::mla::Mla;
use crate::models::moe::MoeMlp;
use crate::nn::join_path;
use crate::nn::{Dropout, Forward, Init, Module, ModuleList, Positions, RMSNorm};
use crate::tensor::Tensor;
use crate::Result;

/// Token mixer of a block: softmax attention, a delta rule (Gated DeltaNet
/// or KDA) or MLA.
pub enum Mixer {
    Attention(Attention),
    Linear(DeltaRule),
    Mla(Mla),
}

/// Pre-norm transformer block.
pub struct Block {
    /// Norms before the attention and the MLP, unless the connections to
    /// the residual streams normalise them (Qwen4).
    input_layernorm: Option<RMSNorm>,
    mixer: Mixer,
    post_attention_layernorm: Option<RMSNorm>,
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
    /// Adds the layer's per-layer input (Gemma 4 E2B/E4B).
    per_layer_input: Option<LayerInput>,
    /// Connections of the attention and the MLP to several residual streams
    /// (GLM-5.3-Flash, Qwen4) instead of additions to a single one.
    hyper: Option<[Connection; 2]>,
    /// Adds hashed n-gram embeddings to the streams first (one layer of Qwen4).
    ngrams: Option<NgramEmbeddings>,
    /// Index of the layer in its stack (and its cache).
    index: usize,
}

/// What the layers of one forward pass share besides the hidden states.
#[derive(Default)]
pub(crate) struct Pass<'a> {
    /// The token ids, unless the pass started from embeddings.
    pub tokens: Option<&'a Tokens>,
    /// Per-layer inputs `[B, T, layers, width]` (Gemma 4 E2B/E4B).
    pub per_layer: Option<&'a Tensor>,
    /// DSA top-k indices of the latest full-indexer layer, reused by the
    /// shared-indexer layers after it (GLM-5.2/5.3).
    pub link: Option<Vec<Vec<u32>>>,
    /// Keys and values of the sources of KV sharing, without a cache.
    pub kv: SharedKv,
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
    pub(in crate::models) fn build(f: &mut LayerFactory<'_>, path: &str, layer: usize) -> Result<Self> {
        let mlp_path = join_path(path, MLP);
        let sandwich = f.cfg.sandwich_norms;
        // Gemma checkpoints name the pre-MLP norm `pre_feedforward_layernorm`;
        // other architectures call it `post_attention_layernorm` (trit's name).
        let pre_ffn = if sandwich { PRE_FFN_NORM } else { POST_ATTENTION_LAYERNORM };
        let own_norms = f.cfg.hyper_connections.is_none_or(|c| c.low_rank == 0);
        let ngrams = f.cfg.ngrams.as_ref().filter(|n| n.layer == layer);
        Ok(Self {
            input_layernorm: own_norms.then(|| f.norm(&join_path(path, INPUT_LAYERNORM))).transpose()?,
            mixer: match (f.cfg.layer_attention(layer), f.cfg.linear_attention, f.cfg.mla) {
                (LayerAttention::Linear, Some(cfg), _) => Mixer::Linear(DeltaRule::build(f, path, cfg)?),
                (_, _, Some(mla)) => Mixer::Mla(Mla::build(f, &join_path(path, SELF_ATTN), &mla, layer)?),
                _ => Mixer::Attention(Attention::build(f, &join_path(path, SELF_ATTN), layer)?),
            },
            post_attention_layernorm: own_norms.then(|| f.norm(&join_path(path, pre_ffn))).transpose()?,
            mlp: match f.cfg.moe {
                Some(moe) if layer >= moe.dense_layers => FeedForward::Experts(MoeMlp::build(f, &mlp_path, &moe)?),
                _ => FeedForward::Dense(Mlp::build(f, &mlp_path, f.cfg.layer_intermediate_size(layer))?),
            },
            dropout: Dropout::new(f.cfg.dropout),
            span: f.cfg.layer_attention(layer),
            post_mixer_norm: sandwich.then(|| f.norm(&join_path(path, POST_MIXER_NORM))).transpose()?,
            post_mlp_norm: sandwich.then(|| f.norm(&join_path(path, POST_FFN_NORM))).transpose()?,
            layer_scalar: f.cfg.layer_scalar.then(|| f.builder.tensor(&join_path(path, LAYER_SCALAR), &[1], Init::Ones)).transpose()?,
            per_layer_input: f.cfg.per_layer_inputs.map(|p| LayerInput::build(f, path, layer, p.width)).transpose()?,
            hyper: f
                .cfg
                .hyper_connections
                .map(|c| Ok::<_, crate::TritError>([Connection::build(f, path, ATTENTION_HC, c)?, Connection::build(f, path, MLP_HC, c)?]))
                .transpose()?,
            ngrams: ngrams.map(|n| NgramEmbeddings::build(f, &join_path(path, NGRAMS), n)).transpose()?,
            index: layer,
        })
    }

    pub(crate) fn forward(
        &self,
        x: &Tensor,
        ropes: Ropes<'_>,
        positions: &Positions<'_>,
        mut cache: Option<&mut KvCache>,
        pass: &mut Pass<'_>,
    ) -> Tensor {
        let rope = ropes.for_layer(self.span);
        let i = self.index;
        let with_ngrams = self.ngrams.as_ref().map(|n| {
            let tokens = pass.tokens.expect("the token ids of the pass");
            n.forward(x, tokens, cache.as_deref_mut().map(KvCache::ngram_state))
        });
        let x = with_ngrams.as_ref().unwrap_or(x);
        let mix = |x: &Tensor| {
            let normed = normalised(&self.input_layernorm, x);
            let attn = match (&self.mixer, cache) {
                (Mixer::Attention(a), Some(c)) => a.forward(&normed, rope, positions, c.attention_kv(i)),
                (Mixer::Attention(a), None) => a.forward(&normed, rope, positions, AttentionKv::Pass(&mut pass.kv)),
                (Mixer::Linear(l), c) => l.forward(&normed, c.map(|c| c.linear_state(i))),
                (Mixer::Mla(m), c) => m.forward(&normed, positions, c.map(|c| c.attention_cache(i)), &mut pass.link),
            };
            self.post(&self.post_mixer_norm, attn)
        };
        let feed_forward = |x: &Tensor| {
            let mlp = self.mlp.forward(&normalised(&self.post_attention_layernorm, x));
            self.post(&self.post_mlp_norm, mlp)
        };
        if let FeedForward::Experts(experts) = &self.mlp {
            experts.foresee(x.size(0) * x.size(1), || {
                let input = match &self.hyper {
                    Some([_, mlp]) => mlp.input(x),
                    None => x.clone(),
                };
                normalised(&self.post_attention_layernorm, &input)
            });
        }
        let out = match &self.hyper {
            Some([attention, mlp]) => mlp.around(&attention.around(x, mix), feed_forward),
            None => {
                let x = x.add(&mix(x));
                x.add(&feed_forward(&x))
            }
        };
        let out = match &self.per_layer_input {
            Some(input) => input.forward(&out, pass.per_layer.expect("per-layer inputs of the pass")),
            None => out,
        };
        match &self.layer_scalar {
            Some(scalar) => out.mul(scalar),
            None => out,
        }
    }
}

impl Block {
    /// What a part of the block adds to the residual stream: its `output`,
    /// normalised by `norm` if it has one, with dropout.
    fn post(&self, norm: &Option<RMSNorm>, output: Tensor) -> Tensor {
        self.dropout.forward(&normalised(norm, &output))
    }
}

/// `x` after `norm`, if there is one.
fn normalised(norm: &Option<RMSNorm>, x: &Tensor) -> Tensor {
    norm.as_ref().map_or_else(|| x.clone(), |norm| norm.forward(x))
}

impl Module for Block {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        let sandwich = self.post_mixer_norm.is_some();
        let mut children: Vec<(String, &dyn Module)> = Vec::new();
        if let Some(norm) = &self.input_layernorm {
            children.push((INPUT_LAYERNORM.into(), norm));
        }
        children.push(match &self.mixer {
            Mixer::Attention(a) => (SELF_ATTN.into(), a),
            Mixer::Linear(l) => (l.name().into(), l),
            Mixer::Mla(m) => (SELF_ATTN.into(), m),
        });
        if let Some(norm) = &self.post_attention_layernorm {
            children.push(((if sandwich { PRE_FFN_NORM } else { POST_ATTENTION_LAYERNORM }).into(), norm));
        }
        children.push((MLP.into(), &self.mlp));
        children.push((DROPOUT.into(), &self.dropout));
        if let Some(norm) = &self.post_mixer_norm {
            children.push((POST_MIXER_NORM.into(), norm as &dyn Module));
        }
        if let Some(norm) = &self.post_mlp_norm {
            children.push((POST_FFN_NORM.into(), norm as &dyn Module));
        }
        if let Some(input) = &self.per_layer_input {
            children.extend(input.children());
        }
        children.extend(self.hyper.iter().flatten().filter_map(Connection::child));
        children.extend(self.ngrams.iter().map(|n| (NGRAMS.into(), n as &dyn Module)));
        children
    }

    fn own_params(&self) -> Vec<crate::nn::Param> {
        let scalar = self.layer_scalar.iter().map(|scalar| crate::nn::Param::dense(LAYER_SCALAR, scalar));
        scalar.chain(self.hyper.iter().flatten().flat_map(Connection::params)).collect()
    }

    fn own_buffers(&self) -> Vec<(String, crate::nn::Buffer)> {
        self.hyper.iter().flatten().filter_map(Connection::buffer).collect()
    }
}

/// Run `x` through `layers` (and their caches) with what else they take in
/// `pass`, split into `streams` residual streams, which are returned,
/// recording the new positions in `cache`. The layers reuse the storage of
/// each other's activations (see [`Recycling`]).
pub(in crate::models) fn forward_blocks(
    layers: &ModuleList<Block>,
    streams: usize,
    mut x: Tensor,
    ropes: Ropes<'_>,
    positions: &Positions<'_>,
    mut cache: Option<&mut KvCache>,
    mut pass: Pass<'_>,
) -> Tensor {
    let _buffers = Recycling::enter();
    let seq = x.size(1);
    x = streams::split(x, streams);
    for layer in layers.iter() {
        x = layer.forward(&x, ropes, positions, cache.as_deref_mut(), &mut pass);
    }
    if let Some(c) = cache {
        c.advance(seq);
    }
    x
}
