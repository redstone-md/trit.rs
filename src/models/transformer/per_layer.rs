//! Per-layer inputs of Gemma 4 E2B/E4B ("per-layer embeddings").
//!
//! Every token gets one small vector per decoder layer: the average of its
//! row in a second embedding table (token identity) and a normalised
//! projection of its input embedding (context), as `get_per_layer_inputs`
//! and `project_per_layer_inputs` of `modeling_gemma4.py` compute them
//! ([`PerLayerEmbeddings`]). Every layer gates its vector with the residual
//! stream and adds the projected, normalised product back ([`LayerInput`]).

use std::f32::consts::FRAC_1_SQRT_2;

use super::factory::LayerFactory;
use super::mlp::gated;
use super::names::*;
use super::INIT_STD;
use crate::data::Tokens;
use crate::models::config::{ActivationKind, PerLayerInputs};
use crate::nn::join_path;
use crate::nn::names::WEIGHT;
use crate::nn::{Embedding, Forward, Init, Module, Projection, RMSNorm};
use crate::tensor::Tensor;
use crate::Result;

/// The model-level part: computes the per-layer inputs of every token.
pub struct PerLayerEmbeddings {
    embed: Embedding,
    projection: Box<dyn Projection>,
    norm: RMSNorm,
    layers: usize,
    width: usize,
}

impl PerLayerEmbeddings {
    pub(super) fn build(f: &mut LayerFactory<'_>, inputs: PerLayerInputs) -> Result<Self> {
        let (h, layers) = (f.cfg.hidden_size, f.cfg.num_layers);
        let all = layers * inputs.width;
        let init = Init::Normal { mean: 0.0, std: INIT_STD };
        let table = f.builder.matrix(&join_path(EMBED_TOKENS_PER_LAYER, WEIGHT), [inputs.vocab_size, all], init)?;
        Ok(Self {
            embed: Embedding::from_matrix(table),
            projection: f.block_projection(PER_LAYER_MODEL_PROJECTION, h, all, false)?,
            norm: f.norm_of(PER_LAYER_PROJECTION_NORM, inputs.width)?,
            layers,
            width: inputs.width,
        })
    }

    /// Per-layer inputs `[B, T, layers, width]` of `tokens`, whose scaled
    /// input embeddings are `x: [B, T, H]`.
    pub fn forward(&self, tokens: &Tokens, x: &Tensor) -> Tensor {
        let shape = [tokens.batch, tokens.seq, self.layers, self.width];
        let identity = self.embed.forward_ids(&tokens.ids, &tokens.dims()).mul_scalar((self.width as f32).sqrt());
        let context = self.projection.forward(x).mul_scalar(1.0 / (x.size(2) as f32).sqrt());
        let context = self.norm.forward(&context.reshape(shape));
        context.add(&identity.reshape(shape)).mul_scalar(FRAC_1_SQRT_2)
    }
}

/// Its parameters sit at the top level of the model (no module of their own).
impl Module for PerLayerEmbeddings {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            (EMBED_TOKENS_PER_LAYER.into(), &self.embed as &dyn Module),
            (PER_LAYER_MODEL_PROJECTION.into(), self.projection.as_ref() as &dyn Module),
            (PER_LAYER_PROJECTION_NORM.into(), &self.norm as &dyn Module),
        ]
    }
}

/// The part of one decoder layer: adds the layer's per-layer input.
pub struct LayerInput {
    gate: Box<dyn Projection>,
    projection: Box<dyn Projection>,
    norm: RMSNorm,
    activation: ActivationKind,
    /// Index of the layer's slice of the per-layer inputs.
    layer: usize,
}

impl LayerInput {
    pub(super) fn build(f: &mut LayerFactory<'_>, path: &str, layer: usize, width: usize) -> Result<Self> {
        let h = f.cfg.hidden_size;
        Ok(Self {
            gate: f.block_projection(&join_path(path, PER_LAYER_INPUT_GATE), h, width, false)?,
            projection: f.block_projection(&join_path(path, PER_LAYER_PROJECTION), width, h, true)?,
            norm: f.norm(&join_path(path, POST_PER_LAYER_INPUT_NORM))?,
            activation: f.cfg.activation,
            layer,
        })
    }

    /// `x + norm(projection(act(gate(x)) · input))` for the layer's `input`
    /// among the per-layer inputs `[B, T, layers, width]`.
    pub fn forward(&self, x: &Tensor, inputs: &Tensor) -> Tensor {
        let d = inputs.dims();
        let input = inputs.narrow(2, self.layer, 1).reshape([d[0], d[1], d[3]]);
        let product = gated(self.activation, &self.gate.forward(x), &input);
        x.add(&self.norm.forward(&self.projection.forward(&product)))
    }
}

/// Its parameters sit directly in the block.
impl Module for LayerInput {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            (PER_LAYER_INPUT_GATE.into(), self.gate.as_ref() as &dyn Module),
            (PER_LAYER_PROJECTION.into(), self.projection.as_ref() as &dyn Module),
            (POST_PER_LAYER_INPUT_NORM.into(), &self.norm as &dyn Module),
        ]
    }
}
