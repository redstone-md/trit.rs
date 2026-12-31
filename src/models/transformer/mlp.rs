//! Feed-forward networks of a block: dense SwiGLU or mixture of experts.

use super::factory::LayerFactory;
use super::names::*;
use crate::models::config::ActivationKind;
use crate::models::moe::MoeMlp;
use crate::nn::join_path;
use crate::nn::{project_all, Forward, Module, Projection, RMSNorm};
use crate::tensor::Tensor;
use crate::Result;

/// Gated feed-forward network: `down(act(gate(x)) · up(x))`, optionally with
/// clamped gate and up projections and a norm of the product.
pub struct Mlp {
    gate_proj: Box<dyn Projection>,
    up_proj: Box<dyn Projection>,
    down_proj: Box<dyn Projection>,
    /// RMSNorm of the gated product before `down_proj` (BitNet b1.58).
    sub_norm: Option<RMSNorm>,
    clamp: Option<f32>,
    activation: ActivationKind,
}

impl Mlp {
    pub(in crate::models) fn build(f: &mut LayerFactory<'_>, path: &str, intermediate: usize) -> Result<Self> {
        let h = f.cfg.hidden_size;
        Ok(Self {
            gate_proj: f.block_projection(&join_path(path, GATE_PROJ), h, intermediate, false)?,
            up_proj: f.block_projection(&join_path(path, UP_PROJ), h, intermediate, false)?,
            down_proj: f.block_projection(&join_path(path, DOWN_PROJ), intermediate, h, true)?,
            sub_norm: f.cfg.sub_norms.then(|| f.norm_of(&join_path(path, FFN_SUB_NORM), intermediate)).transpose()?,
            clamp: f.cfg.mlp_clamp,
            activation: f.cfg.activation,
        })
    }

    /// The gated product `act(gate) · up` of one pair of raw values for the
    /// activation `kind`, after clamping by `clamp`.
    pub(crate) fn activate_as(kind: ActivationKind, clamp: Option<f32>, gate: f32, up: f32) -> f32 {
        let (gate, up) = match clamp {
            Some(c) => (gate.min(c), up.clamp(-c, c)),
            None => (gate, up),
        };
        kind.apply(gate, up)
    }

    /// The three projections, if all of them are packed with the same input
    /// quantisation and nothing but the activation lies between them.
    pub(crate) fn packed(&self) -> Option<[(&std::sync::Arc<crate::quant::PackedTernary>, crate::quant::ActQuant); 3]> {
        if self.sub_norm.is_some() {
            return None;
        }
        let [g, u, d] = [&self.gate_proj, &self.up_proj, &self.down_proj].map(|p| p.packed_int8());
        let [g, u, d] = [g?, u?, d?];
        (g.1 == u.1 && u.1 == d.1).then_some([g, u, d])
    }

    /// The three projections, if all of them have weights in a codebook
    /// encoding and nothing but the activation lies between them.
    pub(crate) fn codebooks(&self) -> Option<[&std::sync::Arc<crate::quant::CodebookMatrix>; 3]> {
        let [g, u, d] = [&self.gate_proj, &self.up_proj, &self.down_proj].map(|p| p.codebook());
        self.sub_norm.is_none().then_some([g?, u?, d?])
    }

    pub(crate) fn clamp(&self) -> Option<f32> {
        self.clamp
    }

    pub(crate) fn activation(&self) -> ActivationKind {
        self.activation
    }
}

impl Module for Mlp {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        let mut children = vec![
            (GATE_PROJ.into(), self.gate_proj.as_ref() as &dyn Module),
            (UP_PROJ.into(), self.up_proj.as_ref() as &dyn Module),
            (DOWN_PROJ.into(), self.down_proj.as_ref() as &dyn Module),
        ];
        children.extend(self.sub_norm.iter().map(|n| (FFN_SUB_NORM.into(), n as &dyn Module)));
        children
    }
}

impl Forward for Mlp {
    fn forward(&self, x: &Tensor) -> Tensor {
        let [gate, up] = project_all(x, [&*self.gate_proj, &*self.up_proj]);
        let gate = match self.clamp {
            Some(c) => gate.clamp(f32::NEG_INFINITY, c),
            None => gate,
        };
        let up = match self.clamp {
            Some(c) => up.clamp(-c, c),
            None => up,
        };
        let hidden = gated(self.activation, &gate, &up);
        self.down_proj.forward(&match &self.sub_norm {
            Some(norm) => norm.forward(&hidden),
            None => hidden,
        })
    }
}

/// The gated product `act(gate) · up`, elementwise.
pub(super) fn gated(activation: ActivationKind, gate: &Tensor, up: &Tensor) -> Tensor {
    match activation {
        ActivationKind::Silu => gate.silu().mul(up),
        ActivationKind::Gelu => gate.gelu().mul(up),
        ActivationKind::Relu2 => gate.relu().square().mul(up),
    }
}

/// Feed-forward part of a block.
pub enum FeedForward {
    Dense(Mlp),
    Experts(MoeMlp),
}

impl Module for FeedForward {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        match self {
            Self::Dense(m) => m.children(),
            Self::Experts(m) => m.children(),
        }
    }

    fn own_params(&self) -> Vec<crate::nn::Param> {
        match self {
            Self::Dense(m) => m.own_params(),
            Self::Experts(m) => m.own_params(),
        }
    }
}

impl Forward for FeedForward {
    fn forward(&self, x: &Tensor) -> Tensor {
        match self {
            Self::Dense(m) => m.forward(x),
            Self::Experts(m) => m.forward(x),
        }
    }
}
