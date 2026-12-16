//! Feed-forward networks of a block: dense SwiGLU or mixture of experts.

use super::factory::LayerFactory;
use super::names::*;
use crate::models::config::ActivationKind;
use crate::models::moe::MoeMlp;
use crate::nn::join_path;
use crate::nn::{project_all, Forward, Module, Projection};
use crate::tensor::Tensor;
use crate::Result;

/// SwiGLU feed-forward network: `down(silu(gate(x)) · up(x))`, optionally
/// with clamped gate and up projections.
pub struct Mlp {
    gate_proj: Box<dyn Projection>,
    up_proj: Box<dyn Projection>,
    down_proj: Box<dyn Projection>,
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
            clamp: f.cfg.mlp_clamp,
            activation: f.cfg.activation,
        })
    }

    /// The gated product `act(gate) · up` (after clamping) as raw values.
    /// [`Self::activate`] with the model's activation kind.
    pub(crate) fn activate_as(kind: ActivationKind, clamp: Option<f32>, gate: f32, up: f32) -> f32 {
        let (gate, up) = match clamp {
            Some(c) => (gate.min(c), up.clamp(-c, c)),
            None => (gate, up),
        };
        kind.apply(gate, up)
    }

    /// The three projections, if all of them are packed with the same input quantisation.
    pub(crate) fn packed(&self) -> Option<[(&std::sync::Arc<crate::quant::PackedTernary>, crate::quant::ActQuant); 3]> {
        let [g, u, d] = [&self.gate_proj, &self.up_proj, &self.down_proj].map(|p| p.packed_int8());
        let [g, u, d] = [g?, u?, d?];
        (g.1 == u.1 && u.1 == d.1).then_some([g, u, d])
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
        vec![
            (GATE_PROJ.into(), self.gate_proj.as_ref() as &dyn Module),
            (UP_PROJ.into(), self.up_proj.as_ref() as &dyn Module),
            (DOWN_PROJ.into(), self.down_proj.as_ref() as &dyn Module),
        ]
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
        self.down_proj.forward(&gated(self.activation, &gate, &up))
    }
}

/// The gated product `act(gate) · up`, elementwise.
pub(super) fn gated(activation: ActivationKind, gate: &Tensor, up: &Tensor) -> Tensor {
    match activation {
        ActivationKind::Silu => gate.silu().mul(up),
        ActivationKind::Gelu => gate.gelu().mul(up),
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
