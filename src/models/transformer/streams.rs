//! Hidden states of several residual streams, kept side by side in tensors
//! `[B, T, N·H]`: how they start, how the attention and the MLP of a layer
//! connect to them, and how they end. Inference only.

use super::factory::LayerFactory;
use super::gated_residual::GatedResidual;
use super::hyper::HyperConnection;
use super::names::{HC_OUT, NORM};
use crate::kernels::pool;
use crate::kernels::vector::{axpy, dot};
use crate::models::config::HyperConnectionConfig;
use crate::nn::names::WEIGHT;
use crate::nn::{join_path, Buffer, Forward, Init, Module, Param, RMSNorm};
use crate::tensor::Tensor;
use crate::Result;

/// The connection of one attention or MLP to the streams.
pub(super) enum Connection {
    /// To a mix of the streams (GLM-5.3-Flash).
    Mixing(HyperConnection),
    /// To the streams as they are (Qwen4).
    Gated(GatedResidual),
}

impl Connection {
    /// The connection `name` of the block at `path`.
    pub(super) fn build(f: &mut LayerFactory<'_>, path: &str, name: &'static str, cfg: HyperConnectionConfig) -> Result<Self> {
        Ok(match cfg.low_rank {
            0 => Self::Mixing(HyperConnection::build(f, path, name, cfg)?),
            _ => Self::Gated(GatedResidual::build(f, path, name, cfg, true)?),
        })
    }

    /// What the attention or MLP takes `[B, T, H]` from the streams `x`.
    pub(super) fn input(&self, x: &Tensor) -> Tensor {
        match self {
            Self::Mixing(c) => c.input(x).0,
            Self::Gated(c) => c.input(x),
        }
    }

    /// The streams after `block`, which maps `[B, T, H]` to `[B, T, H]`.
    pub(super) fn around(&self, x: &Tensor, block: impl FnOnce(&Tensor) -> Tensor) -> Tensor {
        match self {
            Self::Mixing(c) => c.around(x, block),
            Self::Gated(c) => c.around(x, block),
        }
    }

    /// The parameters that sit directly in the block.
    pub(super) fn params(&self) -> Vec<Param> {
        match self {
            Self::Mixing(c) => c.params().collect(),
            Self::Gated(_) => Vec::new(),
        }
    }

    pub(super) fn buffer(&self) -> Option<(String, Buffer)> {
        match self {
            Self::Mixing(c) => c.buffer(),
            Self::Gated(_) => None,
        }
    }

    /// The module of the block with the other parameters.
    pub(super) fn child(&self) -> Option<(String, &dyn Module)> {
        match self {
            Self::Mixing(_) => None,
            Self::Gated(c) => Some((c.name().into(), c)),
        }
    }
}

/// What turns the streams after the last layer into what the output head takes.
pub(in crate::models) enum Readout {
    /// Their mean, normalised: the final hidden states.
    Mean { norm: RMSNorm, streams: usize },
    /// A gated sum of them, normalised one by one (Qwen4). The final hidden
    /// states are the streams themselves, which the prediction head reads.
    Gated(GatedResidual),
}

impl Readout {
    /// The one of the model or prediction head at `path`.
    pub(in crate::models) fn build(f: &mut LayerFactory<'_>, path: &str) -> Result<Self> {
        Ok(match f.cfg.hyper_connections {
            Some(c) if c.low_rank > 0 => Self::Gated(GatedResidual::build(f, path, HC_OUT, c, false)?),
            _ => Self::Mean { norm: f.norm(&join_path(path, NORM))?, streams: f.cfg.streams() },
        })
    }

    /// The final hidden states for the streams `x` after the last layer.
    pub(in crate::models) fn states(&self, x: Tensor) -> Tensor {
        match self {
            Self::Mean { norm, streams } => norm.forward(&mean(x, *streams)),
            Self::Gated(_) => x,
        }
    }

    /// What the output head takes `[B, T, H]` for the final hidden states `states`.
    pub(in crate::models) fn outputs(&self, states: &Tensor) -> Tensor {
        match self {
            Self::Mean { .. } => states.clone(),
            Self::Gated(c) => c.input(states),
        }
    }

    pub(in crate::models) fn child(&self) -> (String, &dyn Module) {
        match self {
            Self::Mean { norm, .. } => (NORM.into(), norm),
            Self::Gated(c) => (c.name().into(), c),
        }
    }
}

/// RMS norm of every stream on its own, with a weight per channel of each.
pub(super) struct StreamNorm {
    /// `[N·H]`.
    weight: Tensor,
    streams: usize,
    eps: f32,
}

impl StreamNorm {
    pub(super) fn build(f: &mut LayerFactory<'_>, path: &str) -> Result<Self> {
        let streams = f.cfg.streams();
        let weight = f.builder.tensor(&join_path(path, WEIGHT), &[streams * f.cfg.hidden_size], Init::Ones)?;
        Ok(Self { weight, streams, eps: f.cfg.norm_eps })
    }

    /// The normalised streams `[…, N·H]` of `x`, one after the other.
    pub(super) fn forward(&self, x: &[f32]) -> Vec<f32> {
        let weight = self.weight.data();
        let hidden = weight.len() / self.streams;
        let mut out = vec![0.0f32; x.len()];
        pool::for_each_chunk(&mut out, hidden, |i, out| {
            let (x, w) = (&x[i * hidden..][..hidden], &weight[i % self.streams * hidden..][..hidden]);
            let inv = 1.0 / (dot(x, x) / hidden as f32 + self.eps).sqrt();
            out.iter_mut().zip(x).zip(w).for_each(|((o, &x), &w)| *o = x * inv * w);
        });
        out
    }
}

impl Module for StreamNorm {
    fn own_params(&self) -> Vec<Param> {
        vec![Param::dense(WEIGHT, &self.weight)]
    }
}

/// `n` equal streams of the hidden states `[B, T, H]`.
pub(in crate::models) fn split(x: Tensor, n: usize) -> Tensor {
    if n == 1 {
        return x;
    }
    let (batch, seq, hidden) = (x.size(0), x.size(1), x.size(2));
    let streams: Vec<f32> = x.to_vec().chunks_exact(hidden.max(1)).flat_map(|row| row.repeat(n)).collect();
    Tensor::from_vec(streams, [batch, seq, n * hidden])
}

/// The mean of the `n` streams `[B, T, n·H]`.
fn mean(x: Tensor, n: usize) -> Tensor {
    if n == 1 {
        return x;
    }
    let (batch, seq, hidden) = (x.size(0), x.size(1), x.size(2) / n);
    let mut out = vec![0.0f32; batch * seq * hidden];
    let streams = x.to_vec();
    for (out, row) in out.chunks_exact_mut(hidden.max(1)).zip(streams.chunks_exact(n * hidden.max(1))) {
        row.chunks_exact(hidden).for_each(|s| axpy(1.0 / n as f32, s, out));
    }
    Tensor::from_vec(out, [batch, seq, hidden])
}
