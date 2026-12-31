//! Manifold-constrained hyper-connections (mHC, GLM-5.3-Flash).
//!
//! The hidden states are `N` residual streams, kept side by side in tensors
//! `[B, T, N·H]`. Around every attention and MLP, gates predicted from all of
//! a token's streams (RMS-normalised together) take the place of the residual
//! addition:
//!
//! ```text
//! input     = Σₛ pre[s] · streams[s]               pre  = sigmoid(…) + ε
//! streams'  = post · block(input) + mixᵀ · streams  post = 2 · sigmoid(…)
//! ```
//!
//! `mix` is a softmax over the target streams, brought close to a doubly
//! stochastic matrix by Sinkhorn normalisation. The stack starts from equal
//! streams and ends in their mean. Inference only.

use rayon::prelude::*;

use super::factory::LayerFactory;
use crate::kernels::vector::{axpy, dot};
use crate::models::config::HyperConnectionConfig;
use crate::nn::{Init, Param};
use crate::tensor::{will_record, Tensor};
use crate::Result;

/// Checkpoint names of the connections around the attention and the MLP,
/// each a prefix of [`PARTS`].
pub const ATTENTION_HC: &str = "hc_attn";
pub const MLP_HC: &str = "hc_ffn";
const PARTS: [&str; 3] = ["fn", "base", "scale"];

/// The hyper-connection around one attention or MLP.
pub(super) struct HyperConnection {
    name: &'static str,
    /// Projection of a token's streams to its gates, `[gates, N·H]`.
    projection: Tensor,
    /// Biases of the gates, `[gates]`.
    base: Tensor,
    /// Scales of the projected `pre`, `post` and `mix`.
    scale: Tensor,
    norm_eps: f32,
    cfg: HyperConnectionConfig,
}

impl HyperConnection {
    /// The connection `name` of the block at `path`.
    pub(super) fn build(f: &mut LayerFactory<'_>, path: &str, name: &'static str, cfg: HyperConnectionConfig) -> Result<Self> {
        let (gates, width) = (cfg.gates(), cfg.streams * f.cfg.hidden_size);
        let [projection, base, scale] = PARTS.map(|part| format!("{path}.{name}_{part}"));
        Ok(Self {
            name,
            projection: f.builder.tensor(&projection, &[gates, width], Init::Zeros)?,
            base: f.builder.tensor(&base, &[gates], Init::Zeros)?,
            scale: f.builder.tensor(&scale, &[3], Init::Ones)?,
            norm_eps: f.cfg.norm_eps,
            cfg,
        })
    }

    pub(super) fn params(&self) -> [Param; 3] {
        let [projection, base, scale] = PARTS.map(|part| format!("{}_{part}", self.name));
        [Param::dense(&projection, &self.projection), Param::dense(&base, &self.base), Param::dense(&scale, &self.scale)]
    }

    /// The streams `[B, T, N·H]` after `block`, which maps `[B, T, H]` to `[B, T, H]`.
    pub(super) fn around(&self, x: &Tensor, block: impl FnOnce(&Tensor) -> Tensor) -> Tensor {
        assert!(!will_record([x]), "hyper-connections support inference only");
        let (batch, seq, width) = (x.size(0), x.size(1), x.size(2));
        let (n, hidden) = (self.cfg.streams, width / self.cfg.streams);
        let streams = x.to_vec();
        let mut gates = vec![0.0f32; batch * seq * self.cfg.gates()];
        let mut input = vec![0.0f32; batch * seq * hidden];
        {
            let weights = [&self.projection, &self.base, &self.scale].map(Tensor::data);
            let [projection, base, scale] = [&weights[0][..], &weights[1][..], &weights[2][..]];
            let rows = gates.par_chunks_mut(self.cfg.gates()).zip(input.par_chunks_mut(hidden)).zip(streams.par_chunks(width));
            rows.for_each(|((gates, input), streams)| {
                self.gates(projection, base, scale, streams, gates);
                streams.chunks_exact(hidden).zip(&gates[..n]).for_each(|(s, &g)| axpy(g, s, input));
            });
        }
        let output = block(&Tensor::from_vec(input, [batch, seq, hidden])).to_vec();
        let mut next = vec![0.0f32; streams.len()];
        let rows = next
            .par_chunks_mut(width)
            .zip(streams.par_chunks(width))
            .zip(output.par_chunks(hidden))
            .zip(gates.par_chunks(self.cfg.gates()));
        rows.for_each(|(((next, streams), output), gates)| {
            let (post, mix) = gates[n..].split_at(n);
            for (to, next) in next.chunks_exact_mut(hidden).enumerate() {
                axpy(post[to], output, next);
                streams.chunks_exact(hidden).enumerate().for_each(|(from, s)| axpy(mix[from * n + to], s, next));
            }
        });
        Tensor::from_vec(next, [batch, seq, width])
    }

    /// `pre`, `post` and `mix` (`[from, to]`) of one token.
    fn gates(&self, projection: &[f32], base: &[f32], scale: &[f32], streams: &[f32], out: &mut [f32]) {
        let (n, eps) = (self.cfg.streams, self.cfg.epsilon);
        let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
        let inv = 1.0 / (dot(streams, streams) / streams.len() as f32 + self.norm_eps).sqrt();
        for (i, ((out, row), &base)) in out.iter_mut().zip(projection.chunks_exact(streams.len())).zip(base).enumerate() {
            let x = dot(row, streams) * inv * scale[(i / n).min(2)] + base;
            *out = match i / n {
                0 => sigmoid(x) + eps,
                1 => 2.0 * sigmoid(x),
                _ => x,
            };
        }
        let mix = &mut out[2 * n..];
        for row in mix.chunks_exact_mut(n) {
            let max = row.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
            row.iter_mut().for_each(|x| *x = (*x - max).exp());
            let sum: f32 = row.iter().sum();
            row.iter_mut().for_each(|x| *x = *x / sum + eps);
        }
        self.sinkhorn(mix);
    }

    /// Normalise the columns of `mix`, then its rows and columns in turn.
    fn sinkhorn(&self, mix: &mut [f32]) {
        let (n, eps) = (self.cfg.streams, self.cfg.epsilon);
        for round in 0..self.cfg.sinkhorn_iterations {
            if round > 0 {
                for row in mix.chunks_exact_mut(n) {
                    let sum = row.iter().sum::<f32>() + eps;
                    row.iter_mut().for_each(|x| *x /= sum);
                }
            }
            for to in 0..n {
                let sum = (0..n).map(|from| mix[from * n + to]).sum::<f32>() + eps;
                (0..n).for_each(|from| mix[from * n + to] /= sum);
            }
        }
    }
}

/// `n` equal streams of the hidden states `[B, T, H]`.
pub(super) fn split(x: Tensor, n: usize) -> Tensor {
    if n == 1 {
        return x;
    }
    let (batch, seq, hidden) = (x.size(0), x.size(1), x.size(2));
    let streams: Vec<f32> = x.to_vec().chunks_exact(hidden.max(1)).flat_map(|row| row.repeat(n)).collect();
    Tensor::from_vec(streams, [batch, seq, n * hidden])
}

/// The mean of the `n` streams `[B, T, n·H]`.
pub(super) fn merge(x: Tensor, n: usize) -> Tensor {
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
