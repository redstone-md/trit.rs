//! Gated residual streams (Qwen4).
//!
//! Every attention and MLP reads the mean of a token's `N` streams, each
//! normalised and multiplied by gates of its own channels, and adds its
//! output to every stream with a weight:
//!
//! ```text
//! n         = rmsnorm of every stream
//! input     = mean over s of sigmoid(up(silu(down(n) / N)))[s] · n[s]
//! stream'ₛ  = streamₛ + 2 · sigmoid(inject(n) / N)[s] · block(input)
//! ```
//!
//! These norms are the only ones of the layer. After the last layer, `input`
//! alone makes the final hidden states. Inference only.

use super::factory::LayerFactory;
use super::streams::StreamNorm;
use super::INIT_STD;
use crate::kernels::pool;
use crate::kernels::vector::axpy;
use crate::models::config::HyperConnectionConfig;
use crate::models::deltanet::{sigmoid, silu};
use crate::nn::{join_path, Forward, Module, Projection, ProjectionKind};
use crate::tensor::{will_record, Tensor};
use crate::Result;

const STREAMS_NORM: &str = "norm";
/// Projection of a token's streams to the low rank, and in the layers also
/// to the weights of the output: both read the same input.
const DOWN: &str = "down";
const DOWN_INJECT: &str = "down_inject";
const UP: &str = "up";

/// Gates a parallel task computes.
const GATES: usize = 512;

/// The gated residual around one attention or MLP, or after the last layer.
pub(in crate::models) struct GatedResidual {
    name: &'static str,
    norm: StreamNorm,
    down: Box<dyn Projection>,
    up: Box<dyn Projection>,
    /// `down` also gives the weights of the output.
    inject: bool,
    cfg: HyperConnectionConfig,
}

impl GatedResidual {
    /// The one called `name` at `path`, with the weights of an output to add
    /// if `inject`.
    pub(super) fn build(
        f: &mut LayerFactory<'_>,
        path: &str,
        name: &'static str,
        cfg: HyperConnectionConfig,
        inject: bool,
    ) -> Result<Self> {
        let path = join_path(path, name);
        let width = cfg.streams * f.cfg.hidden_size;
        let mut dense =
            |name: &str, inp: usize, out: usize| f.projection(&join_path(&path, name), inp, out, ProjectionKind::Dense, INIT_STD);
        let down = match inject {
            true => dense(DOWN_INJECT, width, cfg.low_rank + cfg.streams)?,
            false => dense(DOWN, width, cfg.low_rank)?,
        };
        let up = dense(UP, cfg.low_rank, width)?;
        Ok(Self { name, norm: StreamNorm::build(f, &join_path(&path, STREAMS_NORM))?, down, up, inject, cfg })
    }

    pub(super) fn name(&self) -> &'static str {
        self.name
    }

    /// The gated mean `[B, T, H]` of the streams `x`, `[B, T, N·H]`.
    pub(super) fn input(&self, x: &Tensor) -> Tensor {
        self.read(x).0
    }

    /// [`Self::input`], and the weights `[tokens, N]` of the output.
    fn read(&self, x: &Tensor) -> (Tensor, Vec<f32>) {
        assert!(!will_record([x]), "residual streams support inference only");
        let (batch, seq, width) = (x.size(0), x.size(1), x.size(2));
        let (n, rank, hidden) = (self.cfg.streams, self.cfg.low_rank, width / self.cfg.streams);
        let normed = Tensor::from_vec(self.norm.forward(&x.data()), [batch, seq, width]);
        let projected = self.down.forward(&normed).to_vec();
        let rows = || projected.chunks_exact(rank + if self.inject { n } else { 0 });
        let low: Vec<f32> = rows().flat_map(|row| &row[..rank]).map(|&x| silu(x / n as f32)).collect();
        let weights = rows().flat_map(|row| &row[rank..]).map(|&x| 2.0 * sigmoid(x / n as f32)).collect();
        let mut gated = self.up.forward(&Tensor::from_vec(low, [batch, seq, rank])).to_vec();
        let normed = normed.data();
        pool::for_each_chunk(&mut gated, GATES, |i, gates| {
            gates.iter_mut().zip(&normed[i * GATES..]).for_each(|(g, &x)| *g = sigmoid(*g) * x);
        });
        let mut input = vec![0.0f32; batch * seq * hidden];
        pool::for_each_chunk(&mut input, hidden, |t, input| {
            gated[t * width..][..width].chunks_exact(hidden).for_each(|s| axpy(1.0 / n as f32, s, input));
        });
        (Tensor::from_vec(input, [batch, seq, hidden]), weights)
    }

    /// The streams `[B, T, N·H]` after `block`, which maps `[B, T, H]` to `[B, T, H]`.
    pub(super) fn around(&self, x: &Tensor, block: impl FnOnce(&Tensor) -> Tensor) -> Tensor {
        let (n, hidden) = (self.cfg.streams, x.size(2) / self.cfg.streams);
        let (input, weights) = self.read(x);
        let output = block(&input);
        let (streams, output) = (x.data(), output.data());
        let mut next = vec![0.0f32; streams.len()];
        pool::for_each_chunk(&mut next, hidden, |i, next| {
            let (stream, output) = (&streams[i * hidden..][..hidden], &output[i / n * hidden..][..hidden]);
            next.iter_mut().zip(stream).zip(output).for_each(|((o, &x), &y)| *o = x + weights[i] * y);
        });
        Tensor::from_vec(next, x.shape().clone())
    }
}

impl Module for GatedResidual {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            (STREAMS_NORM.into(), &self.norm as &dyn Module),
            ((if self.inject { DOWN_INJECT } else { DOWN }).into(), self.down.as_ref()),
            (UP.into(), self.up.as_ref()),
        ]
    }
}
