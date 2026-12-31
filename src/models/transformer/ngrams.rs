//! Hashed n-gram embeddings that one layer adds to its residual streams
//! (`ple` of Qwen4).
//!
//! Every token looks up the rows `e` of a table that the hashes of the n-grams
//! ending in it lead to, and with its streams `x`:
//!
//! ```text
//! g_s   = Σ rmsnorm(key(e))_s · rmsnorm(x)_s / √H        a gate per stream s
//! y_s   = sigmoid(sign(g_s) · √max(|g_s|, 10⁻⁶)) · value(e)
//! x'    = x + y + silu(conv(rmsnorm(y)))                 a dilated depthwise convolution
//! ```
//!
//! The table outweighs the rest of the model, so its rows are read from the
//! file when they are needed. Inference only.

use std::sync::Arc;

use super::factory::LayerFactory;
use super::names::NGRAM_TABLE;
use super::streams::StreamNorm;
use super::INIT_STD;
use crate::data::Tokens;
use crate::kernels::pool;
use crate::kernels::vector::dot;
use crate::models::config::NgramConfig;
use crate::models::deltanet::{sigmoid, silu};
use crate::models::kv_cache::NgramState;
use crate::nn::names::WEIGHT;
use crate::nn::{join_path, Forward, Init, Module, Param, Projection, ProjectionKind, RowTable};
use crate::tensor::Tensor;
use crate::Result;

const KEY_PROJ: &str = "key_proj";
const VALUE_PROJ: &str = "value_proj";
const NORM_KEY: &str = "norm_key";
const NORM_QUERY: &str = "norm_query";
const NORM_CONV: &str = "norm_conv";
const CONV: &str = "conv1d.weight";

/// Least magnitude of a gate before its root.
const MIN_GATE: f32 = 1e-6;

pub(super) struct NgramEmbeddings {
    table: Arc<dyn RowTable>,
    key_proj: Box<dyn Projection>,
    value_proj: Box<dyn Projection>,
    norm_key: StreamNorm,
    norm_query: StreamNorm,
    norm_conv: StreamNorm,
    /// `[N·H, conv_kernel]`, the taps of the latest position last.
    conv: Tensor,
    cfg: NgramConfig,
    hidden: usize,
}

impl NgramEmbeddings {
    pub(super) fn build(f: &mut LayerFactory<'_>, path: &str, cfg: &NgramConfig) -> Result<Self> {
        let (hidden, width) = (f.cfg.hidden_size, f.cfg.streams() * f.cfg.hidden_size);
        let at = |name: &str| join_path(path, name);
        let mut dense = |name: &str, out: usize| f.projection(&at(name), cfg.embedding(), out, ProjectionKind::Dense, INIT_STD);
        let (key_proj, value_proj) = (dense(KEY_PROJ, width)?, dense(VALUE_PROJ, hidden)?);
        Ok(Self {
            table: f.builder.table(&join_path(&at(NGRAM_TABLE), WEIGHT), [cfg.table_rows(), cfg.width])?,
            key_proj,
            value_proj,
            norm_key: StreamNorm::build(f, &at(NORM_KEY))?,
            norm_query: StreamNorm::build(f, &at(NORM_QUERY))?,
            norm_conv: StreamNorm::build(f, &at(NORM_CONV))?,
            conv: f.builder.tensor(&at(CONV), &[width, cfg.conv_kernel], Init::Zeros)?,
            cfg: cfg.clone(),
            hidden,
        })
    }

    /// The streams `x: [B, T, N·H]` of `tokens` with the embeddings added,
    /// continuing the sequences in `state`, if given.
    pub(super) fn forward(&self, x: &Tensor, tokens: &Tokens, state: Option<&mut NgramState>) -> Tensor {
        let [batch, seq] = tokens.dims();
        let width = x.size(2);
        let mut fresh;
        let state = match state {
            Some(state) => state,
            None => {
                fresh = NgramState::new(batch, &self.cfg, width);
                &mut fresh
            }
        };
        let rows: Vec<usize> = tokens
            .ids
            .chunks_exact(seq)
            .enumerate()
            .flat_map(|(b, ids)| {
                let ids = state.extend_tokens(b, ids);
                ids.windows(self.cfg.longest()).flat_map(|ngram| rows_of(&self.cfg, ngram)).collect::<Vec<_>>()
            })
            .collect();
        let gated = self.gated(x, &self.look_up(&rows, [batch, seq]));
        let normed = self.norm_conv.forward(&gated);
        let streams = x.data();
        let mut out = vec![0.0f32; streams.len()];
        for b in 0..batch {
            let span = b * seq * width..(b + 1) * seq * width;
            let inputs = state.extend_inputs(b, &normed[span.clone()]);
            let (streams, gated) = (&streams[span.clone()], &gated[span.clone()]);
            pool::for_each_chunk(&mut out[span], self.hidden, |i, out| {
                let at = i * self.hidden;
                self.convolve(&inputs[at..], width, at % width, out);
                let sums = streams[at..].iter().zip(&gated[at..]);
                out.iter_mut().zip(sums).for_each(|(o, (&x, &y))| *o = x + y + silu(*o));
            });
        }
        state.advance(seq);
        Tensor::from_vec(out, x.shape().clone())
    }

    /// The table's `rows` for every token side by side, `[B, T, embedding]`.
    fn look_up(&self, rows: &[usize], [batch, seq]: [usize; 2]) -> Tensor {
        self.table.read_ahead(rows);
        let mut embedded = vec![0.0f32; rows.len() * self.cfg.width];
        pool::for_each_chunk(&mut embedded, self.cfg.width, |i, out| self.table.read(rows[i], out));
        Tensor::from_vec(embedded, [batch, seq, self.cfg.embedding()])
    }

    /// The value of the embeddings for each of the streams `x`, gated by how
    /// well it matches their key.
    fn gated(&self, x: &Tensor, embedded: &Tensor) -> Vec<f32> {
        let (hidden, streams) = (self.hidden, x.size(2) / self.hidden);
        let keys = self.norm_key.forward(&self.key_proj.forward(embedded).data());
        let queries = self.norm_query.forward(&x.data());
        let values = self.value_proj.forward(embedded);
        let values = values.data();
        let mut gated = vec![0.0f32; queries.len()];
        pool::for_each_chunk(&mut gated, hidden, |i, out| {
            let score = dot(&keys[i * hidden..][..hidden], &queries[i * hidden..][..hidden]) / (hidden as f32).sqrt();
            let gate = sigmoid(score.abs().max(MIN_GATE).sqrt().copysign(score));
            out.iter_mut().zip(&values[i / streams * hidden..]).for_each(|(o, &v)| *o = gate * v);
        });
        gated
    }

    /// The convolution of the channels from `channel` on into `out`; `inputs`
    /// starts with them at the first position that the outputs depend on.
    fn convolve(&self, inputs: &[f32], width: usize, channel: usize, out: &mut [f32]) {
        let taps = self.cfg.conv_kernel;
        let weights = self.conv.data();
        for tap in 0..taps {
            let inputs = &inputs[tap * self.cfg.longest() * width..][..out.len()];
            let weights = weights[channel * taps + tap..].iter().step_by(taps);
            out.iter_mut().zip(inputs).zip(weights).for_each(|((o, &x), &w)| *o += w * x);
        }
    }
}

/// The rows of the table for a token, the last of `ngram`, which holds as many
/// tokens as the longest n-gram.
fn rows_of(cfg: &NgramConfig, ngram: &[u32]) -> Vec<usize> {
    let (&token, before) = ngram.split_last().expect("n-grams have tokens");
    let mut rows = Vec::with_capacity(cfg.rows.len());
    let mut mixed = u64::from(token).wrapping_mul(cfg.multipliers[0]);
    let mut crossed = false;
    let mut first = 0;
    for ((&earlier, &multiplier), sizes) in before.iter().rev().zip(&cfg.multipliers[1..]).zip(cfg.rows.chunks_exact(cfg.heads)) {
        crossed |= earlier == cfg.boundary;
        let earlier = if crossed { cfg.boundary } else { earlier };
        mixed ^= u64::from(earlier).wrapping_mul(multiplier);
        for &size in sizes {
            rows.push((first + mixed % size) as usize);
            first += size;
        }
    }
    rows
}

impl Module for NgramEmbeddings {
    fn own_params(&self) -> Vec<Param> {
        vec![Param::dense(CONV, &self.conv)]
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            (KEY_PROJ.into(), self.key_proj.as_ref() as &dyn Module),
            (VALUE_PROJ.into(), self.value_proj.as_ref()),
            (NORM_KEY.into(), &self.norm_key),
            (NORM_QUERY.into(), &self.norm_query),
            (NORM_CONV.into(), &self.norm_conv),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngrams_end_at_a_boundary() {
        let cfg = NgramConfig {
            layer: 0,
            heads: 1,
            width: 1,
            conv_kernel: 1,
            boundary: 9,
            multipliers: vec![1, 100, 10_000],
            rows: vec![1 << 20, 1 << 20],
        };
        let hashes = |ngram: [u32; 3]| rows_of(&cfg, &ngram).iter().map(|r| r % (1 << 20)).collect::<Vec<_>>();
        assert_eq!(hashes([3, 2, 1]), [1 ^ 200, 1 ^ 200 ^ 30_000]);
        // What precedes a boundary is replaced by it, but not the token itself.
        assert_eq!(hashes([3, 9, 1]), [1 ^ 900, 1 ^ 900 ^ 90_000]);
        assert_eq!(hashes([9, 2, 9]), [9 ^ 200, 9 ^ 200 ^ 90_000]);
    }
}
