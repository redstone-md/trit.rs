//! Rotary position embedding.

use std::sync::Arc;

use rayon::prelude::*;

use crate::tensor::{Backward, Ctx, Tensor};

/// Precomputed `cos`/`sin` tables, `[max_positions, head_dim / 2]`.
pub struct RopeTables {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub half: usize,
    pub max_positions: usize,
}

impl RopeTables {
    pub fn new(head_dim: usize, max_positions: usize, theta: f32) -> Self {
        assert!(head_dim.is_multiple_of(2), "rotary embedding needs an even head dimension");
        let (freqs, gain) = crate::nn::RopeScaling::frequencies(None, head_dim, theta);
        Self::from_frequencies(&freqs, max_positions, gain)
    }

    /// Tables for explicit rotation frequencies (one per pair of dimensions),
    /// with `cos`/`sin` multiplied by `gain`.
    pub fn from_frequencies(freqs: &[f32], max_positions: usize, gain: f32) -> Self {
        let half = freqs.len();
        let len = max_positions.checked_mul(half).expect("rotary table size overflows usize");
        let (mut cos, mut sin) = (Vec::with_capacity(len), Vec::with_capacity(len));
        for pos in 0..max_positions {
            for &freq in freqs {
                let angle = pos as f32 * freq;
                cos.push(angle.cos() * gain);
                sin.push(angle.sin() * gain);
            }
        }
        Self { cos, sin, half, max_positions }
    }

    /// Rotate every `d`-wide head of a `[B, T, H, D]` buffer in place ("rotate
    /// half" convention, compatible with Llama-family checkpoints). Only the
    /// first `2 · half` dimensions rotate (partial rotary embeddings).
    pub fn rotate(&self, data: &mut [f32], seq: usize, heads: usize, d: usize, start: usize, inverse: bool) {
        assert!(2 * self.half <= d, "rotary table of {} dims for heads of {d}", 2 * self.half);
        assert!(start + seq <= self.max_positions, "position {} exceeds rotary table of {}", start + seq, self.max_positions);
        crate::kernels::pool::for_each_chunk(data, heads * d, |r, row| {
            let pos = start + r % seq;
            let (c, s) = (&self.cos[pos * self.half..(pos + 1) * self.half], &self.sin[pos * self.half..(pos + 1) * self.half]);
            for head in row.chunks_mut(d) {
                let (x1, x2) = head[..2 * self.half].split_at_mut(self.half);
                for i in 0..self.half {
                    let sn = if inverse { -s[i] } else { s[i] };
                    let (a, b) = (x1[i], x2[i]);
                    x1[i] = a * c[i] - b * sn;
                    x2[i] = b * c[i] + a * sn;
                }
            }
        });
    }

    /// [`Self::rotate`] with explicit `[t, h, w]` positions per token (rows
    /// `r` of the `[B, T, H, D]` buffer use `positions[r % T]`): frequency
    /// `i` turns by the position on axis `axes[i]` (temporal when `axes` is
    /// empty or shorter).
    pub fn rotate_grid(&self, data: &mut [f32], positions: &[[u32; 3]], heads: usize, d: usize, axes: &[u8]) {
        let seq = positions.len();
        assert!(2 * self.half <= d && seq > 0 && data.len().is_multiple_of(seq * heads * d), "rotary buffer does not match");
        let max = positions.iter().flatten().copied().max().unwrap_or(0) as usize;
        assert!(max < self.max_positions, "position {max} exceeds rotary table of {}", self.max_positions);
        data.par_chunks_mut(heads * d).enumerate().for_each(|(r, row)| {
            let pos = &positions[r % seq];
            let at = |i: usize| (pos[axes.get(i).copied().unwrap_or(0) as usize] as usize) * self.half + i;
            for head in row.chunks_mut(d) {
                let (x1, x2) = head[..2 * self.half].split_at_mut(self.half);
                for i in 0..self.half {
                    let (c, s) = (self.cos[at(i)], self.sin[at(i)]);
                    let (a, b) = (x1[i], x2[i]);
                    x1[i] = a * c - b * s;
                    x2[i] = b * c + a * s;
                }
            }
        });
    }
}

struct RopeBackward {
    tables: Arc<RopeTables>,
    seq: usize,
    heads: usize,
    head_dim: usize,
    start: usize,
}

impl Backward for RopeBackward {
    fn name(&self) -> &'static str {
        "RopeBackward"
    }

    fn backward(&self, _ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let mut g = grad.to_vec();
        self.tables.rotate(&mut g, self.seq, self.heads, self.head_dim, self.start, true);
        vec![Some(g)]
    }
}

/// Apply rotary embeddings to `x: [B, T, H, D]` for positions `start..start+T`.
pub fn rope(x: &Tensor, tables: &Arc<RopeTables>, start: usize) -> Tensor {
    assert_eq!(x.ndim(), 4, "rope expects [B, T, H, D]");
    let (seq, heads, head_dim) = (x.size(1), x.size(2), x.size(3));
    let mut out = crate::kernels::buffers::output(x.numel());
    out.copy_from_slice(&x.data());
    tables.rotate(&mut out, seq, heads, head_dim, start, false);
    let op = RopeBackward { tables: tables.clone(), seq, heads, head_dim, start };
    Tensor::from_op(out, x.shape().clone(), op, vec![x.clone()])
}
