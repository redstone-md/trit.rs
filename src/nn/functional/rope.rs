//! Rotary position embedding.

use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

use crate::tensor::{Backward, Ctx, Tensor};

/// Consecutive positions whose rotations are computed together.
const BLOCK: usize = 1024;

/// Tables of the `cos` and `sin` of every position up to `max_positions`
/// and each of the `head_dim / 2` frequencies. They are computed a block of
/// positions at a time, when one is first used: models that allow a million
/// positions take no more memory than the context in use.
pub struct RopeTables {
    freqs: Vec<f32>,
    gain: f32,
    /// The `cos`, then the `sin` of each position, for [`BLOCK`] of them.
    blocks: Vec<OnceLock<Vec<f32>>>,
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
        let blocks = (0..max_positions.div_ceil(BLOCK)).map(|_| OnceLock::new()).collect();
        Self { freqs: freqs.to_vec(), gain, blocks, half: freqs.len(), max_positions }
    }

    /// The `cos` and the `sin` of position `pos`, one per frequency.
    pub fn at(&self, pos: usize) -> (&[f32], &[f32]) {
        assert!(pos < self.max_positions, "position {pos} exceeds rotary table of {}", self.max_positions);
        let block = self.blocks[pos / BLOCK].get_or_init(|| self.block(pos / BLOCK));
        block[pos % BLOCK * 2 * self.half..][..2 * self.half].split_at(self.half)
    }

    fn block(&self, index: usize) -> Vec<f32> {
        let first = index * BLOCK;
        let positions = first..(first + BLOCK).min(self.max_positions);
        let mut out = Vec::with_capacity(positions.len() * 2 * self.half);
        for pos in positions {
            out.extend(self.freqs.iter().map(|freq| (pos as f32 * freq).cos() * self.gain));
            out.extend(self.freqs.iter().map(|freq| (pos as f32 * freq).sin() * self.gain));
        }
        out
    }

    /// Rotate every `d`-wide head of a `[B, T, H, D]` buffer in place ("rotate
    /// half" convention, compatible with Llama-family checkpoints). Only the
    /// first `2 · half` dimensions rotate (partial rotary embeddings).
    pub fn rotate(&self, data: &mut [f32], seq: usize, heads: usize, d: usize, start: usize, inverse: bool) {
        assert!(2 * self.half <= d, "rotary table of {} dims for heads of {d}", 2 * self.half);
        assert!(start + seq <= self.max_positions, "position {} exceeds rotary table of {}", start + seq, self.max_positions);
        crate::kernels::pool::for_each_chunk(data, heads * d, |r, row| {
            let (c, s) = self.at(start + r % seq);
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
            let tables = positions[r % seq].map(|pos| self.at(pos as usize));
            for head in row.chunks_mut(d) {
                let (x1, x2) = head[..2 * self.half].split_at_mut(self.half);
                for i in 0..self.half {
                    let (cos, sin) = tables[axes.get(i).copied().unwrap_or(0) as usize];
                    let (c, s) = (cos[i], sin[i]);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_are_computed_when_used() {
        let tables = RopeTables::new(4, 1 << 20, 10_000.0);
        let computed = || tables.blocks.iter().filter(|b| b.get().is_some()).count();
        assert_eq!(computed(), 0);
        for pos in [0, BLOCK - 1, BLOCK, 65_537, (1 << 20) - 1] {
            let angles = [1.0, 0.01].map(|freq| pos as f32 * freq);
            let (cos, sin) = tables.at(pos);
            assert_eq!((cos, sin), (&angles.map(f32::cos)[..], &angles.map(f32::sin)[..]), "position {pos}");
        }
        assert_eq!(computed(), 4);
        // The last block may be shorter.
        assert_eq!(RopeTables::new(4, BLOCK + 3, 10_000.0).at(BLOCK + 2).0.len(), 2);
    }
}
