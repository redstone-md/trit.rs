//! Portable reference implementations of the `Planar2` tile kernels.

use super::{Partial, ScaledToken};
use crate::quant::{PLANAR_BLOCK, PLANAR_BLOCK_BYTES};

/// `Σ code · x` of one block (`bytes`: 32 packed bytes) for every token.
fn block_scalar<const T: usize>(bytes: &[u8], x: [&[i8]; T]) -> [i32; T] {
    let mut acc = [0i32; T];
    for (j, &b) in bytes.iter().enumerate() {
        for g in 0..4 {
            let code = ((b >> (2 * g)) & 0b11) as i32;
            for (a, x) in acc.iter_mut().zip(&x) {
                *a += code * x[g * PLANAR_BLOCK_BYTES + j] as i32;
            }
        }
    }
    acc
}

/// Activations of block `blk` of every token.
fn block_of<'a, const T: usize>(x: impl Fn(usize) -> &'a [i8], blk: usize) -> [&'a [i8]; T] {
    std::array::from_fn(|t| &x(t)[blk * PLANAR_BLOCK..(blk + 1) * PLANAR_BLOCK])
}

pub(super) fn sums_scalar<const T: usize>(row: &[u8], x: &[&[i8]; T]) -> [i32; T] {
    let mut acc = [0i32; T];
    for (blk, bytes) in row.as_chunks::<PLANAR_BLOCK_BYTES>().0.iter().enumerate() {
        for (a, s) in acc.iter_mut().zip(block_scalar::<T>(bytes, block_of(|t| x[t], blk))) {
            *a += s;
        }
    }
    acc
}

pub(super) fn scaled_scalar<const T: usize>(row: &[u8], w_scales: &[f32], x: &[ScaledToken; T], acc: &mut [Partial; T]) {
    for (blk, bytes) in row.as_chunks::<PLANAR_BLOCK_BYTES>().0.iter().enumerate() {
        let sums = block_scalar::<T>(bytes, block_of(|t| x[t].x, blk));
        for ((y, s), x) in acc.iter_mut().zip(sums).zip(x) {
            y[0] += w_scales[blk] * x.scales[blk] * s as f32 - w_scales[blk] * x.offsets[blk];
        }
    }
}
