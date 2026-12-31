//! Quantisation to `q3_K`, for weights that are to take less memory than
//! they are stored in.

use rayon::prelude::*;

use super::{Codebook, CodebookMatrix, CODEBOOK_BLOCK, FACTOR_GROUP};
use crate::dtype::Half;
use crate::quant::{alloc_len, matrix_len};
use crate::storage::ByteStorage;

/// The levels of `q3_K`.
const LEVELS: (f32, f32) = (-4.0, 3.0);
/// The factors of `q3_K`.
const FACTORS: (f32, f32) = (-32.0, 31.0);
/// Scales tried for every [`FACTOR_GROUP`] weights, to either side of the one
/// that gives the largest weight the outermost level.
const TRIED: i32 = 9;

impl CodebookMatrix {
    /// Quantise rows produced by `row(r, out)` to `q3_K`.
    ///
    /// # Panics
    /// If `cols` is no multiple of [`CODEBOOK_BLOCK`].
    pub fn quantize_q3(rows: usize, cols: usize, row: impl Fn(usize, &mut [f32]) + Sync) -> Self {
        assert!(cols > 0 && cols.is_multiple_of(CODEBOOK_BLOCK), "{cols} columns are not whole superblocks");
        let codebook = Codebook::Q3K;
        let row_bytes = cols / CODEBOOK_BLOCK * codebook.block_bytes();
        let mut data = vec![0u8; alloc_len(matrix_len("codebook", (rows, cols), Some(row_bytes), "bytes"))];
        data.par_chunks_mut(row_bytes).enumerate().for_each_init(
            || vec![0.0f32; cols],
            |values, (r, out)| {
                row(r, values);
                let blocks = values.as_chunks().0.iter().zip(out.chunks_exact_mut(codebook.block_bytes()));
                blocks.for_each(|(values, out)| encode_q3(values, out));
            },
        );
        Self { data: ByteStorage::owned(data), codebook, rows, cols }
    }
}

/// The inverse of `linear::decode_q3`, into zeroed bytes.
fn encode_q3(values: &[f32; CODEBOOK_BLOCK], out: &mut [u8]) {
    let (groups, _) = values.as_chunks::<FACTOR_GROUP>();
    let scales: [f32; CODEBOOK_BLOCK / FACTOR_GROUP] = std::array::from_fn(|g| best_scale(&groups[g]));
    let largest = scales.iter().fold(0.0f32, |m, &s| if s.abs() > m.abs() { s } else { m });
    // The stored (rounded) unit is the one used for the levels.
    let unit = Half::F16.encode(largest / FACTORS.0);
    out[108..110].copy_from_slice(&unit.to_le_bytes());
    let unit = Half::F16.decode(unit);
    let (planes, rest) = out.split_at_mut(96);
    for (g, (group, &scale)) in groups.iter().zip(&scales).enumerate() {
        let factor = (scale * inverse(unit)).round().clamp(FACTORS.0, FACTORS.1);
        let bits = (factor - FACTORS.0) as u8;
        rest[g % 8] |= (bits & 15) << (4 * (g / 8));
        rest[8 + g % 4] |= (bits >> 4) << (2 * (g / 4));
        let inverse = inverse(unit * factor);
        for (i, &v) in group.iter().enumerate() {
            let at = g * FACTOR_GROUP + i;
            let level = ((v * inverse).round().clamp(LEVELS.0, LEVELS.1) - LEVELS.0) as u8;
            let (lane, byte) = (at / 32, at % 32);
            planes[byte] |= (level >> 2) << lane;
            planes[32 * (1 + lane / 4) + byte] |= (level & 3) << (2 * (lane % 4));
        }
    }
}

fn inverse(v: f32) -> f32 {
    if v == 0.0 {
        0.0
    } else {
        1.0 / v
    }
}

/// The scale of the [`LEVELS`] that come closest to `values`.
fn best_scale(values: &[f32; FACTOR_GROUP]) -> f32 {
    let largest = values.iter().fold(0.0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
    let (mut best, mut scale) = (0.0, 0.0);
    for step in -TRIED..=TRIED {
        let inverse = (LEVELS.0 - 0.1 * step as f32) * inverse(largest);
        let (mut product, mut square) = (0.0f32, 0.0f32);
        for &v in values {
            let level = (v * inverse).round().clamp(LEVELS.0, LEVELS.1);
            product += level * v;
            square += level * level;
        }
        // The best scale of these levels leaves an error smaller by this.
        if square > 0.0 && product * product > best * square {
            (best, scale) = (product * product / square, product / square);
        }
    }
    scale
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::randn_vec;

    #[test]
    fn quantised_rows_are_close() {
        let (rows, cols) = (3, 2 * CODEBOOK_BLOCK);
        let mut want = randn_vec(rows * cols, 5);
        want[..CODEBOOK_BLOCK].fill(0.0);
        let w = CodebookMatrix::quantize_q3(rows, cols, |r, out| out.copy_from_slice(&want[r * cols..][..cols]));
        let mut got = vec![0.0; rows * cols];
        got.chunks_exact_mut(cols).enumerate().for_each(|(r, out)| w.row_f32(r, out));
        assert!(got[..CODEBOOK_BLOCK].iter().all(|&v| v == 0.0));
        let error: f32 = want.iter().zip(&got).map(|(a, b)| (a - b).powi(2)).sum();
        let size: f32 = want.iter().map(|v| v * v).sum();
        assert!(error < 0.04 * size, "{}", error / size);
    }

    /// Weights that `q3_K` represents exactly stay the same.
    #[test]
    fn levels_are_kept() {
        let levels: Vec<f32> = (0..CODEBOOK_BLOCK).map(|i| ((i * 5 + i / 16) % 8) as f32 - 4.0).collect();
        let w = CodebookMatrix::quantize_q3(1, CODEBOOK_BLOCK, |_, out| out.copy_from_slice(&levels));
        let mut got = vec![0.0; CODEBOOK_BLOCK];
        w.row_f32(0, &mut got);
        assert_eq!(got, levels);
    }
}
