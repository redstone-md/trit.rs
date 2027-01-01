//! Frozen 8-bit matrices: int8 codes with one `f16` absmax scale per
//! [`Q8_BLOCK`] elements of a row (the scheme of llama.cpp's `Q8_0`).
//!
//! Used for the large dense matrices of an inference model (token embedding
//! table and output head), halving their memory traffic compared to 16-bit
//! storage at a negligible accuracy cost.

use rayon::prelude::*;

use crate::dtype::{Half, HALF_BYTES};
use crate::quant::{alloc_len, check_size, gather_rows, matrix_len, nearest_level, ACT_QMAX};
use crate::storage::ByteStorage;
use crate::Result;

/// Elements sharing one scale.
pub const Q8_BLOCK: usize = 32;

/// A row-major `[rows, cols]` matrix of int8 codes with block scales.
#[derive(Clone, Debug)]
pub struct Q8Matrix {
    /// `rows · cols` signed codes.
    codes: ByteStorage,
    /// `rows · blocks` little-endian `f16` scales.
    scales: ByteStorage,
    rows: usize,
    cols: usize,
}

impl Q8Matrix {
    /// Scale blocks per row of a `cols`-wide matrix.
    pub fn blocks_of(cols: usize) -> usize {
        cols.div_ceil(Q8_BLOCK)
    }

    pub fn from_storage(codes: ByteStorage, scales: ByteStorage, rows: usize, cols: usize) -> Result<Self> {
        check_size("q8", (rows, cols), Some(cols), "code bytes", codes.len())?;
        check_size("q8", (rows, cols), Some(Self::blocks_of(cols) * HALF_BYTES), "scale bytes", scales.len())?;
        Ok(Self { codes, scales, rows, cols })
    }

    /// Quantise rows produced by `row(r, out)`, so the matrix never exists in
    /// `f32` all at once.
    ///
    /// # Panics
    /// If its size overflows `usize`.
    pub fn quantize_rows(rows: usize, cols: usize, row: impl Fn(usize, &mut [f32]) + Sync) -> Self {
        let blocks = Self::blocks_of(cols);
        let mut codes = vec![0u8; alloc_len(matrix_len("q8", (rows, cols), Some(cols), "code bytes"))];
        let mut scales = vec![0u8; alloc_len(matrix_len("q8", (rows, cols), Some(blocks * HALF_BYTES), "scale bytes"))];
        codes.par_chunks_mut(cols.max(1)).zip(scales.par_chunks_mut((blocks * HALF_BYTES).max(1))).enumerate().take(rows).for_each_init(
            || vec![0.0f32; cols],
            |values, (r, (codes, scales))| {
                row(r, values);
                let (scales, _) = scales.as_chunks_mut::<HALF_BYTES>();
                for ((block, out), s) in values.chunks(Q8_BLOCK).zip(codes.chunks_mut(Q8_BLOCK)).zip(scales) {
                    let absmax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    // The stored (rounded) scale is the one used for the codes.
                    let scale = Half::F16.decode(Half::F16.encode(absmax / ACT_QMAX));
                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    for (o, &v) in out.iter_mut().zip(block) {
                        *o = nearest_level(v * inv) as u8;
                    }
                    *s = Half::F16.encode(scale).to_le_bytes();
                }
            },
        );
        Self { codes: ByteStorage::owned(codes), scales: ByteStorage::owned(scales), rows, cols }
    }

    /// Quantise row-major `f32` values.
    pub fn quantize(values: &[f32], rows: usize, cols: usize) -> Result<Self> {
        check_size("q8", (rows, cols), Some(cols), "values", values.len())?;
        Ok(Self::quantize_rows(rows, cols, |r, out| out.copy_from_slice(&values[r * cols..(r + 1) * cols])))
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn numel(&self) -> usize {
        self.rows * self.cols
    }

    pub fn codes(&self) -> &ByteStorage {
        &self.codes
    }

    pub fn scales(&self) -> &ByteStorage {
        &self.scales
    }

    /// Signed codes of row `r`.
    #[inline]
    pub fn row(&self, r: usize) -> &[i8] {
        let bytes = &self.codes[r * self.cols..(r + 1) * self.cols];
        // SAFETY: `u8` and `i8` have the same size and alignment.
        unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, bytes.len()) }
    }

    /// Raw `f16` scales of row `r`.
    #[inline]
    pub fn row_scales(&self, r: usize) -> &[u8] {
        let n = Self::blocks_of(self.cols) * HALF_BYTES;
        &self.scales[r * n..(r + 1) * n]
    }

    /// Dequantised row `r` into `out` (`out.len() >= cols`).
    pub fn row_f32(&self, r: usize, out: &mut [f32]) {
        let scales = self.row_scales(r);
        for (b, (o, c)) in out[..self.cols].chunks_mut(Q8_BLOCK).zip(self.row(r).chunks(Q8_BLOCK)).enumerate() {
            let s = Half::F16.get(scales, b);
            o.iter_mut().zip(c).for_each(|(o, &c)| *o = c as f32 * s);
        }
    }

    /// The matrix of `rows` in the given order.
    pub fn take_rows(&self, rows: &[u32]) -> Self {
        let code_row = |r: usize| &self.codes[r * self.cols..(r + 1) * self.cols];
        let (codes, scales) = (gather_rows(rows, code_row), gather_rows(rows, |r| self.row_scales(r)));
        Self { codes, scales, rows: rows.len(), cols: self.cols }
    }

    /// Dequantised value at `(row, col)`, as [`Self::row_f32`] gives it.
    pub fn value(&self, row: usize, col: usize) -> f32 {
        self.row(row)[col] as f32 * Half::F16.get(self.row_scales(row), col / Q8_BLOCK)
    }

    pub fn to_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0; self.numel()];
        for (r, row) in out.chunks_exact_mut(self.cols.max(1)).enumerate().take(self.rows) {
            self.row_f32(r, row);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantisation_error_is_bounded_by_half_a_step() {
        let (rows, cols) = (3, 70);
        let w: Vec<f32> = (0..rows * cols).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
        let q = Q8Matrix::quantize(&w, rows, cols).unwrap();
        let back = q.to_f32();
        for (r, (row, want)) in back.chunks(cols).zip(w.chunks(cols)).enumerate() {
            for (b, (got, want)) in row.chunks(Q8_BLOCK).zip(want.chunks(Q8_BLOCK)).enumerate() {
                let step = Half::F16.get(q.row_scales(r), b);
                assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() <= 0.5 * step + 1e-6));
            }
        }
        assert!(Q8Matrix::from_storage(q.codes().clone(), q.scales().clone(), rows, cols).is_ok());
        assert!(Q8Matrix::from_storage(q.codes().clone(), q.scales().clone(), rows, cols + 1).is_err());
    }
}
