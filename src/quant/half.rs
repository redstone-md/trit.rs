//! Frozen 16-bit (`f16` / `bf16`) matrices used straight from storage.

use crate::dtype::{DType, Half, HALF_BYTES};
use crate::quant::{check_size, gather_rows};
use crate::storage::ByteStorage;
use crate::{bail, Result};

/// A row-major `[rows, cols]` matrix of 16-bit floats (zero copy from a file).
#[derive(Clone, Debug)]
pub struct HalfMatrix {
    data: ByteStorage,
    rows: usize,
    cols: usize,
    dtype: DType,
}

impl HalfMatrix {
    pub fn from_storage(data: ByteStorage, rows: usize, cols: usize, dtype: DType) -> Result<Self> {
        if !matches!(dtype, DType::F16 | DType::BF16) {
            bail!(Format, "half matrix needs f16 or bf16, got {dtype}");
        }
        check_size("half", (rows, cols), cols.checked_mul(HALF_BYTES), "bytes", data.len())?;
        Ok(Self { data, rows, cols, dtype })
    }

    /// Encode `f32` values (row-major).
    pub fn from_f32(values: &[f32], rows: usize, cols: usize, dtype: DType) -> Result<Self> {
        Self::from_storage(ByteStorage::owned(dtype.encode_f32(values)?), rows, cols, dtype)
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

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn storage(&self) -> &ByteStorage {
        &self.data
    }

    /// Raw bytes of row `r`.
    #[inline]
    pub fn row(&self, r: usize) -> &[u8] {
        let rb = self.cols * HALF_BYTES;
        &self.data[r * rb..(r + 1) * rb]
    }

    /// Element `i` of a raw row as `f32`.
    #[inline]
    pub fn element(&self, row: &[u8], i: usize) -> f32 {
        self.half().get(row, i)
    }

    /// Element `(row, col)` as `f32`.
    pub fn value(&self, row: usize, col: usize) -> f32 {
        self.element(self.row(row), col)
    }

    /// The 16-bit encoding of the elements.
    pub fn half(&self) -> Half {
        Half::of(self.dtype).expect("HalfMatrix holds a 16-bit dtype")
    }

    /// Row `r` converted to `f32`.
    pub fn row_f32(&self, r: usize, out: &mut [f32]) {
        let row = self.row(r);
        out.iter_mut().enumerate().for_each(|(i, o)| *o = self.element(row, i));
    }

    /// The matrix of `rows` in the given order.
    pub fn take_rows(&self, rows: &[u32]) -> Self {
        Self { data: gather_rows(rows, |r| self.row(r)), rows: rows.len(), ..*self }
    }

    pub fn to_f32(&self) -> Vec<f32> {
        self.dtype.decode_f32(&self.data).expect("half dtype")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_both_dtypes() {
        let v = [1.0f32, -0.5, 2.25, 0.0, 3.0, -1.0];
        for dt in [DType::F16, DType::BF16] {
            let m = HalfMatrix::from_f32(&v, 2, 3, dt).unwrap();
            assert_eq!(m.to_f32(), v);
            let mut row = [0.0; 3];
            m.row_f32(1, &mut row);
            assert_eq!(row, [0.0, 3.0, -1.0]);
        }
        assert!(HalfMatrix::from_f32(&v, 2, 3, DType::F32).is_err());
    }
}
