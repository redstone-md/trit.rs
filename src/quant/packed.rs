//! Packed ternary matrices (see [`TernaryLayout`] for the bit formats).

use super::layout::TernaryLayout;
use crate::quant::{quantize_absmean, Ternary};
use crate::storage::ByteStorage;
use crate::tensor::Tensor;
use crate::{bail, Result};

/// A `[rows, cols]` ternary matrix with a single absmean scale.
#[derive(Clone, Debug)]
pub struct PackedTernary {
    data: ByteStorage,
    rows: usize,
    cols: usize,
    scale: f32,
    layout: TernaryLayout,
}

impl PackedTernary {
    /// All-zero matrix with scale 1.
    pub fn zeros(rows: usize, cols: usize, layout: TernaryLayout) -> Self {
        let data = vec![layout.zero_byte(); layout.packed_len(rows, cols)];
        Self { data: ByteStorage::owned(data), rows, cols, scale: 1.0, layout }
    }

    /// Quantise dense row-major weights with the absmean scheme and pack them.
    pub fn quantize(weights: &[f32], rows: usize, cols: usize, layout: TernaryLayout) -> Result<Self> {
        let (q, scale) = quantize_absmean(weights);
        Self::from_ternary(&q, rows, cols, scale, layout)
    }

    /// Quantise a `[out, in]` weight tensor.
    pub fn from_weight(weight: &Tensor, layout: TernaryLayout) -> Result<Self> {
        if weight.ndim() != 2 {
            bail!(Shape, "ternary weights must be 2-D, got {}", weight.shape());
        }
        Self::quantize(&weight.data(), weight.size(0), weight.size(1), layout)
    }

    /// Pack already-ternary values (`-1`, `0`, `1`).
    pub fn from_ternary(values: &[i8], rows: usize, cols: usize, scale: f32, layout: TernaryLayout) -> Result<Self> {
        if values.len() != rows * cols {
            bail!(Shape, "expected {} values for [{rows}, {cols}], got {}", rows * cols, values.len());
        }
        let rb = layout.row_bytes(cols);
        let mut data = vec![0u8; rows * rb];
        if cols > 0 {
            for (row, out) in values.chunks_exact(cols).zip(data.chunks_exact_mut(rb.max(1))) {
                layout.encode_row(row, out)?;
            }
        }
        Ok(Self { data: ByteStorage::owned(data), rows, cols, scale, layout })
    }

    /// Wrap existing packed bytes, validating every byte.
    pub fn from_storage(data: ByteStorage, rows: usize, cols: usize, scale: f32, layout: TernaryLayout) -> Result<Self> {
        let expected = layout.packed_len(rows, cols);
        if data.len() != expected {
            bail!(Shape, "packed [{rows}, {cols}] needs {expected} bytes, got {}", data.len());
        }
        layout.validate(&data)?;
        Ok(Self { data, rows, cols, scale, layout })
    }

    /// The same weights in another layout (shares storage when it already matches).
    pub fn to_layout(&self, layout: TernaryLayout) -> Self {
        if layout == self.layout {
            return self.clone();
        }
        Self::from_ternary(&self.to_i8(), self.rows, self.cols, self.scale, layout).expect("decoded values are ternary")
    }

    /// Consuming form of [`PackedTernary::to_layout`].
    pub fn into_layout(self, layout: TernaryLayout) -> Self {
        if layout == self.layout {
            self
        } else {
            self.to_layout(layout)
        }
    }

    pub fn layout(&self) -> TernaryLayout {
        self.layout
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

    pub fn scale(&self) -> f32 {
        self.scale
    }

    pub fn set_scale(&mut self, scale: f32) {
        self.scale = scale;
    }

    pub fn bytes(&self) -> &[u8] {
        &self.data
    }

    pub fn storage(&self) -> &ByteStorage {
        &self.data
    }

    /// Packed bytes of one row.
    #[inline]
    pub fn row(&self, row: usize) -> &[u8] {
        let rb = self.layout.row_bytes(self.cols);
        &self.data[row * rb..(row + 1) * rb]
    }

    /// Weight at `(row, col)`.
    pub fn get(&self, row: usize, col: usize) -> Ternary {
        self.layout.get(self.row(row), col)
    }

    /// Overwrite the weight at `(row, col)` (copy-on-write for mapped storage).
    pub fn set(&mut self, row: usize, col: usize, value: Ternary) {
        let rb = self.layout.row_bytes(self.cols);
        let mut bytes = self.data.to_vec();
        self.layout.set(&mut bytes[row * rb..(row + 1) * rb], col, value);
        self.data = ByteStorage::owned(bytes);
    }

    /// Decode one row into `out` (`out.len() >= cols`).
    #[inline]
    pub fn decode_row(&self, row: usize, out: &mut [i8]) {
        self.layout.decode_row(self.row(row), self.cols, out);
    }

    /// All weights as `i8` values (row-major).
    pub fn to_i8(&self) -> Vec<i8> {
        let mut out = vec![0i8; self.numel()];
        for (r, row) in out.chunks_exact_mut(self.cols.max(1)).enumerate().take(self.rows) {
            self.decode_row(r, row);
        }
        out
    }

    /// Dequantised weights (`ternary * scale`).
    pub fn to_f32(&self) -> Vec<f32> {
        self.to_i8().into_iter().map(|v| v as f32 * self.scale).collect()
    }

    /// Fraction of zero weights.
    pub fn sparsity(&self) -> f32 {
        if self.numel() == 0 {
            return 0.0;
        }
        self.to_i8().iter().filter(|&&v| v == 0).count() as f32 / self.numel() as f32
    }
}

impl std::fmt::Display for PackedTernary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PackedTernary([{}, {}], {:?}, scale={:.5}, {} bytes)", self.rows, self.cols, self.layout, self.scale, self.data.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TritError;

    const BOTH: [TernaryLayout; 2] = [TernaryLayout::OneHot3, TernaryLayout::Planar2];

    #[test]
    fn pack_roundtrip_odd_cols() {
        let vals: Vec<i8> = vec![1, -1, 0, 1, 0, -1, -1, -1, 1];
        for layout in BOTH {
            let m = PackedTernary::from_ternary(&vals, 3, 3, 0.5, layout).unwrap();
            assert_eq!(m.bytes().len(), layout.packed_len(3, 3));
            assert_eq!(m.to_i8(), vals);
            assert_eq!(m.get(2, 2), Ternary::Pos);
            layout.validate(m.bytes()).unwrap();
        }
        assert_eq!(TernaryLayout::OneHot3.packed_len(3, 3), 6);
    }

    #[test]
    fn quantize_and_relayout() {
        let w = [1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0];
        let m = PackedTernary::quantize(&w, 2, 4, TernaryLayout::OneHot3).unwrap();
        assert_eq!(m.to_i8(), vec![1, -1, 0, 1, -1, 0, 1, -1]);
        let p = m.to_layout(TernaryLayout::Planar2);
        assert_eq!((p.layout(), p.to_i8(), p.scale()), (TernaryLayout::Planar2, m.to_i8(), m.scale()));
    }

    #[test]
    fn onehot_bit_flip_is_detected() {
        let m = PackedTernary::quantize(&[1.0, -1.0, 0.5, -0.2], 2, 2, TernaryLayout::OneHot3).unwrap();
        for bit in 0..8 {
            let mut bytes = m.bytes().to_vec();
            bytes[1] ^= 1 << bit;
            let err = TernaryLayout::OneHot3.validate(&bytes).unwrap_err();
            assert!(matches!(err, TritError::InvalidPackedWeight { byte_index: 1, .. }));
        }
    }

    #[test]
    fn set_updates_single_weight() {
        for layout in BOTH {
            let mut m = PackedTernary::zeros(2, 3, layout);
            m.set(1, 1, Ternary::Neg);
            assert_eq!(m.to_i8(), vec![0, 0, 0, 0, -1, 0]);
        }
    }

    #[test]
    fn from_storage_checks_size_and_bits() {
        let l = TernaryLayout::OneHot3;
        assert!(PackedTernary::from_storage(ByteStorage::owned(vec![0x48; 3]), 2, 2, 1.0, l).is_err());
        assert!(PackedTernary::from_storage(ByteStorage::owned(vec![0xFF; 2]), 2, 2, 1.0, l).is_err());
        let ok = PackedTernary::from_storage(ByteStorage::owned(vec![0x48; 2]), 2, 2, 1.0, l).unwrap();
        assert_eq!(ok.to_i8(), vec![0; 4]);
    }
}
