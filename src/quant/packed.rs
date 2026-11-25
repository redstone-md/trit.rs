//! 3-bit popcount-validated ternary packing.
//!
//! Each byte holds two weights:
//!
//! ```text
//! bit:   7 6 5 | 4 3 2 | 1 0
//!        w[2i] | w[2i+1] | 00
//! ```
//!
//! Every 3-bit group is one-hot (`001 = -1`, `010 = 0`, `100 = +1`), so a single
//! flipped bit always produces an invalid group, detected with `popcnt`.
//! Rows are padded to a whole number of bytes (padding is encoded as `0`), which
//! lets kernels decode any row independently.

use crate::quant::{quantize_absmean, Ternary};
use crate::storage::ByteStorage;
use crate::tensor::Tensor;
use crate::{bail, Result, TritError};

pub const CODE_NEG: u8 = 0b001;
pub const CODE_ZERO: u8 = 0b010;
pub const CODE_POS: u8 = 0b100;

/// Bit offsets of the two 3-bit groups in a byte (even column, odd column).
const SHIFTS: [u32; 2] = [5, 2];
const GROUP_MASK: u8 = 0b111;
const RESERVED_MASK: u8 = 0b11;

/// The 3-bit group of byte `b` holding the weight of column parity `slot`.
#[inline]
const fn group(b: u8, slot: usize) -> u8 {
    (b >> SHIFTS[slot]) & GROUP_MASK
}

/// Decoded value of a group (invalid groups decode to 0; validation reports them).
const fn decode_group(code: u8) -> i8 {
    match Ternary::from_code(code) {
        Some(t) => t as i8,
        None => 0,
    }
}

const fn byte_is_valid(b: u8) -> bool {
    group(b, 0).count_ones() == 1 && group(b, 1).count_ones() == 1 && b & RESERVED_MASK == 0
}

const fn build_decode_lut() -> [[i8; 2]; 256] {
    let mut lut = [[0i8; 2]; 256];
    let mut b = 0;
    while b < 256 {
        lut[b] = [decode_group(group(b as u8, 0)), decode_group(group(b as u8, 1))];
        b += 1;
    }
    lut
}

const fn build_valid_lut() -> [bool; 256] {
    let mut lut = [false; 256];
    let mut b = 0;
    while b < 256 {
        lut[b] = byte_is_valid(b as u8);
        b += 1;
    }
    lut
}

/// Byte → pair of decoded weights.
pub(crate) static DECODE_LUT: [[i8; 2]; 256] = build_decode_lut();
static VALID_LUT: [bool; 256] = build_valid_lut();

#[inline]
const fn pack_pair(even: Ternary, odd: Ternary) -> u8 {
    (even.code() << SHIFTS[0]) | (odd.code() << SHIFTS[1])
}

/// A `[rows, cols]` ternary matrix with a single absmean scale.
#[derive(Clone, Debug)]
pub struct PackedTernary {
    data: ByteStorage,
    rows: usize,
    cols: usize,
    scale: f32,
}

impl PackedTernary {
    /// Bytes per packed row.
    pub const fn row_bytes(cols: usize) -> usize {
        cols.div_ceil(2)
    }

    /// Total packed size of a `[rows, cols]` matrix.
    pub const fn packed_len(rows: usize, cols: usize) -> usize {
        rows * Self::row_bytes(cols)
    }

    /// All-zero matrix with scale 1.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        let byte = pack_pair(Ternary::Zero, Ternary::Zero);
        Self { data: ByteStorage::owned(vec![byte; Self::packed_len(rows, cols)]), rows, cols, scale: 1.0 }
    }

    /// Quantise dense row-major weights with the absmean scheme and pack them.
    pub fn quantize(weights: &[f32], rows: usize, cols: usize) -> Result<Self> {
        let (q, scale) = quantize_absmean(weights);
        Self::from_ternary(&q, rows, cols, scale)
    }

    /// Quantise a `[out, in]` weight tensor.
    pub fn from_weight(weight: &Tensor) -> Result<Self> {
        if weight.ndim() != 2 {
            bail!(Shape, "ternary weights must be 2-D, got {}", weight.shape());
        }
        Self::quantize(&weight.data(), weight.size(0), weight.size(1))
    }

    /// Pack already-ternary values (`-1`, `0`, `1`).
    pub fn from_ternary(values: &[i8], rows: usize, cols: usize, scale: f32) -> Result<Self> {
        Self::check_len(values.len(), rows, cols)?;
        let rb = Self::row_bytes(cols);
        let mut data = Vec::with_capacity(rows * rb);
        for row in values.chunks_exact(cols.max(1)).take(rows) {
            for pair in row.chunks(2) {
                let hi = Self::ternary_of(pair[0])?;
                let lo = match pair.get(1) {
                    Some(&v) => Self::ternary_of(v)?,
                    None => Ternary::Zero,
                };
                data.push(pack_pair(hi, lo));
            }
        }
        Ok(Self { data: ByteStorage::owned(data), rows, cols, scale })
    }

    /// Wrap existing packed bytes, validating every byte with popcount.
    pub fn from_storage(data: ByteStorage, rows: usize, cols: usize, scale: f32) -> Result<Self> {
        let expected = Self::packed_len(rows, cols);
        if data.len() != expected {
            bail!(Shape, "packed [{rows}, {cols}] needs {expected} bytes, got {}", data.len());
        }
        Self::validate(&data)?;
        Ok(Self { data, rows, cols, scale })
    }

    /// Popcount validation of packed bytes.
    pub fn validate(data: &[u8]) -> Result<()> {
        match data.iter().position(|&b| !VALID_LUT[b as usize]) {
            None => Ok(()),
            Some(i) => Err(TritError::InvalidPackedWeight { byte_index: i, byte_value: data[i] }),
        }
    }

    fn check_len(len: usize, rows: usize, cols: usize) -> Result<()> {
        if len != rows * cols {
            bail!(Shape, "expected {} values for [{rows}, {cols}], got {len}", rows * cols);
        }
        Ok(())
    }

    fn ternary_of(v: i8) -> Result<Ternary> {
        Ternary::from_i8(v).ok_or_else(|| TritError::format(format!("value {v} is not ternary")))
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
    fn row(&self, row: usize) -> &[u8] {
        let rb = Self::row_bytes(self.cols);
        &self.data[row * rb..(row + 1) * rb]
    }

    #[inline]
    fn byte_index(&self, row: usize, col: usize) -> usize {
        row * Self::row_bytes(self.cols) + col / 2
    }

    /// Weight at `(row, col)`.
    pub fn get(&self, row: usize, col: usize) -> Ternary {
        let v = DECODE_LUT[self.data[self.byte_index(row, col)] as usize][col % 2];
        Ternary::from_i8(v).expect("decode table yields ternary values")
    }

    /// Overwrite the weight at `(row, col)` (copy-on-write for mapped storage).
    pub fn set(&mut self, row: usize, col: usize, value: Ternary) {
        let idx = self.byte_index(row, col);
        let mut bytes = self.data.to_vec();
        let shift = SHIFTS[col % 2];
        bytes[idx] = (bytes[idx] & !(GROUP_MASK << shift)) | (value.code() << shift);
        self.data = ByteStorage::owned(bytes);
    }

    /// Decode one row into `out` (`out.len() >= cols`).
    #[inline]
    pub fn decode_row(&self, row: usize, out: &mut [i8]) {
        let bytes = self.row(row);
        let full = self.cols / 2;
        for (pair, &b) in out[..full * 2].chunks_exact_mut(2).zip(bytes) {
            pair.copy_from_slice(&DECODE_LUT[b as usize]);
        }
        if self.cols % 2 == 1 {
            out[self.cols - 1] = DECODE_LUT[bytes[full] as usize][0];
        }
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
        write!(f, "PackedTernary([{}, {}], scale={:.5}, {} bytes)", self.rows, self.cols, self.scale, self.data.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_roundtrip_odd_cols() {
        let vals: Vec<i8> = vec![1, -1, 0, 1, 0, -1, -1, -1, 1];
        let m = PackedTernary::from_ternary(&vals, 3, 3, 0.5).unwrap();
        assert_eq!(m.bytes().len(), 6);
        assert_eq!(m.to_i8(), vals);
        assert_eq!(m.get(2, 2), Ternary::Pos);
        PackedTernary::validate(m.bytes()).unwrap();
    }

    #[test]
    fn quantize_roundtrip() {
        let w = [1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0];
        let m = PackedTernary::quantize(&w, 2, 4).unwrap();
        assert_eq!(m.to_i8(), vec![1, -1, 0, 1, -1, 0, 1, -1]);
    }

    #[test]
    fn bit_flip_is_detected() {
        let m = PackedTernary::quantize(&[1.0, -1.0, 0.5, -0.2], 2, 2).unwrap();
        for bit in 0..8 {
            let mut bytes = m.bytes().to_vec();
            bytes[1] ^= 1 << bit;
            let err = PackedTernary::validate(&bytes).unwrap_err();
            assert!(matches!(err, TritError::InvalidPackedWeight { byte_index: 1, .. }));
        }
    }

    #[test]
    fn set_updates_single_weight() {
        let mut m = PackedTernary::zeros(2, 3);
        m.set(1, 1, Ternary::Neg);
        assert_eq!(m.to_i8(), vec![0, 0, 0, 0, -1, 0]);
    }

    #[test]
    fn from_storage_checks_size_and_bits() {
        assert!(PackedTernary::from_storage(ByteStorage::owned(vec![0x48; 3]), 2, 2, 1.0).is_err());
        assert!(PackedTernary::from_storage(ByteStorage::owned(vec![0xFF; 2]), 2, 2, 1.0).is_err());
        let ok = PackedTernary::from_storage(ByteStorage::owned(vec![0x48; 2]), 2, 2, 1.0).unwrap();
        assert_eq!(ok.to_i8(), vec![0; 4]);
    }
}
