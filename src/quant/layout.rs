//! Bit layouts of packed ternary weights.
//!
//! Two layouts share one implementation of access, coding and validation:
//!
//! * [`TernaryLayout::OneHot3`] — archival format. Two weights per byte, each a
//!   one-hot 3-bit group (`001 = -1`, `010 = 0`, `100 = +1`), so every
//!   single-bit error is detected by `popcnt`:
//!
//!   ```text
//!   bit:   7 6 5 | 4 3 2 | 1 0
//!          w[2i] | w[2i+1] | 00
//!   ```
//!
//! * [`TernaryLayout::Planar2`] — compute format (2 bits per weight). Codes are
//!   `w + 1 ∈ {0, 1, 2}`. A block of 128 weights occupies 32 bytes and byte `j`
//!   holds weights `j, j+32, j+64, j+96` in bit pairs 0-1, 2-3, 4-5, 6-7, so a
//!   SIMD shift-and-mask of the 32 bytes yields 32 *consecutive* weights.
//!   Integrity is protected by a checksum at the file level.
//!
//! Rows are padded with zero weights to a whole number of bytes (`OneHot3`) or
//! blocks (`Planar2`), which lets kernels process every row independently.

use serde::{Deserialize, Serialize};

use super::Ternary;
use crate::dtype::DType;
use crate::{Result, TritError};

pub const CODE_NEG: u8 = 0b001;
pub const CODE_ZERO: u8 = 0b010;
pub const CODE_POS: u8 = 0b100;

/// Weights per `Planar2` block.
pub const PLANAR_BLOCK: usize = 128;
/// Bytes per `Planar2` block.
pub const PLANAR_BLOCK_BYTES: usize = PLANAR_BLOCK / 4;

const ONEHOT_SHIFTS: [u32; 2] = [5, 2];
const ONEHOT_RESERVED: u8 = 0b11;

/// How ternary weights are laid out in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TernaryLayout {
    OneHot3,
    Planar2,
}

impl TernaryLayout {
    /// Layout used by the compute kernels.
    pub const COMPUTE: Self = Self::Planar2;
    /// Layout with per-bit error detection.
    pub const ARCHIVE: Self = Self::OneHot3;

    const ALL: [Self; 2] = [Self::OneHot3, Self::Planar2];

    /// Serialised element type of this layout.
    pub const fn dtype(self) -> DType {
        match self {
            Self::OneHot3 => DType::Ternary3,
            Self::Planar2 => DType::Ternary2,
        }
    }

    pub fn from_dtype(dtype: DType) -> Option<Self> {
        Self::ALL.into_iter().find(|l| l.dtype() == dtype)
    }

    /// Weights per byte.
    pub const fn per_byte(self) -> usize {
        match self {
            Self::OneHot3 => 2,
            Self::Planar2 => 4,
        }
    }

    /// Bits of one code group.
    const fn mask(self) -> u8 {
        match self {
            Self::OneHot3 => 0b111,
            Self::Planar2 => 0b11,
        }
    }

    /// Columns after padding a row of `cols` weights.
    pub const fn padded_cols(self, cols: usize) -> usize {
        match self {
            Self::OneHot3 => cols.div_ceil(2) * 2,
            Self::Planar2 => cols.div_ceil(PLANAR_BLOCK) * PLANAR_BLOCK,
        }
    }

    /// Bytes of one packed row (counted in whole padding groups, as the
    /// padded width of a huge `cols` can overflow).
    pub const fn row_bytes(self, cols: usize) -> usize {
        match self {
            Self::OneHot3 => cols.div_ceil(2),
            Self::Planar2 => cols.div_ceil(PLANAR_BLOCK) * PLANAR_BLOCK_BYTES,
        }
    }

    /// Bytes of a packed `[rows, cols]` matrix, saturating at `usize::MAX`
    /// (no such matrix fits in memory) rather than wrapping to a small size.
    pub const fn packed_len(self, rows: usize, cols: usize) -> usize {
        rows.saturating_mul(self.row_bytes(cols))
    }

    /// `(byte offset in the row, bit shift)` of column `col`.
    #[inline]
    pub const fn locate(self, col: usize) -> (usize, u32) {
        match self {
            Self::OneHot3 => (col / 2, ONEHOT_SHIFTS[col % 2]),
            Self::Planar2 => {
                let r = col % PLANAR_BLOCK;
                ((col / PLANAR_BLOCK) * PLANAR_BLOCK_BYTES + r % PLANAR_BLOCK_BYTES, 2 * (r / PLANAR_BLOCK_BYTES) as u32)
            }
        }
    }

    /// Code of a ternary value.
    #[inline]
    pub const fn encode(self, t: Ternary) -> u8 {
        match self {
            Self::OneHot3 => t.code(),
            Self::Planar2 => (t as i8 + 1) as u8,
        }
    }

    /// Value of a code (`None` for invalid codes).
    #[inline]
    pub const fn decode(self, code: u8) -> Option<Ternary> {
        match self {
            Self::OneHot3 => Ternary::from_code(code),
            Self::Planar2 => match code {
                0 => Some(Ternary::Neg),
                1 => Some(Ternary::Zero),
                2 => Some(Ternary::Pos),
                _ => None,
            },
        }
    }

    /// Shifts of all groups within a byte.
    const fn shifts(self) -> &'static [u32] {
        match self {
            Self::OneHot3 => &ONEHOT_SHIFTS,
            Self::Planar2 => &[0, 2, 4, 6],
        }
    }

    /// A byte whose every group encodes zero (row padding).
    pub const fn zero_byte(self) -> u8 {
        let shifts = self.shifts();
        let mut b = 0u8;
        let mut i = 0;
        while i < shifts.len() {
            b |= self.encode(Ternary::Zero) << shifts[i];
            i += 1;
        }
        b
    }

    const fn byte_is_valid(self, b: u8) -> bool {
        let shifts = self.shifts();
        let mut i = 0;
        while i < shifts.len() {
            let code = (b >> shifts[i]) & self.mask();
            let ok = match self {
                Self::OneHot3 => code.count_ones() == 1,
                Self::Planar2 => self.decode(code).is_some(),
            };
            if !ok {
                return false;
            }
            i += 1;
        }
        !matches!(self, Self::OneHot3) || b & ONEHOT_RESERVED == 0
    }

    /// Decoded value of group `g` of byte `b` (invalid codes decode to 0).
    const fn decode_group(self, b: u8, g: usize) -> i8 {
        match self.decode((b >> self.shifts()[g]) & self.mask()) {
            Some(t) => t as i8,
            None => 0,
        }
    }

    /// Decode a full byte into its groups (shift order).
    #[inline]
    fn decode_byte(self, b: u8) -> &'static [i8] {
        match self {
            Self::OneHot3 => &ONEHOT_LUT[b as usize],
            Self::Planar2 => &PLANAR_LUT[b as usize],
        }
    }

    /// Code group of `(row bytes, col)`.
    #[inline]
    pub fn get(self, row: &[u8], col: usize) -> Ternary {
        let (byte, shift) = self.locate(col);
        self.decode((row[byte] >> shift) & self.mask()).expect("validated packed weights")
    }

    /// Overwrite one weight inside a packed row.
    #[inline]
    pub fn set(self, row: &mut [u8], col: usize, value: Ternary) {
        let (byte, shift) = self.locate(col);
        row[byte] = (row[byte] & !(self.mask() << shift)) | (self.encode(value) << shift);
    }

    /// Pack one row of ternary values into `out` (`row_bytes(row.len())` bytes).
    pub fn encode_row(self, row: &[i8], out: &mut [u8]) -> Result<()> {
        out.fill(self.zero_byte());
        for (col, &v) in row.iter().enumerate() {
            let t = Ternary::from_i8(v).ok_or_else(|| TritError::format(format!("value {v} is not ternary")))?;
            self.set(out, col, t);
        }
        Ok(())
    }

    /// Unpack one row of `cols` weights into `out`.
    #[inline]
    pub fn decode_row(self, row: &[u8], cols: usize, out: &mut [i8]) {
        match self {
            Self::OneHot3 => {
                let full = cols / 2;
                for (pair, &b) in out[..full * 2].as_chunks_mut::<2>().0.iter_mut().zip(row) {
                    pair.copy_from_slice(self.decode_byte(b));
                }
                if cols % 2 == 1 {
                    out[cols - 1] = self.decode_byte(row[full])[0];
                }
            }
            Self::Planar2 => {
                let full = cols / PLANAR_BLOCK;
                for (blk, bytes) in row.as_chunks::<PLANAR_BLOCK_BYTES>().0.iter().enumerate() {
                    let base = blk * PLANAR_BLOCK;
                    if blk < full {
                        // Whole block: four contiguous runs of 32 weights.
                        let dst = &mut out[base..base + PLANAR_BLOCK];
                        let (d0, rest) = dst.split_at_mut(PLANAR_BLOCK_BYTES);
                        let (d1, rest) = rest.split_at_mut(PLANAR_BLOCK_BYTES);
                        let (d2, d3) = rest.split_at_mut(PLANAR_BLOCK_BYTES);
                        for (j, &b) in bytes.iter().enumerate() {
                            let v = &PLANAR_LUT[b as usize];
                            (d0[j], d1[j], d2[j], d3[j]) = (v[0], v[1], v[2], v[3]);
                        }
                    } else {
                        for (col, dst) in out[base..cols].iter_mut().enumerate() {
                            *dst = self.get(row, base + col).to_i8();
                        }
                    }
                }
            }
        }
    }

    /// Check that every byte holds only valid codes.
    pub fn validate(self, data: &[u8]) -> Result<()> {
        let valid = match self {
            Self::OneHot3 => &ONEHOT_VALID,
            Self::Planar2 => &PLANAR_VALID,
        };
        match data.iter().position(|&b| !valid[b as usize]) {
            None => Ok(()),
            Some(i) => Err(TritError::InvalidPackedWeight { byte_index: i, byte_value: data[i] }),
        }
    }
}

/// The name of the layout's [`DType`] (`ternary2`, `ternary3`).
impl std::fmt::Display for TernaryLayout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.dtype().fmt(f)
    }
}

const fn build_lut<const N: usize>(layout: TernaryLayout) -> [[i8; N]; 256] {
    let mut lut = [[0i8; N]; 256];
    let mut b = 0;
    while b < 256 {
        let mut g = 0;
        while g < N {
            lut[b][g] = layout.decode_group(b as u8, g);
            g += 1;
        }
        b += 1;
    }
    lut
}

const fn build_valid(layout: TernaryLayout) -> [bool; 256] {
    let mut lut = [false; 256];
    let mut b = 0;
    while b < 256 {
        lut[b] = layout.byte_is_valid(b as u8);
        b += 1;
    }
    lut
}

static ONEHOT_LUT: [[i8; 2]; 256] = build_lut(TernaryLayout::OneHot3);
static PLANAR_LUT: [[i8; 4]; 256] = build_lut(TernaryLayout::Planar2);
static ONEHOT_VALID: [bool; 256] = build_valid(TernaryLayout::OneHot3);
static PLANAR_VALID: [bool; 256] = build_valid(TernaryLayout::Planar2);

#[cfg(test)]
mod tests {
    use super::*;

    const LAYOUTS: [TernaryLayout; 2] = TernaryLayout::ALL;

    #[test]
    fn rows_roundtrip_in_every_layout() {
        for layout in LAYOUTS {
            for cols in [1, 2, 3, 127, 128, 129, 300] {
                let row: Vec<i8> = (0..cols).map(|i| ((i * 7 + 3) % 3) as i8 - 1).collect();
                let mut bytes = vec![0u8; layout.row_bytes(cols)];
                layout.encode_row(&row, &mut bytes).unwrap();
                layout.validate(&bytes).unwrap();
                let mut out = vec![9i8; cols];
                layout.decode_row(&bytes, cols, &mut out);
                assert_eq!(out, row, "{layout:?} cols {cols}");
                assert!((0..cols).all(|c| layout.get(&bytes, c).to_i8() == row[c]));
            }
        }
    }

    #[test]
    fn planar_bytes_hold_strided_weights() {
        let mut row = vec![0i8; 128];
        row[5] = 1;
        row[5 + 32] = -1;
        row[5 + 96] = 1;
        let mut bytes = vec![0u8; 32];
        TernaryLayout::Planar2.encode_row(&row, &mut bytes).unwrap();
        assert_eq!(bytes[5], 0b10_01_00_10);
        assert_eq!(bytes[0], TernaryLayout::Planar2.zero_byte());
    }

    #[test]
    fn sizes_and_validation() {
        assert_eq!(TernaryLayout::OneHot3.row_bytes(3), 2);
        assert_eq!(TernaryLayout::Planar2.row_bytes(129), 64);
        assert_eq!(TernaryLayout::OneHot3.zero_byte(), 0x48);
        assert_eq!(TernaryLayout::Planar2.zero_byte(), 0x55);
        assert!(TernaryLayout::Planar2.validate(&[0xFF]).is_err());
        assert!(TernaryLayout::OneHot3.validate(&[0x49]).is_err());
        assert_eq!(TernaryLayout::from_dtype(DType::Ternary2), Some(TernaryLayout::Planar2));
    }
}
