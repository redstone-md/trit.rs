//! Frozen matrices in ggml's encodings of 2 to 6 bits per weight (`iq2_xxs`,
//! `iq2_s`, `iq3_xxs`, `iq4_xs`, `q3_K` to `q6_K`), used as they are stored.
//!
//! All of them split a row into superblocks of [`CODEBOOK_BLOCK`] weights
//! with one `f16` scale, whose weights are
//! `scale · unit · factor · level`: a signed 8-bit level per weight and a
//! small integer factor per 16 or 32 of them. `q4_K` and `q5_K` take an
//! offset per 32 weights from it. The encodings differ only in
//! how they pack levels and factors, so [`Codebook::decode`] unpacks a
//! superblock to any [`Unpack`] and the kernels need not tell them apart.

use crate::dtype::Half;
use crate::quant::{check_size, gather_rows};
use crate::storage::ByteStorage;
use crate::Result;

/// Weights per superblock.
pub const CODEBOOK_BLOCK: usize = 256;
/// Weights that share a factor in [`Levels`].
pub const FACTOR_GROUP: usize = 16;

/// Groups of 32 weights in a superblock. The loops over them index and use
/// `from_fn`, since iterators and `map` are not inlined into the kernels.
pub const GROUPS: usize = CODEBOOK_BLOCK / 32;

/// Runs the body once per group, unrolled: with a constant place for every
/// group, kernels keep their sums in registers instead of waiting for each to
/// come back from the cache.
macro_rules! each_group {
    ($i:ident => $body:block) => {
        each_group!($i => $body, 0, 1, 2, 3, 4, 5, 6, 7)
    };
    ($i:ident => $body:block, $($group:literal),+) => {
        const { assert!([$($group),+].len() == GROUPS) };
        $({
            let $i: usize = $group;
            $body
        })+
    };
}

mod encode;
mod grids;
mod linear;
mod signs;

pub use linear::{Factors, Packed};
pub use signs::Signs;

/// Levels of ggml's non-linear 4-bit codes (`iq4_nl`, `iq4_xs`).
pub const NONLINEAR_LEVELS: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// How a superblock is packed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codebook {
    Iq2Xxs,
    Iq2S,
    Iq3Xxs,
    Iq4Xs,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
}

/// What the parts of an unpacked superblock stand for, in half precision as
/// they are stored.
#[derive(Debug, Clone, Copy)]
pub struct Scales {
    /// A factor and a level of one, in [`Codebook::unit`]s.
    pub levels: u16,
    /// An offset of one, taken from the weights; zero for encodings without.
    pub offsets: u16,
}

/// An unpacked superblock, but for its scales.
#[repr(C, align(32))]
#[derive(Debug, Clone)]
pub struct Levels {
    /// The signed level of every weight, never `-128`: 8 to a word, the first
    /// in its lowest byte.
    pub levels: [u64; CODEBOOK_BLOCK / 8],
    /// The factor of every [`FACTOR_GROUP`] weights.
    pub factors: [i16; CODEBOOK_BLOCK / FACTOR_GROUP],
    /// The offset of every 32 weights, if the encoding has them.
    pub offsets: [u8; GROUPS],
    /// What to take from the stored levels of an encoding.
    pub center: i8,
}

/// Takes a superblock as [`Codebook::decode`] unpacks it, 32 weights at a
/// time, with magnitudes still in their codebooks so that vectors are loaded
/// from there: group `i` holds the weights from `32 · i` on, and `factors` those of
/// its two halves.
pub trait Unpack {
    /// Levels of `magnitudes`, none of them zero, with `signs`.
    fn signed(&mut self, i: usize, magnitudes: [&u64; 4], signs: Signs, factors: [i16; 2]);

    /// [`Self::signed`] with 4 magnitudes to a word.
    fn signed_halves(&mut self, i: usize, magnitudes: [&u32; 8], signs: Signs, factors: [i16; 2]);

    /// The [`NONLINEAR_LEVELS`] of the 16 low halves of `codes`, then of the
    /// high ones.
    fn nonlinear(&mut self, i: usize, codes: &[u8; 16], factors: [i16; 2]);

    /// The factors of all [`Self::packed`] levels, before any of these.
    /// The levels are the stored ones less `center`.
    fn factors(&mut self, factors: Factors, center: i8);

    /// The levels `packed`.
    fn packed(&mut self, i: usize, packed: &Packed<'_>);

    /// The offsets of all groups, for encodings with [`Scales::offsets`].
    fn offsets(&mut self, offsets: [u8; GROUPS]);
}

impl Levels {
    pub const ZERO: Self =
        Self { levels: [0; CODEBOOK_BLOCK / 8], factors: [0; CODEBOOK_BLOCK / FACTOR_GROUP], offsets: [0; GROUPS], center: 0 };

    /// The levels and factors of group `i`.
    #[inline(always)]
    pub fn group_mut(&mut self, i: usize) -> (&mut [u64; 4], &mut [i16; 2]) {
        (&mut self.levels.as_chunks_mut().0[i], &mut self.factors.as_chunks_mut().0[i])
    }
}

/// Unpacking on any CPU.
impl Unpack for Levels {
    #[inline(always)]
    fn signed(&mut self, i: usize, magnitudes: [&u64; 4], signs: Signs, factors: [i16; 2]) {
        let masks = signs.masks();
        // Two's complement of the masked bytes; without zeros no byte carries.
        let levels = std::array::from_fn(|k| (*magnitudes[k] ^ masks[k]).wrapping_add(masks[k] & ONES));
        let (l, f) = self.group_mut(i);
        (*l, *f) = (levels, factors);
    }

    #[inline(always)]
    fn signed_halves(&mut self, i: usize, magnitudes: [&u32; 8], signs: Signs, factors: [i16; 2]) {
        let word = |k: usize| u64::from(*magnitudes[2 * k]) | u64::from(*magnitudes[2 * k + 1]) << 32;
        let [a, b, c, d]: [u64; 4] = std::array::from_fn(word);
        self.signed(i, [&a, &b, &c, &d], signs, factors);
    }

    #[inline(always)]
    fn nonlinear(&mut self, i: usize, codes: &[u8; 16], factors: [i16; 2]) {
        let word = |k: usize, shift: u32| {
            (0..8).fold(0, |word, i| word | u64::from(NONLINEAR_LEVELS[usize::from(codes[8 * k + i] >> shift & 15)] as u8) << (8 * i))
        };
        let (l, f) = self.group_mut(i);
        (*l, *f) = ([word(0, 0), word(1, 0), word(0, 4), word(1, 4)], factors);
    }

    #[inline(always)]
    fn factors(&mut self, factors: Factors, center: i8) {
        self.factors = std::array::from_fn(|i| factors.of(i).into());
        self.center = center;
    }

    #[inline(always)]
    fn packed(&mut self, i: usize, packed: &Packed<'_>) {
        let level = |i: usize| (packed.level(i) - self.center) as u8;
        let levels = std::array::from_fn(|w| u64::from_le_bytes(std::array::from_fn(|k| level(8 * w + k))));
        *self.group_mut(i).0 = levels;
    }

    #[inline(always)]
    fn offsets(&mut self, offsets: [u8; GROUPS]) {
        self.offsets = offsets;
    }
}

/// One bit in every byte.
const ONES: u64 = 0x0101_0101_0101_0101;

/// The entries of a codebook with one byte per weight, `bits` per index.
const fn unpack<const N: usize>(packed: &[u16; N], levels: &[u8], bits: u32, weights: u32) -> [u64; N] {
    let (mut out, mut i) = ([0; N], 0);
    while i < N {
        let mut k = 0;
        while k < weights {
            let index = packed[i] >> (bits * k) & ((1 << bits) - 1);
            out[i] |= (levels[index as usize] as u64) << (8 * k);
            k += 1;
        }
        i += 1;
    }
    out
}

static IQ2_XXS: [u64; 256] = unpack(&grids::IQ2_XXS, &grids::LEVELS_2, 2, 8);
static IQ2_S: [u64; 1024] = unpack(&grids::IQ2_S, &grids::LEVELS_2, 2, 8);
static IQ3_XXS: [u32; 256] = {
    let (words, mut out, mut i) = (unpack(&grids::IQ3_XXS, &grids::LEVELS_3, 3, 4), [0; 256], 0);
    while i < 256 {
        out[i] = words[i] as u32;
        i += 1;
    }
    out
};

impl Codebook {
    pub const ALL: [Self; 8] = [Self::Iq2Xxs, Self::Iq2S, Self::Iq3Xxs, Self::Iq4Xs, Self::Q3K, Self::Q4K, Self::Q5K, Self::Q6K];

    /// Bytes per superblock.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Iq2Xxs => 66,
            Self::Iq2S => 82,
            Self::Iq3Xxs => 98,
            Self::Iq4Xs => 136,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
        }
    }

    /// Whether superblocks have offsets.
    pub const fn has_offsets(self) -> bool {
        matches!(self, Self::Q4K | Self::Q5K)
    }

    /// Whether the levels are linear in the stored numbers, so that weights
    /// of any origin have this encoding, not only those of small models.
    pub const fn is_linear(self) -> bool {
        matches!(self, Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K)
    }

    /// What a factor and a level of one stand for, in superblock scales; one
    /// for encodings with offsets.
    #[inline(always)]
    pub const fn unit(self) -> f32 {
        match self {
            Self::Iq2Xxs | Self::Iq2S => 0.125,
            Self::Iq3Xxs => 0.25,
            Self::Iq4Xs | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K => 1.0,
        }
    }

    /// Unpack a superblock into `out` and return its scales.
    ///
    /// # Panics
    /// If `block` is shorter than [`Self::block_bytes`].
    #[inline(always)]
    pub fn decode(self, block: &[u8], out: &mut impl Unpack) -> Scales {
        let block = &block[..self.block_bytes()];
        let (scale, rest) = match self {
            Self::Q3K | Self::Q6K => (&block[self.block_bytes() - 2..], block),
            _ => block.split_at(2),
        };
        let offsets = if self.has_offsets() { u16::from_le_bytes([rest[0], rest[1]]) } else { 0 };
        match self {
            Self::Iq2Xxs => decode_iq2_xxs(rest, out),
            Self::Iq2S => decode_iq2_s(rest, out),
            Self::Iq3Xxs => decode_iq3_xxs(rest, out),
            Self::Iq4Xs => decode_iq4_xs(rest, out),
            Self::Q3K => linear::decode_q3(rest, out),
            Self::Q4K => linear::decode_q45::<false>(&rest[2..], out),
            Self::Q5K => linear::decode_q45::<true>(&rest[2..], out),
            Self::Q6K => linear::decode_q6(rest, out),
        }
        Scales { levels: u16::from_le_bytes([scale[0], scale[1]]), offsets }
    }

    /// Dequantise whole superblocks.
    pub fn dequantize(self, row: &[u8], out: &mut [f32]) {
        let mut levels = Levels::ZERO;
        for (block, out) in row.chunks_exact(self.block_bytes()).zip(out.as_chunks_mut::<CODEBOOK_BLOCK>().0) {
            let scales = self.decode(block, &mut levels);
            let (unit, offset) = (Half::F16.decode(scales.levels) * self.unit(), Half::F16.decode(scales.offsets));
            let values = levels.levels.iter().flat_map(|word| word.to_le_bytes());
            for (i, (o, level)) in out.iter_mut().zip(values).enumerate() {
                let product = i32::from(level as i8) * i32::from(levels.factors[i / FACTOR_GROUP]);
                *o = unit * product as f32;
                if self.has_offsets() {
                    *o -= offset * f32::from(levels.offsets[i / 32]);
                }
            }
        }
    }
}

/// The factors by their 4 stored bits, in a table for vectors to load.
static FACTORS: [i16; 16] = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31];

/// The factor (in the 4 high bits) and signs of the 32 weights of group `i`,
/// where `word(i)` holds them.
#[inline(always)]
fn factor_and_signs<'a>(i: usize, word: impl Fn(usize) -> &'a [u8; 4]) -> (i16, Signs) {
    let pair = [word(i & !1), word(i | 1)].map(|w| u32::from_le_bytes(*w));
    (FACTORS[usize::from(word(i)[3] >> 4)], Signs::Even(pair, i % 2))
}

/// Per 32 weights: 4 codebook indices, then their factor and signs.
#[inline(always)]
fn decode_iq2_xxs(bytes: &[u8], out: &mut impl Unpack) {
    let (words, _) = bytes.as_chunks::<4>();
    each_group!(i => {
        let indices = &words[2 * i];
        let (factor, signs) = factor_and_signs(i, |i| &words[2 * i + 1]);
        out.signed(i, std::array::from_fn(|k| &IQ2_XXS[usize::from(indices[k])]), signs, [factor; 2]);
    });
}

/// 64 codebook indices, then per 32 weights their factor and signs.
#[inline(always)]
fn decode_iq3_xxs(bytes: &[u8], out: &mut impl Unpack) {
    let (indices, words) = bytes.split_at(CODEBOOK_BLOCK / 4);
    let ((indices, _), (words, _)) = (indices.as_chunks::<8>(), words.as_chunks::<4>());
    each_group!(i => {
        let (factor, signs) = factor_and_signs(i, |i| &words[i]);
        out.signed_halves(i, std::array::from_fn(|k| &IQ3_XXS[usize::from(indices[i][k])]), signs, [factor; 2]);
    });
}

/// The low 8 bits of 32 codebook indices, their signs, the 2 high bits of the
/// indices and a 4-bit factor per 16 weights.
#[inline(always)]
fn decode_iq2_s(bytes: &[u8], out: &mut impl Unpack) {
    let (indices, rest) = bytes.split_at(CODEBOOK_BLOCK / 8);
    let (signs, rest) = rest.split_at(CODEBOOK_BLOCK / 8);
    let (high, factors) = rest.split_at(GROUPS);
    each_group!(i => {
        let entry = |k: usize| &IQ2_S[usize::from(indices[4 * i + k]) | usize::from(high[i] >> (2 * k) & 3) << 8];
        let signs = Signs::Stored(signs.as_chunks().0[i]);
        let factor = |bits: u8| FACTORS[usize::from(bits & 15)];
        out.signed(i, std::array::from_fn(entry), signs, [factor(factors[i]), factor(factors[i] >> 4)]);
    });
}

/// The 2 high and 4 low bits of a signed factor per 32 weights, then 4-bit
/// indices of [`NONLINEAR_LEVELS`], 16 low halves before 16 high ones.
#[inline(always)]
fn decode_iq4_xs(bytes: &[u8], out: &mut impl Unpack) {
    let high = u16::from_le_bytes([bytes[0], bytes[1]]);
    let (low, codes) = bytes[2..].split_at(CODEBOOK_BLOCK / 64);
    let (codes, _) = codes.as_chunks::<16>();
    each_group!(i => {
        let factor = i16::from(low[i / 2] >> (4 * (i % 2)) & 15) | ((high >> (2 * i) & 3) as i16) << 4;
        out.nonlinear(i, &codes[i], [factor - 32; 2]);
    });
}

/// A row-major `[rows, cols]` matrix in one of the [`Codebook`] encodings.
#[derive(Clone, Debug)]
pub struct CodebookMatrix {
    data: ByteStorage,
    codebook: Codebook,
    rows: usize,
    cols: usize,
}

impl CodebookMatrix {
    /// A matrix over its stored superblocks; every bit pattern is valid.
    pub fn from_storage(data: ByteStorage, codebook: Codebook, rows: usize, cols: usize) -> Result<Self> {
        let row_bytes = cols.is_multiple_of(CODEBOOK_BLOCK).then_some(cols / CODEBOOK_BLOCK * codebook.block_bytes());
        check_size("codebook", (rows, cols), row_bytes, "bytes", data.len())?;
        Ok(Self { data, codebook, rows, cols })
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

    pub fn codebook(&self) -> Codebook {
        self.codebook
    }

    pub fn storage(&self) -> &ByteStorage {
        &self.data
    }

    /// The same matrix with its superblocks in `data`, a copy of its storage.
    pub fn over(&self, data: ByteStorage) -> Self {
        assert_eq!(data.len(), self.data.len(), "a copy of the storage");
        Self { data, ..*self }
    }

    /// The matrix with [`ByteStorage::into_memory`] of its superblocks.
    pub fn into_memory(self) -> Self {
        Self { data: self.data.into_memory(), ..self }
    }

    /// The superblocks of row `r`.
    #[inline]
    pub fn row(&self, r: usize) -> &[u8] {
        let n = self.cols / CODEBOOK_BLOCK * self.codebook.block_bytes();
        &self.data[r * n..(r + 1) * n]
    }

    /// The matrix of `rows` in the given order.
    pub fn take_rows(&self, rows: &[u32]) -> Self {
        Self { data: gather_rows(rows, |r| self.row(r)), rows: rows.len(), ..*self }
    }

    /// Dequantised value at `(row, col)`, as [`Self::row_f32`] gives it.
    pub fn value(&self, row: usize, col: usize) -> f32 {
        let n = self.codebook.block_bytes();
        let mut block = [0.0; CODEBOOK_BLOCK];
        self.codebook.dequantize(&self.row(row)[col / CODEBOOK_BLOCK * n..][..n], &mut block);
        block[col % CODEBOOK_BLOCK]
    }

    /// Dequantised row `r` into `out` (`out.len() >= cols`).
    pub fn row_f32(&self, r: usize, out: &mut [f32]) {
        self.codebook.dequantize(self.row(r), &mut out[..self.cols]);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::storage::crc32;

    /// `blocks` superblocks of arbitrary bits with scales of one.
    pub(crate) fn arbitrary_codebook_bytes(codebook: Codebook, blocks: usize) -> Vec<u8> {
        let mut x = 1u32;
        let mut bytes: Vec<u8> = (0..blocks * codebook.block_bytes())
            .map(|_| {
                x = x.wrapping_mul(1_103_515_245).wrapping_add(12345) & 0x7fff_ffff;
                (x >> 16) as u8
            })
            .collect();
        let scales = match codebook {
            Codebook::Q4K | Codebook::Q5K => 0..4,
            Codebook::Q3K => 108..110,
            Codebook::Q6K => 208..210,
            _ => 0..2,
        };
        bytes.chunks_exact_mut(codebook.block_bytes()).for_each(|b| b[scales.clone()].as_chunks_mut().0.fill([0, 0x3c]));
        bytes
    }

    /// Checksums of what ggml's Python package decodes from the same bytes.
    #[test]
    fn superblocks_decode_as_in_ggml() {
        for (codebook, crc) in Codebook::ALL.into_iter().zip([
            0x24a5_f818,
            0x0375_c04f,
            0x2e50_dbaf,
            0x9bae_8fd4,
            0x5ce3_3386,
            0xb780_6788,
            0x6089_fe21,
            0x1c56_de62,
        ]) {
            let mut out = vec![0.0f32; 64 * CODEBOOK_BLOCK];
            codebook.dequantize(&arbitrary_codebook_bytes(codebook, 64), &mut out);
            let bytes: Vec<u8> = out.iter().flat_map(|v| (v + 0.0).to_le_bytes()).collect();
            assert_eq!(crc32(&bytes), crc, "{codebook:?}: {:?}", &out[..4]);
        }
    }
}
