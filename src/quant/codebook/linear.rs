//! Unpacking of ggml's K-quants of 3 to 6 bits (`q3_K` to `q6_K`),
//! whose levels are the stored numbers themselves.

use super::{Unpack, CODEBOOK_BLOCK, FACTOR_GROUP, GROUPS, ONES};

/// The signed factors of a superblock, a byte each.
#[derive(Clone, Copy)]
pub enum Factors {
    /// Of every 16 weights.
    By16([u64; 2]),
    /// Of every 32 weights.
    By32(u64),
}

impl Factors {
    /// The factor of the weights from `16 · i` on.
    #[inline(always)]
    pub fn of(self, i: usize) -> i8 {
        match self {
            Self::By16(words) => (words[i / 8] >> (8 * (i % 8))) as i8,
            Self::By32(word) => (word >> (8 * (i / 2))) as i8,
        }
    }

    #[inline(always)]
    fn from_bytes(bytes: &[u8; CODEBOOK_BLOCK / FACTOR_GROUP]) -> Self {
        let (words, _) = bytes.as_chunks();
        Self::By16([u64::from_le_bytes(words[0]), u64::from_le_bytes(words[1])])
    }
}

/// 32 levels of up to 6 bits: `low_bits` from the bytes of `low`, the others
/// from the bits `high_mask << high_shift` of `high`.
pub struct Packed<'a> {
    pub low: &'a [u8; 32],
    pub low_shift: u32,
    pub low_bits: u32,
    pub high: &'a [u8; 32],
    pub high_shift: u32,
    pub high_mask: u8,
}

impl Packed<'_> {
    #[inline(always)]
    pub fn low_mask(&self) -> u8 {
        (1 << self.low_bits) - 1
    }

    /// Level `i` as it is stored, with `center`.
    #[inline(always)]
    pub fn level(&self, i: usize) -> i8 {
        let high = self.high[i] >> self.high_shift & self.high_mask;
        (self.low[i] >> self.low_shift & self.low_mask() | high << self.low_bits) as i8
    }
}

/// The 6-bit factors and offsets of the 8 groups, 4 to a word.
#[inline(always)]
fn factors_and_offsets(bytes: &[u8]) -> [u64; 2] {
    const LOW_6: u32 = 0x3f3f_3f3f;
    const LOW_4: u32 = 0x0f0f_0f0f;
    const LOW_2: u32 = 0x0303_0303;
    let (words, _) = bytes.as_chunks::<4>();
    let word = |i: usize| u32::from_le_bytes(words[i]);
    let (a, b, c) = (word(0), word(1), word(2));
    let join = |low: u32, high: u32| u64::from(low & LOW_6) | u64::from(high) << 32;
    [join(a, c & LOW_4 | (a >> 6 & LOW_2) << 4), join(b, c >> 4 & LOW_4 | (b >> 6 & LOW_2) << 4)]
}

/// Factors of 6 bits in the bytes of `biased`, less 32.
#[inline(always)]
fn unbiased(biased: u64) -> u64 {
    const HIGHEST: u64 = 0x80 * ONES;
    // No byte borrows from the next with its highest bit set.
    ((biased | HIGHEST) - 32 * ONES) ^ HIGHEST
}

/// The factors of 8 groups, less 32, from their 2 high and 4 low bits, which
/// follow each other.
#[inline(always)]
pub(super) fn split_factors(high: [u8; 2], low: [u8; 4]) -> Factors {
    // Move the upper half of the fields up until each has a byte.
    let low = u64::from(u32::from_le_bytes(low));
    let low = (low | low << 16) & 0x0000_ffff_0000_ffff;
    let low = (low | low << 8) & 0x00ff_00ff_00ff_00ff;
    let low = (low | low << 4) & (15 * ONES);
    let high = u64::from(u16::from_le_bytes(high));
    let high = (high | high << 24) & 0x0000_00ff_0000_00ff;
    let high = (high | high << 12) & 0x000f_000f_000f_000f;
    let high = (high | high << 6) & (3 * ONES);
    Factors::By32(unbiased(low | high << 4))
}

/// The 4 low bits of 16 factors, then their 2 high bits, both spread over the
/// bytes, less 32.
#[inline(always)]
fn q3_factors(bytes: &[u8]) -> Factors {
    let low = u64::from_le_bytes(std::array::from_fn(|i| bytes[i]));
    let high = u64::from(u32::from_le_bytes(std::array::from_fn(|i| bytes[8 + i])));
    let word = |i: u32| {
        let high = high >> (4 * i) | high >> (4 * i + 2) << 32;
        unbiased(low >> (4 * i) & (15 * ONES) | (high & (3 * ONES)) << 4)
    };
    Factors::By16([word(0), word(1)])
}

/// The high bits of the levels, a bit of every byte per group, their 2 low
/// bits per 128 weights, then the 4 low and 2 high bits of a signed factor per
/// 16 weights.
#[inline(always)]
pub(super) fn decode_q3(bytes: &[u8], out: &mut impl Unpack) {
    let (planes, _) = bytes.as_chunks::<32>();
    out.factors(q3_factors(&bytes[CODEBOOK_BLOCK * 3 / 8..]), 4);
    each_group!(i => {
        let levels = Packed {
            low: &planes[1 + i / 4],
            low_shift: 2 * (i % 4) as u32,
            low_bits: 2,
            high: &planes[0],
            high_shift: i as u32,
            high_mask: 1,
        };
        out.packed(i, &levels);
    });
}

/// The factors and offsets of 8 groups, the fifth bits of the levels if they
/// have `HIGH` ones, a bit of every byte per group, then their low 4 bits.
#[inline(always)]
pub(super) fn decode_q45<const HIGH: bool>(bytes: &[u8], out: &mut impl Unpack) {
    let (header, rest) = bytes.split_at(12);
    let [factors, offsets] = factors_and_offsets(header);
    out.factors(Factors::By32(factors), 0);
    out.offsets(offsets.to_le_bytes());
    let (planes, _) = rest.as_chunks::<32>();
    each_group!(i => {
        let levels = Packed {
            low: &planes[usize::from(HIGH) + i / 2],
            low_shift: 4 * (i % 2) as u32,
            low_bits: 4,
            high: &planes[0],
            high_shift: i as u32,
            high_mask: u8::from(HIGH),
        };
        out.packed(i, &levels);
    });
}

/// Per 128 weights the low 4 bits of the levels, then the 2 high bits of all
/// of them and a signed factor per 16.
#[inline(always)]
pub(super) fn decode_q6(bytes: &[u8], out: &mut impl Unpack) {
    let (planes, _) = bytes.as_chunks::<32>();
    out.factors(Factors::from_bytes(&bytes[CODEBOOK_BLOCK * 3 / 4..].as_chunks().0[0]), 32);
    each_group!(i => {
        let (half, quarter) = (i / 4, i % 4);
        let levels = Packed {
            low: &planes[2 * half + quarter % 2],
            low_shift: 4 * (quarter / 2) as u32,
            low_bits: 4,
            high: &planes[4 + half],
            high_shift: 2 * quarter as u32,
            high_mask: 3,
        };
        out.packed(i, &levels);
    });
}
