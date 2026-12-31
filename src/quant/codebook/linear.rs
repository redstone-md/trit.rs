//! Unpacking of ggml's K-quants of 3 to 6 bits (`q3_K` to `q6_K`),
//! whose levels are the stored numbers themselves.

use super::{Unpack, CODEBOOK_BLOCK, GROUPS};

/// 32 levels of up to 6 bits: `low_bits` from the bytes of `low`, the others
/// from the bits `high_mask << high_shift` of `high`, less `center`.
pub struct Packed<'a> {
    pub low: &'a [u8; 32],
    pub low_shift: u32,
    pub low_bits: u32,
    pub high: &'a [u8; 32],
    pub high_shift: u32,
    pub high_mask: u8,
    pub center: i8,
}

impl Packed<'_> {
    #[inline(always)]
    pub fn low_mask(&self) -> u8 {
        (1 << self.low_bits) - 1
    }

    #[inline(always)]
    pub fn level(&self, i: usize) -> i8 {
        let high = self.high[i] >> self.high_shift & self.high_mask;
        (self.low[i] >> self.low_shift & self.low_mask() | high << self.low_bits) as i8 - self.center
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

/// The high bits of the levels, a bit of every byte per group, their 2 low
/// bits per 128 weights, then the 4 low and 2 high bits of a signed factor per
/// 16 weights.
#[inline(always)]
pub(super) fn decode_q3(bytes: &[u8], out: &mut impl Unpack) {
    let (planes, _) = bytes.as_chunks::<32>();
    let factors = &bytes[CODEBOOK_BLOCK * 3 / 8..];
    let factor = |g: usize| {
        let (low, high) = (factors[g % 8] >> (4 * (g / 8)) & 15, factors[8 + g % 4] >> (2 * (g / 4)) & 3);
        i16::from(low | high << 4) - 32
    };
    each_group!(i => {
        let levels = Packed {
            low: &planes[1 + i / 4],
            low_shift: 2 * (i % 4) as u32,
            low_bits: 2,
            high: &planes[0],
            high_shift: i as u32,
            high_mask: 1,
            center: 4,
        };
        out.packed(i, &levels, [factor(2 * i), factor(2 * i + 1)]);
    });
}

/// The factors and offsets of 8 groups, the fifth bits of the levels if they
/// have `HIGH` ones, a bit of every byte per group, then their low 4 bits.
#[inline(always)]
pub(super) fn decode_q45<const HIGH: bool>(bytes: &[u8], out: &mut impl Unpack) {
    let (header, rest) = bytes.split_at(12);
    let [factors, offsets] = factors_and_offsets(header);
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
            center: 0,
        };
        out.packed(i, &levels, [(factors >> (8 * i)) as i16 & 63; 2]);
    });
}

/// Per 128 weights the low 4 bits of the levels, then the 2 high bits of all
/// of them and a signed factor per 16.
#[inline(always)]
pub(super) fn decode_q6(bytes: &[u8], out: &mut impl Unpack) {
    let (planes, _) = bytes.as_chunks::<32>();
    let factors = &bytes[CODEBOOK_BLOCK * 3 / 4..];
    each_group!(i => {
        let (half, quarter) = (i / 4, i % 4);
        let levels = Packed {
            low: &planes[2 * half + quarter % 2],
            low_shift: 4 * (quarter / 2) as u32,
            low_bits: 4,
            high: &planes[4 + half],
            high_shift: 2 * quarter as u32,
            high_mask: 3,
            center: 32,
        };
        out.packed(i, &levels, [i16::from(factors[2 * i] as i8), i16::from(factors[2 * i + 1] as i8)]);
    });
}
