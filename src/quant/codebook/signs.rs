//! The signs of a group of weights, as encodings store them.

/// The signs of 32 weights, a set bit for a negative one.
#[derive(Clone, Copy)]
pub enum Signs {
    /// A byte per 8 weights.
    Stored([u8; 4]),
    /// The low 7 bits per 8 weights: the eighth makes the number of set bits
    /// even.
    Even([u32; 2], usize),
}

impl Signs {
    /// A byte per weight, `0xff` for the negative ones.
    #[inline(always)]
    pub fn masks(self) -> [u64; 4] {
        match self {
            Self::Stored(bits) => std::array::from_fn(|k| SIGNS[usize::from(bits[k])]),
            Self::Even(words, i) => std::array::from_fn(|k| EVEN_SIGNS[(words[i] >> (7 * k) & 127) as usize]),
        }
    }
}

/// `0xff` in the bytes whose bit is set in `bits`.
const fn mask_of(bits: u8) -> u64 {
    let (mut mask, mut i) = (0, 0);
    while i < 8 {
        if bits >> i & 1 == 1 {
            mask |= 0xff << (8 * i);
        }
        i += 1;
    }
    mask
}

/// The sign masks of 8 weights by their sign bits.
const SIGNS: [u64; 256] = {
    let (mut out, mut i) = ([0; 256], 0);
    while i < 256 {
        out[i] = mask_of(i as u8);
        i += 1;
    }
    out
};

/// [`SIGNS`] for 7 stored bits: the eighth makes the number of set bits even.
const EVEN_SIGNS: [u64; 128] = {
    let (mut out, mut i) = ([0; 128], 0);
    while i < 128 {
        out[i] = mask_of(i as u8 | ((i as u8).count_ones() as u8 & 1) << 7);
        i += 1;
    }
    out
};
