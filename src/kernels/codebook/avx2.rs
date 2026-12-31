//! AVX2 products with codebook weights. Levels go from the codebook to the
//! product in vectors: read back from memory where they were written word by
//! word, every vector would wait for the words to reach the cache.

use std::arch::x86_64::*;

use super::{row_with, ACT_SCALES};
use crate::kernels::ternary::QuantizedRows;
use crate::quant::{CodebookMatrix, Levels, Unpack, CODEBOOK_BLOCK, NONLINEAR_LEVELS};

/// Weights to a vector.
const LANE: usize = 32;
/// Vectors that share an activation scale.
const PER_SCALE: usize = CODEBOOK_BLOCK / ACT_SCALES / LANE;

/// Output `j` of every token.
///
/// # Safety
/// The CPU must support AVX2, FMA and F16C.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn row(x: &QuantizedRows, w: &CodebookMatrix, j: usize, col: &mut [f32]) {
    let [y] = col else {
        return row_with(x, w, j, col, Stored(Levels::ZERO), |levels, x, scales| levels.dot(x, scales));
    };
    let codebook = w.codebook();
    let ((inputs, _), (scales, _)) = (x.padded_row(0).as_chunks(), x.scales_of(0).as_chunks());
    *y = 0.0;
    for (b, block) in w.row(j).chunks_exact(codebook.block_bytes()).enumerate() {
        let mut products = Products::of(&inputs[b]);
        *y += codebook.decode(block, &mut products) * products.total(&scales[b]);
    }
}

/// The parts of [`Unpack`] in vectors. Only functions that enable AVX2 may
/// use them, which [`row`] sees to.
mod vectors {
    use super::*;

    #[inline(always)]
    pub fn words([a, b, c, d]: [u64; 4]) -> __m256i {
        // SAFETY: AVX2 is enabled, see above.
        unsafe { _mm256_set_epi64x(d as i64, c as i64, b as i64, a as i64) }
    }

    #[inline(always)]
    pub fn halves([a, b, c, d, e, f, g, h]: [u32; 8]) -> __m256i {
        // SAFETY: as above.
        unsafe { _mm256_set_epi32(h as i32, g as i32, f as i32, e as i32, d as i32, c as i32, b as i32, a as i32) }
    }

    /// `x` with the bytes negated whose `masks` are set.
    #[inline(always)]
    pub fn negated(x: __m256i, masks: __m256i) -> __m256i {
        // SAFETY: as above.
        unsafe { _mm256_sub_epi8(_mm256_xor_si256(x, masks), masks) }
    }

    /// The levels of 16 codes in the low halves of `codes`, then of 16 in
    /// the high ones.
    #[inline(always)]
    pub fn nonlinear(codes: &[u8; 16]) -> __m256i {
        // SAFETY: as above; `codes` and the table have 16 bytes.
        unsafe {
            let codes = _mm_loadu_si128(codes.as_ptr().cast());
            let codes = _mm256_set_m128i(_mm_srli_epi16::<4>(codes), codes);
            let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(NONLINEAR_LEVELS.as_ptr().cast()));
            _mm256_shuffle_epi8(table, _mm256_and_si256(codes, _mm256_set1_epi8(15)))
        }
    }

    #[inline(always)]
    pub fn factors([low, high]: [i16; 2]) -> __m256i {
        // SAFETY: as above.
        unsafe { _mm256_set_m128i(_mm_set1_epi16(high), _mm_set1_epi16(low)) }
    }
}

/// The products of one token, added up as the levels are unpacked.
struct Products<'a> {
    x: &'a [i8; CODEBOOK_BLOCK],
    sums: [__m256i; ACT_SCALES],
}

impl<'a> Products<'a> {
    #[inline(always)]
    fn of(x: &'a [i8; CODEBOOK_BLOCK]) -> Self {
        // SAFETY: only `row`, which enables AVX2, uses `Products`.
        Self { x, sums: unsafe { [_mm256_setzero_si256(); ACT_SCALES] } }
    }

    /// The activations of group `i`.
    #[inline(always)]
    fn activations(&self, i: usize) -> __m256i {
        // SAFETY: as above; a chunk has the size of a vector.
        unsafe { _mm256_loadu_si256(self.x.as_chunks::<LANE>().0[i].as_ptr().cast()) }
    }

    /// Add `factors · magnitudes · x`, the signs of the levels being in `x`.
    #[inline(always)]
    fn add(&mut self, i: usize, magnitudes: __m256i, x: __m256i, factors: [i16; 2]) {
        let sum = &mut self.sums[i / PER_SCALE];
        // Neither side holds -128, so a pair sums to at most 2 · 127².
        // SAFETY: as above.
        unsafe {
            let pairs = _mm256_maddubs_epi16(magnitudes, x);
            *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(pairs, vectors::factors(factors)));
        }
    }

    /// Add `factors · levels · x`.
    #[inline(always)]
    fn add_levels(&mut self, i: usize, levels: __m256i, factors: [i16; 2]) {
        // SAFETY: as above.
        let (magnitudes, x) = unsafe { (_mm256_abs_epi8(levels), _mm256_sign_epi8(self.activations(i), levels)) };
        self.add(i, magnitudes, x, factors);
    }

    #[inline(always)]
    fn total(&self, scales: &[f32; ACT_SCALES]) -> f32 {
        // SAFETY: as above, and `row` enables FMA.
        unsafe {
            let mut total = _mm256_setzero_ps();
            for half in 0..ACT_SCALES {
                total = _mm256_fmadd_ps(_mm256_cvtepi32_ps(self.sums[half]), _mm256_set1_ps(scales[half]), total);
            }
            let s = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
        }
    }
}

impl Unpack for Products<'_> {
    #[inline(always)]
    fn signed(&mut self, i: usize, magnitudes: [u64; 4], masks: [u64; 4], factors: [i16; 2]) {
        let x = vectors::negated(self.activations(i), vectors::words(masks));
        self.add(i, vectors::words(magnitudes), x, factors);
    }

    #[inline(always)]
    fn signed_halves(&mut self, i: usize, magnitudes: [u32; 8], masks: [u64; 4], factors: [i16; 2]) {
        let x = vectors::negated(self.activations(i), vectors::words(masks));
        self.add(i, vectors::halves(magnitudes), x, factors);
    }

    #[inline(always)]
    fn nonlinear(&mut self, i: usize, codes: &[u8; 16], factors: [i16; 2]) {
        self.add_levels(i, vectors::nonlinear(codes), factors);
    }
}

/// Levels kept for the products of several tokens.
struct Stored(Levels);

impl Stored {
    #[inline(always)]
    fn store(&mut self, i: usize, levels: __m256i, factors: [i16; 2]) {
        let (l, f) = self.0.group_mut(i);
        // SAFETY: only `row`, which enables AVX2, uses `Stored`; a group has
        // the size of a vector.
        unsafe { _mm256_storeu_si256(l.as_mut_ptr().cast(), levels) };
        *f = factors;
    }

    /// The products with one token.
    #[inline(always)]
    fn dot(&self, x: &[i8; CODEBOOK_BLOCK], scales: &[f32; ACT_SCALES]) -> f32 {
        let mut products = Products::of(x);
        let ((levels, _), (factors, _)) = (self.0.levels.as_chunks::<4>(), self.0.factors.as_chunks::<2>());
        for i in 0..CODEBOOK_BLOCK / LANE {
            // SAFETY: as in `store`.
            let levels = unsafe { _mm256_loadu_si256(levels[i].as_ptr().cast()) };
            products.add_levels(i, levels, factors[i]);
        }
        products.total(scales)
    }
}

impl Unpack for Stored {
    #[inline(always)]
    fn signed(&mut self, i: usize, magnitudes: [u64; 4], masks: [u64; 4], factors: [i16; 2]) {
        self.store(i, vectors::negated(vectors::words(magnitudes), vectors::words(masks)), factors);
    }

    #[inline(always)]
    fn signed_halves(&mut self, i: usize, magnitudes: [u32; 8], masks: [u64; 4], factors: [i16; 2]) {
        self.store(i, vectors::negated(vectors::halves(magnitudes), vectors::words(masks)), factors);
    }

    #[inline(always)]
    fn nonlinear(&mut self, i: usize, codes: &[u8; 16], factors: [i16; 2]) {
        self.store(i, vectors::nonlinear(codes), factors);
    }
}
