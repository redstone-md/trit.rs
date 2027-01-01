//! AVX2 products with codebook weights. Levels go from the codebook to the
//! product in vectors: read back from memory where they were written word by
//! word, every vector would wait for the words to reach the cache.

use std::arch::x86_64::*;

use super::{Input, InputBlock, InputToken, ACT_SCALES};
use crate::quant::{CodebookMatrix, Factors, Levels, Packed, Scales, Signs, Unpack, CODEBOOK_BLOCK, GROUPS, NONLINEAR_LEVELS};

/// Weights to a vector.
const LANE: usize = 32;
/// Most tokens the stored levels are unpacked for at once.
const TOKENS: usize = 64;
/// Vectors that share an activation scale.
const PER_SCALE: usize = CODEBOOK_BLOCK / ACT_SCALES / LANE;

/// The outputs from `first` on, those of every token together.
///
/// # Safety
/// The CPU must support AVX2, FMA and F16C.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn rows(x: &Input<'_>, w: &CodebookMatrix, first: usize, out: &mut [f32]) {
    match x.rows.tokens() {
        1 => rows_of::<1>(x, w, first, out),
        2 => rows_of::<2>(x, w, first, out),
        3 => rows_of::<3>(x, w, first, out),
        4 => rows_of::<4>(x, w, first, out),
        tokens => {
            for (i, col) in out.chunks_exact_mut(tokens).enumerate() {
                row_of_many(x, w, first + i, col);
            }
        }
    }
}

/// [`rows`] for as many tokens as decoding a token or checking a few guesses
/// takes, whose products are added up while the levels are in registers.
#[inline]
#[allow(clippy::needless_range_loop)] // closures are not inlined here
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn rows_of<const N: usize>(x: &Input<'_>, w: &CodebookMatrix, first: usize, out: &mut [f32]) {
    let codebook = w.codebook();
    let tokens: [InputToken<'_>; N] = std::array::from_fn(|t| x.token(t));
    let (cols, _) = out.as_chunks_mut::<N>();
    for (i, col) in cols.iter_mut().enumerate() {
        let mut totals = [Total::ZERO; N];
        for (b, block) in w.row(first + i).chunks_exact(codebook.block_bytes()).enumerate() {
            let mut products = [Products::of(tokens[0].block(b)); N];
            for t in 1..N {
                products[t].x = tokens[t].block(b);
            }
            let scales = codebook.decode(block, &mut products);
            for t in 0..N {
                totals[t].add(&products[t], scales, codebook.has_offsets());
            }
        }
        for t in 0..N {
            col[t] = totals[t].sum() * codebook.unit();
        }
    }
}

/// One of the [`rows`] for any number of tokens: levels are kept in memory and
/// give each token what [`rows_of`] gives it, bit for bit.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn row_of_many(x: &Input<'_>, w: &CodebookMatrix, j: usize, col: &mut [f32]) {
    let codebook = w.codebook();
    let mut levels = Stored(Levels::ZERO);
    for (c, col) in col.chunks_mut(TOKENS).enumerate() {
        let mut totals = [Total::ZERO; TOKENS];
        for (b, block) in w.row(j).chunks_exact(codebook.block_bytes()).enumerate() {
            let scales = codebook.decode(block, &mut levels);
            for (t, total) in totals[..col.len()].iter_mut().enumerate() {
                total.add(&levels.products(x.token(c * TOKENS + t).block(b)), scales, codebook.has_offsets());
            }
        }
        for (y, total) in col.iter_mut().zip(totals) {
            *y = total.sum() * codebook.unit();
        }
    }
}

/// The parts of [`Unpack`] in vectors. Only functions that enable AVX2 may
/// use them, which [`rows`] sees to.
mod vectors {
    use super::*;

    #[inline(always)]
    pub fn words(words: [&u64; 4]) -> __m256i {
        // SAFETY: AVX2 is enabled, see above; the loads are of a word each.
        unsafe {
            let pair = |low: &u64, high: &u64| _mm_loadh_pd(_mm_load_sd(std::ptr::from_ref(low).cast()), std::ptr::from_ref(high).cast());
            _mm256_castpd_si256(_mm256_set_m128d(pair(words[2], words[3]), pair(words[0], words[1])))
        }
    }

    #[inline(always)]
    pub fn halves(halves: [&u32; 8]) -> __m256i {
        // SAFETY: as above.
        unsafe {
            let half = |k: usize| _mm_load_ss(std::ptr::from_ref(halves[k]).cast());
            let pair = |k: usize| _mm_castps_pd(_mm_unpacklo_ps(half(k), half(k + 1)));
            let four = |k: usize| _mm_unpacklo_pd(pair(k), pair(k + 2));
            _mm256_castpd_si256(_mm256_set_m128d(four(4), four(0)))
        }
    }

    /// [`Signs::masks`].
    #[inline(always)]
    pub fn masks(signs: Signs) -> __m256i {
        // SAFETY: as above.
        unsafe {
            // The signs of 8 weights in all of their bytes.
            let bits = match signs {
                Signs::Stored(bits) => {
                    let byte_of = _mm256_set_epi64x(0x0303_0303_0303_0303, 0x0202_0202_0202_0202, 0x0101_0101_0101_0101, 0);
                    _mm256_shuffle_epi8(_mm256_set1_epi32(i32::from_le_bytes(bits)), byte_of)
                }
                Signs::Even(words, i) => {
                    // Every doubleword gets its 7 bits, those of the second
                    // group between those of the first: but for the last
                    // step, the work is the same for both and done once.
                    // The parity of the bits is that of the 4 low ones after
                    // adding the others to them.
                    let words = _mm256_set1_epi64x((u64::from(words[0]) | u64::from(words[1]) << 32) as i64);
                    let shifted = _mm256_srlv_epi64(words, _mm256_set_epi64x(21, 14, 7, 0));
                    let stored = _mm256_and_si256(shifted, _mm256_set1_epi32(127));
                    let folded = _mm256_xor_si256(stored, _mm256_srli_epi32::<4>(stored));
                    let odd = _mm_set_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0);
                    let eighth = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(odd), folded);
                    let first_of = _mm_set_epi64x(0x0808_0808_0808_0808, 0);
                    let byte_of = if i == 0 { first_of } else { _mm_set_epi64x(0x0c0c_0c0c_0c0c_0c0c, 0x0404_0404_0404_0404) };
                    _mm256_shuffle_epi8(_mm256_or_si256(stored, eighth), _mm256_broadcastsi128_si256(byte_of))
                }
            };
            let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
            _mm256_cmpeq_epi8(_mm256_and_si256(bits, bit), bit)
        }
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

    /// The levels as they are stored.
    #[inline(always)]
    pub fn packed(p: &Packed<'_>) -> __m256i {
        // SAFETY: as above; `low` and `high` have the size of a vector. The
        // shifts carry bits between bytes, which the masks remove.
        unsafe {
            // The bits `mask` of all bytes, moved by `right - left`.
            let plane = |bytes: &[u8; LANE], [right, left]: [u32; 2], mask: u8| {
                let words = _mm256_loadu_si256(bytes.as_ptr().cast());
                let by = |shift: u32| _mm_cvtsi32_si128(shift as i32);
                let moved =
                    if right >= left { _mm256_srl_epi16(words, by(right - left)) } else { _mm256_sll_epi16(words, by(left - right)) };
                _mm256_and_si256(moved, _mm256_set1_epi8(mask as i8))
            };
            let low = plane(p.low, [p.low_shift, 0], p.low_mask());
            if p.high_mask == 0 {
                return low;
            }
            _mm256_or_si256(low, plane(p.high, [p.high_shift, p.low_bits], p.high_mask << p.low_bits))
        }
    }

    /// The factor of every 16 weights.
    #[inline(always)]
    pub fn all_factors(factors: Factors) -> __m256i {
        // SAFETY: as above.
        unsafe {
            _mm256_cvtepi8_epi16(match factors {
                Factors::By16([low, high]) => _mm_set_epi64x(high as i64, low as i64),
                Factors::By32(word) => {
                    let bytes = _mm_cvtsi64_si128(word as i64);
                    _mm_unpacklo_epi8(bytes, bytes)
                }
            })
        }
    }

    /// The factors `2 · i` and `2 · i + 1` of a half's 8, which are in both
    /// lanes, all over a lane each.
    #[inline(always)]
    pub fn spread(half: __m256i, i: usize) -> __m256i {
        let place = |k: usize| (0x0100 + 0x0202 * k) as i16;
        // SAFETY: as above.
        unsafe { _mm256_shuffle_epi8(half, _mm256_set_m128i(_mm_set1_epi16(place(2 * i + 1)), _mm_set1_epi16(place(2 * i)))) }
    }

    #[inline(always)]
    pub fn factors([low, high]: [i16; 2]) -> __m256i {
        // SAFETY: as above.
        unsafe { _mm256_set_m128i(_mm_set1_epi16(high), _mm_set1_epi16(low)) }
    }
}

/// The products of a token, added up as the levels are unpacked.
#[derive(Clone, Copy)]
struct Products<'a> {
    x: InputBlock<'a>,
    sums: [__m256i; ACT_SCALES],
    /// The factors under every scale, in both lanes, if given for all levels.
    factors: [__m256i; ACT_SCALES],
    offsets: [u8; GROUPS],
}

impl<'a> Products<'a> {
    #[inline(always)]
    fn of(x: InputBlock<'a>) -> Self {
        // SAFETY: only `rows`, which enables AVX2, uses `Products`.
        let zero = unsafe { [_mm256_setzero_si256(); ACT_SCALES] };
        Self { x, sums: zero, factors: zero, offsets: [0; GROUPS] }
    }

    /// The activations of group `i`.
    #[inline(always)]
    fn activations(&self, i: usize) -> __m256i {
        // SAFETY: as above; a chunk has the size of a vector.
        unsafe { _mm256_loadu_si256(self.x.x.as_chunks::<LANE>().0[i].as_ptr().cast()) }
    }

    /// Add `factors · magnitudes · x`, the signs of the levels being in `x`.
    #[inline(always)]
    fn add(&mut self, i: usize, magnitudes: __m256i, x: __m256i, factors: __m256i) {
        let sum = &mut self.sums[i / PER_SCALE];
        // Neither side holds -128, so a pair sums to at most 2 · 127².
        // SAFETY: as above.
        unsafe {
            let pairs = _mm256_maddubs_epi16(magnitudes, x);
            *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(pairs, factors));
        }
    }

    /// Add `factors · levels · x`.
    #[inline(always)]
    fn add_levels(&mut self, i: usize, levels: __m256i, factors: __m256i) {
        // SAFETY: as above.
        let (magnitudes, x) = unsafe { (_mm256_abs_epi8(levels), _mm256_sign_epi8(self.activations(i), levels)) };
        self.add(i, magnitudes, x, factors);
    }

    /// The factors of group `i` among those it was [started](Self::start) with.
    #[inline(always)]
    fn factors_of(&self, i: usize) -> __m256i {
        vectors::spread(self.factors[i / PER_SCALE], i % PER_SCALE)
    }

    /// Take the factors of levels stored larger by `center`.
    #[inline(always)]
    fn start(&mut self, factors: __m256i, center: i8) {
        // SAFETY: as above; the sums have the size of a vector.
        unsafe {
            self.factors = [_mm256_permute2x128_si256::<0>(factors, factors), _mm256_permute2x128_si256::<0x11>(factors, factors)];
            if center != 0 {
                // The products of the stored levels, which have no signs,
                // are too large by those of the center.
                let products = _mm256_madd_epi16(factors, _mm256_loadu_si256(self.x.sums.as_ptr().cast()));
                let excess = _mm256_mullo_epi32(products, _mm256_set1_epi32(-i32::from(center)));
                self.sums = [_mm256_castsi256_si128(excess), _mm256_extracti128_si256::<1>(excess)].map(|s| _mm256_zextsi128_si256(s));
            }
        }
    }
}

/// The sum of the products of superblocks, spread over the lanes.
#[derive(Clone, Copy)]
struct Total(__m256);

impl Total {
    // SAFETY: only `rows`, which enables AVX2, FMA and F16C, uses `Total`.
    const ZERO: Self = Self(unsafe { std::mem::zeroed() });

    #[inline(always)]
    fn add(&mut self, products: &Products<'_>, scales: Scales, has_offsets: bool) {
        let x = products.x;
        // SAFETY: as above; the offsets have 8 bytes and the sums 32.
        unsafe {
            let scales = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(scales.levels) | i32::from(scales.offsets) << 16));
            let level = _mm256_broadcastss_ps(scales);
            for (sums, scale) in products.sums.iter().zip(x.scales) {
                self.0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(*sums), _mm256_set1_ps(*scale)), level, self.0);
            }
            if has_offsets {
                let offsets = _mm_cvtsi64_si128(i64::from_le_bytes(products.offsets));
                let offsets = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(offsets, offsets));
                let sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(offsets, _mm256_loadu_si256(x.sums.as_ptr().cast())));
                let [low, high] = x.scales.map(|scale| _mm_set1_ps(scale));
                let sums = _mm256_mul_ps(sums, _mm256_set_m128(high, low));
                self.0 = _mm256_fnmadd_ps(sums, _mm256_broadcastss_ps(_mm_movehdup_ps(scales)), self.0);
            }
        }
    }

    #[inline(always)]
    fn sum(self) -> f32 {
        // SAFETY: as above.
        unsafe {
            let s = _mm_add_ps(_mm256_castps256_ps128(self.0), _mm256_extractf128_ps(self.0, 1));
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
        }
    }
}

/// The levels are unpacked once for all tokens. The loops index, since
/// closures are not inlined into [`rows`].
#[allow(clippy::needless_range_loop)]
impl<const N: usize> Unpack for [Products<'_>; N] {
    #[inline(always)]
    fn signed(&mut self, i: usize, magnitudes: [&u64; 4], signs: Signs, factors: [i16; 2]) {
        let (magnitudes, masks, factors) = (vectors::words(magnitudes), vectors::masks(signs), vectors::factors(factors));
        for t in 0..N {
            self[t].add(i, magnitudes, vectors::negated(self[t].activations(i), masks), factors);
        }
    }

    #[inline(always)]
    fn signed_halves(&mut self, i: usize, magnitudes: [&u32; 8], signs: Signs, factors: [i16; 2]) {
        let (magnitudes, masks, factors) = (vectors::halves(magnitudes), vectors::masks(signs), vectors::factors(factors));
        for t in 0..N {
            self[t].add(i, magnitudes, vectors::negated(self[t].activations(i), masks), factors);
        }
    }

    #[inline(always)]
    fn nonlinear(&mut self, i: usize, codes: &[u8; 16]) {
        let levels = vectors::nonlinear(codes);
        let factors = self[0].factors_of(i);
        for t in 0..N {
            self[t].add_levels(i, levels, factors);
        }
    }

    #[inline(always)]
    fn factors(&mut self, factors: Factors, center: i8) {
        let factors = vectors::all_factors(factors);
        for t in 0..N {
            self[t].start(factors, center);
        }
    }

    #[inline(always)]
    fn packed(&mut self, i: usize, packed: &Packed<'_>) {
        let (levels, factors) = (vectors::packed(packed), self[0].factors_of(i));
        for t in 0..N {
            self[t].add(i, levels, self[t].activations(i), factors);
        }
    }

    #[inline(always)]
    fn offsets(&mut self, offsets: [u8; GROUPS]) {
        for t in 0..N {
            self[t].offsets = offsets;
        }
    }
}

/// Levels kept for the products of several tokens, packed ones as they are
/// stored: larger by the center.
struct Stored(Levels);

impl Stored {
    #[inline(always)]
    fn store(&mut self, i: usize, levels: __m256i) {
        // SAFETY: only `rows`, which enables AVX2, uses `Stored`; a group has
        // the size of a vector.
        unsafe { _mm256_storeu_si256(self.0.group_mut(i).0.as_mut_ptr().cast(), levels) };
    }

    /// The products with one token.
    #[inline(always)]
    fn products<'a>(&self, x: InputBlock<'a>) -> Products<'a> {
        let mut products = Products::of(x);
        products.offsets = self.0.offsets;
        let ((levels, _), (factors, _)) = (self.0.levels.as_chunks::<4>(), self.0.factors.as_chunks::<2>());
        // SAFETY: as in `store`; the factors have the size of a vector.
        products.start(unsafe { _mm256_loadu_si256(self.0.factors.as_ptr().cast()) }, self.0.center);
        for i in 0..CODEBOOK_BLOCK / LANE {
            // SAFETY: as in `store`.
            let levels = unsafe { _mm256_loadu_si256(levels[i].as_ptr().cast()) };
            products.add_levels(i, levels, vectors::factors(factors[i]));
        }
        products
    }
}

impl Unpack for Stored {
    #[inline(always)]
    fn signed(&mut self, i: usize, magnitudes: [&u64; 4], signs: Signs, factors: [i16; 2]) {
        self.store(i, vectors::negated(vectors::words(magnitudes), vectors::masks(signs)));
        *self.0.group_mut(i).1 = factors;
    }

    #[inline(always)]
    fn signed_halves(&mut self, i: usize, magnitudes: [&u32; 8], signs: Signs, factors: [i16; 2]) {
        self.store(i, vectors::negated(vectors::halves(magnitudes), vectors::masks(signs)));
        *self.0.group_mut(i).1 = factors;
    }

    #[inline(always)]
    fn nonlinear(&mut self, i: usize, codes: &[u8; 16]) {
        self.store(i, vectors::nonlinear(codes));
    }

    #[inline(always)]
    fn factors(&mut self, factors: Factors, center: i8) {
        self.0.center = center;
        // SAFETY: as in `store`.
        unsafe { _mm256_storeu_si256(self.0.factors.as_mut_ptr().cast(), vectors::all_factors(factors)) };
    }

    #[inline(always)]
    fn packed(&mut self, i: usize, packed: &Packed<'_>) {
        self.store(i, vectors::packed(packed));
    }

    #[inline(always)]
    fn offsets(&mut self, offsets: [u8; GROUPS]) {
        self.0.offsets = offsets;
    }
}
