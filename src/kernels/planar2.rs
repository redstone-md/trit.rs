//! Tile kernels of the int8 × [`TernaryLayout::Planar2`] product: one packed
//! weight row against a tile of up to [`MAX_TILE`] tokens.
//!
//! Every 32-byte block (128 weights) is unpacked into four vectors of codes
//! `w + 1 ∈ {0, 1, 2}` once and multiplied with the activations of every
//! token of the tile while the codes stay in registers, so a batch of a few
//! tokens (speculative verification, prefill chunks) costs little more than
//! one token in unpacking and weight traffic. A single token is a tile of one.
//!
//! Every row reads the activations of all its tokens again, so they must
//! stay in L1D. A batch too large for it (four tokens of the 17408 columns of
//! a 27B MLP down projection take 68 KiB) goes through the rows in column
//! [`chunks`] instead, which needs no change of arithmetic: [`sums`] adds to
//! its integer outputs, and [`scaled`] carries its vector accumulators across
//! calls as [`Partial`] sums, reduced once by [`finish`]. A token therefore
//! gets the same result whatever batch it is in.
//!
//! Two forms cover both scaling modes:
//!
//! * [`sums`] — `Σ code · x` over the whole row for every token, for one scale
//!   per token and matrix (the caller subtracts `Σ x` and scales);
//! * [`scaled`] — `Σ_b s_w(b) · (s_x(t, b) · Σ_{i ∈ b} code · x − o(t, b))`
//!   with weight and activation scales per 128-element block, where the
//!   activation offset `o = s_x · Σ_{i ∈ b} x` removes the `+1` of the codes.
//!
//! The per-block scale work is vectorised over groups of blocks: one multiply
//! of the weight and activation scale vectors and one fused offset
//! subtraction per group and token. NEON then gathers the sums of four blocks
//! into one vector with pairwise adds (one convert and one multiply-add per
//! four blocks, as the Cortex-A76 converts on one pipe only); AVX2 converts
//! the lanes of every block and adds them with a broadcast scale.
//!
//! [`TernaryLayout::Planar2`]: crate::quant::TernaryLayout::Planar2

use std::ops::Range;

use super::ternary::Isa;
use crate::quant::{PLANAR_BLOCK, PLANAR_BLOCK_BYTES};

/// Most tokens per tile: four keep every accumulator of the NEON and AVX2
/// kernels in registers (larger tiles spill and cost more per token).
pub const MAX_TILE: usize = 4;
/// Per-block scale arrays ([`ScaledToken`], weight scales) are padded with
/// zeros to a multiple of this many blocks, so kernels load whole vectors.
pub const SCALE_PAD: usize = 8;

/// Blocks (128 columns) per column chunk: the activations of four tokens over
/// one chunk take 24 KiB, half of a 48 KiB L1D. A multiple of [`SCALE_PAD`]
/// and of the block groups of every kernel, so that a chunk boundary never
/// splits a group.
pub const CHUNK_BLOCKS: usize = 48;
const _: () = assert!(CHUNK_BLOCKS.is_multiple_of(SCALE_PAD));

/// Column chunks of a row of `blocks` blocks, as block ranges.
pub fn chunks(blocks: usize) -> impl Iterator<Item = Range<usize>> {
    (0..blocks).step_by(CHUNK_BLOCKS).map(move |b| b..blocks.min(b + CHUNK_BLOCKS))
}

/// Vector lanes of a token's running [`scaled`] sum (lanes a kernel does not
/// use stay zero); start from zeros and reduce with [`finish`].
pub type Partial = [f32; 8];

/// The sum of a [`Partial`].
pub fn finish(partial: &Partial) -> f32 {
    partial.iter().sum()
}

/// Block-scaled operands of one token of a tile.
#[derive(Clone, Copy, Debug)]
pub struct ScaledToken<'a> {
    /// Int8 levels, zero padded to whole blocks.
    pub x: &'a [i8],
    /// Activation scale of every block, padded to [`SCALE_PAD`].
    pub scales: &'a [f32],
    /// `scale · Σ x` of every block, padded likewise.
    pub offsets: &'a [f32],
}

impl<'a> ScaledToken<'a> {
    /// The operands from block `first` on (a multiple of [`SCALE_PAD`]).
    pub fn from_block(self, first: usize) -> Self {
        debug_assert_eq!(first % SCALE_PAD, 0, "chunks start at whole scale vectors");
        Self { x: &self.x[first * PLANAR_BLOCK..], scales: &self.scales[first..], offsets: &self.offsets[first..] }
    }
}

/// Split `tokens` into tiles of at most [`MAX_TILE`] tokens of near-equal
/// size; yields `(first token, tokens in the tile)`.
pub fn tiles(tokens: usize) -> impl Iterator<Item = (usize, usize)> {
    let count = tokens.div_ceil(MAX_TILE).max(1);
    let (base, extra) = (tokens / count, tokens % count);
    (0..count).scan(0, move |first, i| {
        let n = base + usize::from(i < extra);
        let tile = (*first, n);
        *first += n;
        Some(tile)
    })
}

/// Call `$f::<T>(args)` with the run-time tile size `$n` as a constant `T`.
macro_rules! with_tile {
    ($n:expr, $f:ident($($arg:expr),*)) => {
        match $n {
            1 => $f::<1>($($arg),*),
            2 => $f::<2>($($arg),*),
            3 => $f::<3>($($arg),*),
            4 => $f::<4>($($arg),*),
            n => panic!("tile of {n} tokens (at most {MAX_TILE})"),
        }
    };
}

/// Blocks of a packed row, checking that every activation row covers them.
fn blocks_of(row: &[u8], xs: impl Iterator<Item = usize>) -> usize {
    assert_eq!(row.len() % PLANAR_BLOCK_BYTES, 0, "Planar2 rows hold whole blocks");
    let blocks = row.len() / PLANAR_BLOCK_BYTES;
    for len in xs {
        assert!(len >= blocks * PLANAR_BLOCK, "activation row must be padded to whole blocks");
    }
    blocks
}

/// Panic unless this CPU can run `isa`: the kernels below execute its
/// instructions, and calling them on a CPU without them is undefined.
#[inline]
fn check(isa: Isa) {
    assert!(isa.supported(), "{isa:?} is not supported by this CPU");
}

/// `out[t] += Σ_i code(row, i) · x[t][i]` for a tile of `x.len()` tokens.
pub fn sums(isa: Isa, row: &[u8], x: &[&[i8]], out: &mut [i32]) {
    check(isa);
    assert_eq!(x.len(), out.len(), "one output per token");
    blocks_of(row, x.iter().map(|x| x.len()));
    fn run<const T: usize>(isa: Isa, row: &[u8], x: &[&[i8]], out: &mut [i32]) {
        let x: &[&[i8]; T] = x.try_into().expect("tile size");
        let sums = match isa {
            Isa::Scalar => sums_scalar(row, x),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `check` found AVX2; operand lengths were checked.
            Isa::Avx2 => unsafe { avx2::sums(row, x) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `check` found AVX-VNNI; operand lengths were checked.
            Isa::AvxVnni => unsafe { vnni::sums(row, x) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is baseline; operand lengths were checked.
            Isa::Neon => unsafe { super::neon::mull::sums(row, x) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `check` found `dotprod`; operand lengths were checked.
            Isa::NeonDot => unsafe { super::neon::dotprod::sums(row, x) },
        };
        out.iter_mut().zip(sums).for_each(|(o, s)| *o += s);
    }
    with_tile!(x.len(), run(isa, row, x, out))
}

/// Add `Σ_b w_scales[b] · (s_x(t, b) · Σ_{i ∈ b} code · x[t][i] − o(t, b))`
/// to the running sums `acc[t]` of a tile of `x.len()` tokens; `w_scales` is
/// padded to [`SCALE_PAD`]. A row gives the same partial sums in one call as
/// in calls over its [`chunks`] with the same `isa`.
pub fn scaled(isa: Isa, row: &[u8], w_scales: &[f32], x: &[ScaledToken], acc: &mut [Partial]) {
    check(isa);
    assert_eq!(x.len(), acc.len(), "one output per token");
    let padded = blocks_of(row, x.iter().map(|t| t.x.len())).next_multiple_of(SCALE_PAD);
    assert!(w_scales.len() >= padded, "weight scales must be padded to {SCALE_PAD} blocks");
    assert!(x.iter().all(|t| t.scales.len() >= padded && t.offsets.len() >= padded), "activation scales must be padded");
    fn run<const T: usize>(isa: Isa, row: &[u8], w_scales: &[f32], x: &[ScaledToken], acc: &mut [Partial]) {
        let (x, acc): (&[ScaledToken; T], &mut [Partial; T]) = (x.try_into().expect("tile size"), acc.try_into().expect("tile size"));
        match isa {
            Isa::Scalar => scaled_scalar(row, w_scales, x, acc),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `check` found AVX2 and FMA; operand lengths were checked.
            Isa::Avx2 => unsafe { avx2::scaled(row, w_scales, x, acc) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `check` found AVX-VNNI; operand lengths were checked.
            Isa::AvxVnni => unsafe { vnni::scaled(row, w_scales, x, acc) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is baseline; operand lengths were checked.
            Isa::Neon => unsafe { super::neon::mull::scaled(row, w_scales, x, acc) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `check` found `dotprod`; operand lengths were checked.
            Isa::NeonDot => unsafe { super::neon::dotprod::scaled(row, w_scales, x, acc) },
        }
    }
    with_tile!(x.len(), run(isa, row, w_scales, x, acc))
}

/// `Σ code · x` of one block (`bytes`: 32 packed bytes) for every token.
fn block_scalar<const T: usize>(bytes: &[u8], x: [&[i8]; T]) -> [i32; T] {
    let mut acc = [0i32; T];
    for (j, &b) in bytes.iter().enumerate() {
        for g in 0..4 {
            let code = ((b >> (2 * g)) & 0b11) as i32;
            for (a, x) in acc.iter_mut().zip(&x) {
                *a += code * x[g * PLANAR_BLOCK_BYTES + j] as i32;
            }
        }
    }
    acc
}

/// Activations of block `blk` of every token.
fn block_of<'a, const T: usize>(x: impl Fn(usize) -> &'a [i8], blk: usize) -> [&'a [i8]; T] {
    std::array::from_fn(|t| &x(t)[blk * PLANAR_BLOCK..(blk + 1) * PLANAR_BLOCK])
}

fn sums_scalar<const T: usize>(row: &[u8], x: &[&[i8]; T]) -> [i32; T] {
    let mut acc = [0i32; T];
    for (blk, bytes) in row.chunks_exact(PLANAR_BLOCK_BYTES).enumerate() {
        for (a, s) in acc.iter_mut().zip(block_scalar::<T>(bytes, block_of(|t| x[t], blk))) {
            *a += s;
        }
    }
    acc
}

fn scaled_scalar<const T: usize>(row: &[u8], w_scales: &[f32], x: &[ScaledToken; T], acc: &mut [Partial; T]) {
    for (blk, bytes) in row.chunks_exact(PLANAR_BLOCK_BYTES).enumerate() {
        let sums = block_scalar::<T>(bytes, block_of(|t| x[t].x, blk));
        for ((y, s), x) in acc.iter_mut().zip(sums).zip(x) {
            y[0] += w_scales[blk] * x.scales[blk] * s as f32 - w_scales[blk] * x.offsets[blk];
        }
    }
}

/// AVX2 tiles: `vpmaddubsw` multiplies the unsigned codes with the signed
/// activations (pair sums stay far below `i16` saturation), `vpmaddwd`
/// widens; with AVX-VNNI `vpdpbusd` does both in one instruction.
#[cfg(target_arch = "x86_64")]
macro_rules! avx2_tiles {
    ($module:ident, $features:literal, $block_sum:ident) => {
        mod $module {
            use std::arch::x86_64::*;

            use super::*;

            /// Blocks sharing one vector of scales.
            const GROUP: usize = 8;

            /// Per-token `i32` lanes summing to `Σ code · x` of the block at `bytes`.
            #[inline]
            #[target_feature(enable = $features)]
            unsafe fn block<const T: usize>(bytes: *const u8, x: &[*const i8; T], blk: usize) -> [__m256i; T] {
                let packed = _mm256_loadu_si256(bytes as *const __m256i);
                let mask = _mm256_set1_epi8(0b11);
                let codes = [
                    _mm256_and_si256(packed, mask),
                    _mm256_and_si256(_mm256_srli_epi16::<2>(packed), mask),
                    _mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask),
                    _mm256_and_si256(_mm256_srli_epi16::<6>(packed), mask),
                ];
                let mut out = [_mm256_setzero_si256(); T];
                for (o, &x) in out.iter_mut().zip(x) {
                    let xb = x.add(blk * PLANAR_BLOCK) as *const __m256i;
                    let xs = [
                        _mm256_loadu_si256(xb),
                        _mm256_loadu_si256(xb.add(1)),
                        _mm256_loadu_si256(xb.add(2)),
                        _mm256_loadu_si256(xb.add(3)),
                    ];
                    *o = super::$block_sum(&codes, &xs);
                }
                out
            }

            /// Horizontal sum of eight `i32` lanes.
            #[inline]
            #[target_feature(enable = $features)]
            unsafe fn hsum_epi32(v: __m256i) -> i32 {
                let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
                let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
                _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s)))
            }

            #[target_feature(enable = $features)]
            pub(super) unsafe fn sums<const T: usize>(row: &[u8], x: &[&[i8]; T]) -> [i32; T] {
                let ptrs = x.map(|x| x.as_ptr());
                let mut acc = [_mm256_setzero_si256(); T];
                for blk in 0..row.len() / PLANAR_BLOCK_BYTES {
                    let sums = block(row.as_ptr().add(blk * PLANAR_BLOCK_BYTES), &ptrs, blk);
                    for (a, s) in acc.iter_mut().zip(sums) {
                        *a = _mm256_add_epi32(*a, s);
                    }
                }
                let mut out = [0; T];
                for (o, a) in out.iter_mut().zip(acc) {
                    *o = hsum_epi32(a);
                }
                out
            }

            #[target_feature(enable = $features)]
            pub(super) unsafe fn scaled<const T: usize>(row: &[u8], w_scales: &[f32], x: &[ScaledToken; T], partials: &mut [Partial; T]) {
                let blocks = row.len() / PLANAR_BLOCK_BYTES;
                let ptrs = x.map(|t| t.x.as_ptr());
                let mut total: [__m256; T] = std::array::from_fn(|t| _mm256_loadu_ps(partials[t].as_ptr()));
                // `s_w · s_x` of every block of the group, for broadcasting.
                let mut combined = [[0.0f32; GROUP]; T];
                for first in (0..blocks).step_by(GROUP) {
                    let sw = _mm256_loadu_ps(w_scales.as_ptr().add(first));
                    for ((c, y), t) in combined.iter_mut().zip(&mut total).zip(x) {
                        _mm256_storeu_ps(c.as_mut_ptr(), _mm256_mul_ps(sw, _mm256_loadu_ps(t.scales.as_ptr().add(first))));
                        *y = _mm256_fnmadd_ps(sw, _mm256_loadu_ps(t.offsets.as_ptr().add(first)), *y);
                    }
                    for blk in first..blocks.min(first + GROUP) {
                        let sums = block(row.as_ptr().add(blk * PLANAR_BLOCK_BYTES), &ptrs, blk);
                        for ((y, s), c) in total.iter_mut().zip(sums).zip(&combined) {
                            *y = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(c[blk - first]), *y);
                        }
                    }
                }
                for (p, y) in partials.iter_mut().zip(total) {
                    _mm256_storeu_ps(p.as_mut_ptr(), y);
                }
            }
        }
    };
}

/// `i32` lanes of `Σ codes · x` over one block (`vpmaddubsw` + `vpmaddwd`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn maddubs_block(codes: &[std::arch::x86_64::__m256i; 4], x: &[std::arch::x86_64::__m256i; 4]) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let s01 = _mm256_add_epi16(_mm256_maddubs_epi16(codes[0], x[0]), _mm256_maddubs_epi16(codes[1], x[1]));
    let s23 = _mm256_add_epi16(_mm256_maddubs_epi16(codes[2], x[2]), _mm256_maddubs_epi16(codes[3], x[3]));
    _mm256_madd_epi16(_mm256_add_epi16(s01, s23), _mm256_set1_epi16(1))
}

/// `i32` lanes of `Σ codes · x` over one block (`vpdpbusd`, two chains).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn dpbusd_block(codes: &[std::arch::x86_64::__m256i; 4], x: &[std::arch::x86_64::__m256i; 4]) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let a = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(zero, codes[0], x[0]), codes[1], x[1]);
    let b = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(zero, codes[2], x[2]), codes[3], x[3]);
    _mm256_add_epi32(a, b)
}

#[cfg(target_arch = "x86_64")]
avx2_tiles!(avx2, "avx2,fma", maddubs_block);
#[cfg(target_arch = "x86_64")]
avx2_tiles!(vnni, "avx2,fma,avxvnni", dpbusd_block);

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::*;

    /// Random codes (never the unused `0b11`) for `blocks` blocks.
    fn random_row(rng: &mut StdRng, blocks: usize) -> Vec<u8> {
        (0..blocks * PLANAR_BLOCK_BYTES).map(|_| (0..4).map(|g| rng.gen_range(0..3u8) << (2 * g)).sum()).collect()
    }

    fn random_levels(rng: &mut StdRng, len: usize) -> Vec<i8> {
        (0..len).map(|_| rng.gen_range(-127..=127)).collect()
    }

    /// Code of weight `i` of a packed row.
    fn code(row: &[u8], i: usize) -> i32 {
        let (blk, r) = (i / PLANAR_BLOCK, i % PLANAR_BLOCK);
        ((row[blk * PLANAR_BLOCK_BYTES + r % PLANAR_BLOCK_BYTES] >> (2 * (r / PLANAR_BLOCK_BYTES))) & 0b11) as i32
    }

    /// `Σ code · x` of block `blk`, straight from the layout definition.
    fn block_dot(row: &[u8], x: &[i8], blk: usize) -> i32 {
        (blk * PLANAR_BLOCK..(blk + 1) * PLANAR_BLOCK).map(|i| code(row, i) * x[i] as i32).sum()
    }

    /// Every implementation this CPU can run.
    fn isas() -> Vec<Isa> {
        Isa::available()
    }

    #[test]
    fn tiles_split_tokens_evenly() {
        for tokens in 0..40 {
            let tiles: Vec<_> = tiles(tokens).collect();
            assert_eq!(tiles.iter().map(|t| t.1).sum::<usize>(), tokens);
            assert!(tiles.iter().all(|&(_, n)| n <= MAX_TILE && n + 1 >= tiles[0].1));
            assert!(tiles.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0));
        }
    }

    #[test]
    fn sums_match_layout_definition_exactly() {
        let mut rng = StdRng::seed_from_u64(7);
        for isa in isas() {
            for blocks in [1, 2, 3, 5, 9, 17] {
                let row = random_row(&mut rng, blocks);
                for tokens in 1..=MAX_TILE {
                    // Rows longer than the weights (padding) must be ignored.
                    let xs: Vec<Vec<i8>> = (0..tokens).map(|_| random_levels(&mut rng, (blocks + 1) * PLANAR_BLOCK)).collect();
                    let refs: Vec<&[i8]> = xs.iter().map(|x| x.as_slice()).collect();
                    let mut got = vec![0; tokens];
                    sums(isa, &row, &refs, &mut got);
                    let want: Vec<i32> = xs.iter().map(|x| (0..blocks).map(|b| block_dot(&row, x, b)).sum()).collect();
                    assert_eq!(got, want, "{isa:?}, {blocks} blocks, {tokens} tokens");
                }
            }
        }
    }

    #[test]
    fn extreme_levels_do_not_saturate() {
        let row = vec![0b10_10_10_10u8; 4 * PLANAR_BLOCK_BYTES];
        for isa in isas() {
            for level in [127i8, -127, -128] {
                let x = vec![level; 4 * PLANAR_BLOCK];
                let mut got = [0];
                sums(isa, &row, &[&x], &mut got);
                assert_eq!(got[0], 2 * level as i32 * 4 * PLANAR_BLOCK as i32, "{isa:?}");
            }
        }
    }

    /// Block-scaled operands with power-of-two scales, so that every product
    /// and partial sum is exact in `f32` whatever the summation order.
    struct Scaled {
        x: Vec<i8>,
        scales: Vec<f32>,
        offsets: Vec<f32>,
    }

    fn power_of_two(rng: &mut StdRng) -> f32 {
        2.0f32.powi(rng.gen_range(-1..=1))
    }

    /// Weight scales of `blocks` blocks, zero padded.
    fn weight_scales(rng: &mut StdRng, blocks: usize, scale: impl Fn(&mut StdRng) -> f32) -> Vec<f32> {
        let mut w_scales = vec![0.0; blocks.next_multiple_of(SCALE_PAD)];
        w_scales[..blocks].iter_mut().for_each(|s| *s = scale(rng));
        w_scales
    }

    impl Scaled {
        fn random(rng: &mut StdRng, blocks: usize, scale: impl Fn(&mut StdRng) -> f32) -> Self {
            let x = random_levels(rng, blocks * PLANAR_BLOCK);
            let padded = blocks.next_multiple_of(SCALE_PAD);
            let mut scales = vec![0.0; padded];
            let mut offsets = vec![0.0; padded];
            for b in 0..blocks {
                scales[b] = scale(rng);
                offsets[b] = scales[b] * x[b * PLANAR_BLOCK..(b + 1) * PLANAR_BLOCK].iter().map(|&v| v as f32).sum::<f32>();
            }
            Self { x, scales, offsets }
        }

        fn token(&self) -> ScaledToken<'_> {
            ScaledToken { x: &self.x, scales: &self.scales, offsets: &self.offsets }
        }
    }

    #[test]
    fn scaled_matches_layout_definition_exactly() {
        let mut rng = StdRng::seed_from_u64(8);
        for isa in isas() {
            for blocks in [1, 4, 7, 8, 9, 16, 21] {
                let row = random_row(&mut rng, blocks);
                let w_scales = weight_scales(&mut rng, blocks, power_of_two);
                for tokens in 1..=MAX_TILE {
                    let ops: Vec<Scaled> = (0..tokens).map(|_| Scaled::random(&mut rng, blocks, power_of_two)).collect();
                    let x: Vec<ScaledToken> = ops.iter().map(Scaled::token).collect();
                    let mut partials = vec![[0.0; 8]; tokens];
                    scaled(isa, &row, &w_scales, &x, &mut partials);
                    let got: Vec<f32> = partials.iter().map(finish).collect();
                    let want: Vec<f32> = ops
                        .iter()
                        .map(|o| {
                            (0..blocks)
                                .map(|b| {
                                    let sum: i32 = o.x[b * PLANAR_BLOCK..(b + 1) * PLANAR_BLOCK].iter().map(|&v| v as i32).sum();
                                    w_scales[b] * o.scales[b] * (block_dot(&row, &o.x, b) - sum) as f32
                                })
                                .sum()
                        })
                        .collect();
                    assert_eq!(got, want, "{isa:?}, {blocks} blocks, {tokens} tokens");
                }
            }
        }
    }

    #[test]
    fn chunked_rows_give_the_same_partial_sums() {
        let mut rng = StdRng::seed_from_u64(9);
        let scale = |rng: &mut StdRng| rng.gen_range(0.01..2.0f32);
        for isa in isas() {
            for blocks in [CHUNK_BLOCKS + 1, 2 * CHUNK_BLOCKS, 136] {
                let row = random_row(&mut rng, blocks);
                let w_scales = weight_scales(&mut rng, blocks, scale);
                for tokens in 1..=MAX_TILE {
                    let ops: Vec<Scaled> = (0..tokens).map(|_| Scaled::random(&mut rng, blocks, scale)).collect();
                    let x: Vec<ScaledToken> = ops.iter().map(Scaled::token).collect();
                    let mut whole = vec![[0.0; 8]; tokens];
                    scaled(isa, &row, &w_scales, &x, &mut whole);
                    let mut chunked = vec![[0.0; 8]; tokens];
                    for c in chunks(blocks) {
                        let x: Vec<ScaledToken> = x.iter().map(|t| t.from_block(c.start)).collect();
                        let bytes = &row[c.start * PLANAR_BLOCK_BYTES..c.end * PLANAR_BLOCK_BYTES];
                        scaled(isa, bytes, &w_scales[c.start..], &x, &mut chunked);
                    }
                    assert_eq!(whole, chunked, "{isa:?}, {blocks} blocks, {tokens} tokens");
                }
            }
        }
    }
}
