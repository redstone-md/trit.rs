//! Matrix kernels for packed ternary weights.
//!
//! A ternary dot product needs no multiplications: every weight either adds,
//! subtracts or skips an activation. With int8 activations the AVX2 path uses
//! `vpsignb` (`x · sign(w)`), which is exactly a ternary multiply, followed by
//! `vpmaddubsw`/`vpmaddwd` horizontal accumulation into `i32` lanes.
//!
//! With the 2-bit [`TernaryLayout::Planar2`] layout the int8 kernel works on
//! the packed bytes directly: a 32-byte load holds 128 weights, four
//! shift-and-mask steps turn it into four vectors of 32 consecutive codes
//! `w + 1 ∈ {0, 1, 2}`, and `vpmaddubsw` (or `sdot` on ARM) multiplies them
//! with the activations. `Σ (w + 1)·x − Σ x` then gives the ternary dot
//! product without any decode buffer, so the kernel streams weights at memory
//! bandwidth (as in bitnet.cpp's I2_S). Several tokens share every unpacked
//! block (see [`super::planar2`]). Other paths decode a row once (256-entry
//! tables) and reuse it for every token in the batch.

use std::ops::Range;
use std::sync::{Mutex, OnceLock};

use rayon::prelude::*;

use super::gemm::transpose;
#[cfg(target_arch = "aarch64")]
use super::neon;
use super::par::{for_each_output, for_each_output_run, rows_per_task, PAR_ELEMS};
use super::planar2::{self, ScaledToken, SCALE_PAD};
use super::pool;
use super::vector::{axpy, dot};
use crate::dtype::{Half, HALF_BYTES};
use crate::quant::{quantize_row_i8, ActQuant, PackedTernary, TernaryLayout, PLANAR_BLOCK, PLANAR_BLOCK_BYTES};

/// Which implementation the ternary dot products dispatch to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    Scalar,
    /// AVX2 with FMA (every AVX2 CPU since Haswell / Zen).
    #[cfg(target_arch = "x86_64")]
    Avx2,
    /// AVX2 with the AVX-VNNI `vpdpbusd` dot product (Alder Lake, Sapphire
    /// Rapids, Zen 5 and later).
    #[cfg(target_arch = "x86_64")]
    AvxVnni,
    /// Baseline AArch64 NEON (e.g. Cortex-A72 in the Raspberry Pi 4).
    #[cfg(target_arch = "aarch64")]
    Neon,
    /// NEON with the ARMv8.2 `sdot` dot product (e.g. Cortex-A76 in the Pi 5).
    #[cfg(target_arch = "aarch64")]
    NeonDot,
}

/// Best instruction set available on this CPU (detected once), or the one
/// named by the `TRIT_ISA` environment variable (e.g. `avx2`, `neon`), to
/// compare implementations.
pub fn isa() -> Isa {
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        let best = *detected().last().expect("scalar is always available");
        let Ok(name) = std::env::var("TRIT_ISA") else { return best };
        detected().iter().copied().find(|isa| format!("{isa:?}").eq_ignore_ascii_case(&name)).unwrap_or_else(|| {
            eprintln!("warning: TRIT_ISA={name} is not available on this CPU {:?}; using {best:?}", detected());
            best
        })
    })
}

/// [`Isa::available`], detected once.
fn detected() -> &'static [Isa] {
    static ISAS: OnceLock<Vec<Isa>> = OnceLock::new();
    ISAS.get_or_init(Isa::available)
}

impl Isa {
    /// Whether this CPU can run this implementation.
    #[inline]
    pub fn supported(self) -> bool {
        detected().contains(&self)
    }

    /// Every implementation this CPU can run, from the most portable to the best.
    pub fn available() -> Vec<Isa> {
        let mut isas = vec![Isa::Scalar];
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            isas.push(Isa::Avx2);
            if std::arch::is_x86_feature_detected!("avxvnni") {
                isas.push(Isa::AvxVnni);
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            isas.push(Isa::Neon);
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                isas.push(Isa::NeonDot);
            }
        }
        isas
    }

    /// Whether this is one of the AVX2 implementations.
    #[cfg(target_arch = "x86_64")]
    fn avx2(self) -> bool {
        matches!(self, Isa::Avx2 | Isa::AvxVnni)
    }
}

/// `Σ x[i] · w[i]` for int8 activations and ternary weights.
#[inline]
pub fn dot_i8(x: &[i8], w: &[i8]) -> i32 {
    match isa() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: AVX2 support was verified at runtime by `isa()`.
        Isa::Avx2 | Isa::AvxVnni => unsafe { dot_i8_avx2(x, w) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is part of every AArch64 CPU.
        Isa::Neon | Isa::NeonDot => unsafe { neon::dot_i8(x, w) },
        Isa::Scalar => dot_i8_scalar(x, w),
    }
}

#[inline]
pub fn dot_i8_scalar(x: &[i8], w: &[i8]) -> i32 {
    x.iter().zip(w).map(|(&a, &b)| a as i32 * b as i32).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2(x: &[i8], w: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let n = x.len().min(w.len());
    let ones8 = _mm256_set1_epi8(1);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    let mut i = 0;
    while i + 32 <= n {
        let xv = _mm256_loadu_si256(x.as_ptr().add(i) as *const __m256i);
        let wv = _mm256_loadu_si256(w.as_ptr().add(i) as *const __m256i);
        let prod = _mm256_sign_epi8(xv, wv);
        let pairs = _mm256_maddubs_epi16(ones8, prod);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, ones16));
        i += 32;
    }
    hsum_epi32(acc) + dot_i8_scalar(&x[i..n], &w[i..n])
}

/// Horizontal sum of eight `i32` lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_epi32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    let s = _mm_hadd_epi32(s, s);
    _mm_cvtsi128_si32(_mm_hadd_epi32(s, s))
}

/// Horizontal sum of eight `f32` lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
}

/// `Σ_i x[i] · W[i]` for `f32` activations `x` (exactly the row's `cols`
/// values, not padded) and one `Planar2` row.
#[inline]
pub fn dot_planar2_f32(x: &[f32], row: &[u8]) -> f32 {
    match isa() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: AVX2 and FMA support was verified at runtime by `isa()`.
        Isa::Avx2 | Isa::AvxVnni => unsafe { dot_planar2_f32_avx2(x, row) },
        #[cfg(target_arch = "aarch64")]
        Isa::Neon | Isa::NeonDot => dot_planar2_f32_scalar(x, row),
        Isa::Scalar => dot_planar2_f32_scalar(x, row),
    }
}

pub fn dot_planar2_f32_scalar(x: &[f32], row: &[u8]) -> f32 {
    planar2_f32_tail(x, row, 0)
}

/// Whether [`dot_planar2_f32`] has a SIMD implementation on this CPU.
fn has_fused_f32() -> bool {
    #[cfg(target_arch = "x86_64")]
    return isa().avx2();
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Scalar `Σ x[i] · W[i]` over columns `from..x.len()` (`from` block-aligned).
fn planar2_f32_tail(x: &[f32], row: &[u8], from: usize) -> f32 {
    (from..x.len())
        .map(|col| {
            let (byte, shift) = TernaryLayout::Planar2.locate(col);
            x[col] * (((row[byte] >> shift) & 0b11) as f32 - 1.0)
        })
        .sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_planar2_f32_avx2(x: &[f32], row: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let blocks = x.len() / PLANAR_BLOCK;
    assert!(row.len() >= blocks * PLANAR_BLOCK_BYTES, "row shorter than its activations");
    let mask = _mm256_set1_epi32(0b11);
    // Σ x · code and Σ x: the weight is `code - 1`.
    let (mut acc, mut sum) = ([_mm256_setzero_ps(); 4], _mm256_setzero_ps());
    for blk in 0..blocks {
        let (bytes, xb) = (row.as_ptr().add(blk * PLANAR_BLOCK_BYTES), x.as_ptr().add(blk * PLANAR_BLOCK));
        for group in 0..PLANAR_BLOCK_BYTES / 8 {
            let codes = _mm256_cvtepu8_epi32(_mm_loadl_epi64(bytes.add(8 * group) as *const __m128i));
            // Bits 2k..2k+1 of byte j hold weight j + 32k.
            for (k, a) in acc.iter_mut().enumerate() {
                let c = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(codes, _mm256_set1_epi32(2 * k as i32)), mask));
                let xv = _mm256_loadu_ps(xb.add(k * PLANAR_BLOCK_BYTES + 8 * group));
                *a = _mm256_fmadd_ps(xv, c, *a);
                sum = _mm256_add_ps(sum, xv);
            }
        }
    }
    let total = _mm256_sub_ps(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3])), sum);
    hsum_ps(total) + planar2_f32_tail(x, row, blocks * PLANAR_BLOCK)
}

/// `y[t, j] = scale · Σ_i x[t, i] · W[j, i]` with `f32` activations.
///
/// With AVX2 every token reads each `Planar2` row straight from its 2-bit
/// codes; otherwise each row is decoded once to `f32` and reused for every
/// token. Either way a token's outputs do not depend on the other tokens
/// (speculative decoding relies on a pass over several tokens giving the
/// logits of single-token passes, bit for bit).
pub fn matmul_f32(x: &[f32], tokens: usize, w: &PackedTernary, y: &mut [f32]) {
    let inp = w.cols();
    assert_eq!(x.len(), tokens * inp, "input buffer has wrong size");
    let scale = w.scale();
    // Elsewhere decoding whole rows (block LUT + vectorised dot) is faster.
    if w.layout() == TernaryLayout::Planar2 && w.block_scales().is_none() && has_fused_f32() {
        return for_each_output(
            w.rows(),
            inp,
            tokens,
            y,
            || (),
            |_, j, col| {
                for (t, dst) in col.iter_mut().enumerate() {
                    *dst = scale * dot_planar2_f32(&x[t * inp..(t + 1) * inp], w.row(j));
                }
            },
        );
    }
    for_each_output(
        w.rows(),
        inp,
        tokens,
        y,
        || (vec![0i8; inp], vec![0.0f32; inp]),
        |(levels, row), j, col| {
            w.dequantize_row(j, levels, row);
            for (t, dst) in col.iter_mut().enumerate() {
                *dst = dot(&x[t * inp..(t + 1) * inp], row);
            }
        },
    );
}

/// Activations quantised to int8, padded to whole `Planar2` blocks, with one
/// scale per token ([`ActQuant::Token`]) or per 128-element block
/// ([`ActQuant::Block`]) and the level sums (for the `w + 1` code offset of
/// `Planar2`), laid out for the [`planar2`] tile kernels.
pub struct QuantizedRows {
    values: Vec<i8>,
    /// Scale of every block (the token scale repeated in `Token` mode),
    /// `scale_stride` per token, zero padded.
    scales: Vec<f32>,
    /// `scale · Σ q` of every block, laid out like `scales`.
    offsets: Vec<f32>,
    /// `Σ q` of every token.
    sums: Vec<i32>,
    pub width: usize,
    stride: usize,
    /// Blocks per token rounded up to [`SCALE_PAD`].
    scale_stride: usize,
    mode: ActQuant,
}

impl QuantizedRows {
    /// Quantise `[tokens, width]` activations per token (BitNet b1.58).
    pub fn quantize(x: &[f32], width: usize) -> Self {
        Self::quantize_with(x, width, ActQuant::Token)
    }

    /// Quantise `[tokens, width]` activations with scales per `mode`
    /// (`ActQuant::None` is treated as `Token`).
    pub fn quantize_with(x: &[f32], width: usize, mode: ActQuant) -> Self {
        let mode = if mode == ActQuant::Block { ActQuant::Block } else { ActQuant::Token };
        let tokens = x.len() / width.max(1);
        let stride = TernaryLayout::Planar2.padded_cols(width);
        let scale_stride = (stride / PLANAR_BLOCK).next_multiple_of(SCALE_PAD);
        let group = mode.group(width);
        let mut values = vec![0i8; tokens * stride];
        let mut scales = vec![0.0f32; tokens * scale_stride];
        let mut offsets = vec![0.0f32; tokens * scale_stride];
        // One token: levels, then the scale and offset of every block; returns `Σ q`.
        let token = |((t, q), (s, o)): ((usize, &mut [i8]), BlockScales)| -> i32 {
            let row = &x[t * width..(t + 1) * width];
            let group_scales: Vec<f32> =
                row.chunks(group).zip(q[..width].chunks_mut(group)).map(|(part, out)| quantize_row_i8(part, out)).collect();
            let mut sum = 0;
            for (b, ((s, o), block)) in s.iter_mut().zip(o).zip(q.chunks(PLANAR_BLOCK)).enumerate() {
                let block_sum: i32 = block.iter().map(|&v| v as i32).sum();
                *s = group_scales[b * PLANAR_BLOCK / group];
                *o = *s * block_sum as f32;
                sum += block_sum;
            }
            sum
        };
        let sums = if x.len() >= PAR_ELEMS {
            let blocks = scales.par_chunks_mut(scale_stride).zip(offsets.par_chunks_mut(scale_stride));
            values.par_chunks_mut(stride).enumerate().zip(blocks).map(token).collect()
        } else {
            let blocks = scales.chunks_mut(scale_stride).zip(offsets.chunks_mut(scale_stride));
            values.chunks_mut(stride).enumerate().zip(blocks).map(token).collect()
        };
        Self { values, scales, offsets, sums, width, stride, scale_stride, mode }
    }

    pub fn tokens(&self) -> usize {
        self.sums.len()
    }

    pub fn mode(&self) -> ActQuant {
        self.mode
    }

    /// Dequantisation scale of token `t`, block `b`.
    #[inline]
    pub fn scale(&self, t: usize, b: usize) -> f32 {
        self.scales[t * self.scale_stride + b]
    }

    /// Levels of row `t` (exactly `width` values).
    pub fn row(&self, t: usize) -> &[i8] {
        &self.padded_row(t)[..self.width]
    }

    /// Levels of row `t` including the zero padding.
    pub fn padded_row(&self, t: usize) -> &[i8] {
        &self.values[t * self.stride..(t + 1) * self.stride]
    }

    /// Dequantisation scales of every block of token `t` (`scale_stride` values).
    pub fn scales_of(&self, t: usize) -> &[f32] {
        &self.scales[t * self.scale_stride..(t + 1) * self.scale_stride]
    }

    /// `scale · Σ q` offsets of every block of token `t`, laid out like the scales.
    pub fn offsets_of(&self, t: usize) -> &[f32] {
        &self.offsets[t * self.scale_stride..(t + 1) * self.scale_stride]
    }

    /// Block-scaled operands of token `t` for the [`planar2`] tile kernels.
    fn scaled_token(&self, t: usize) -> ScaledToken<'_> {
        let scales = t * self.scale_stride..(t + 1) * self.scale_stride;
        ScaledToken { x: self.padded_row(t), scales: &self.scales[scales.clone()], offsets: &self.offsets[scales] }
    }
}

/// Scales and offsets of the blocks of one token (see [`QuantizedRows`]).
type BlockScales<'a> = (&'a mut [f32], &'a mut [f32]);

/// Whether `x · Wᵀ` needs per-block scales (else one scale per token and matrix).
fn blockwise(x: &QuantizedRows, w: &PackedTernary) -> bool {
    x.mode == ActQuant::Block || w.block_scales().is_some()
}

/// Activation bytes of a batch that stay in L1D (48 KiB on recent x86, 64 KiB
/// on the Cortex-A76) next to the streamed weights; larger batches go through
/// the rows in column chunks (see [`Planar2Tiles::chunks`]).
const L1_ACTIVATIONS: usize = 40 << 10;

/// Operands of the [`planar2`] tile kernels for one activation batch and one
/// matrix, shared by all parallel tasks.
struct Planar2Tiles<'a> {
    x: &'a QuantizedRows,
    w: &'a PackedTernary,
    /// `(first token, tokens)` of every tile.
    tiles: Vec<(usize, usize)>,
    /// Column ranges (in blocks) visited one after the other: the whole row
    /// when the activations of every token fit in L1, so that the weights
    /// stream row by row; else [`planar2::chunks`], each chunk through all
    /// rows of a task while its activations are in L1. Either way gives the
    /// same sums.
    chunks: Vec<Range<usize>>,
    /// Operands of every token, per chunk.
    tokens: TileTokens<'a>,
}

/// Per-token operands of [`Planar2Tiles`] for either scaling mode.
enum TileTokens<'a> {
    /// Padded levels (one scale per token and matrix).
    Levels(Vec<Vec<&'a [i8]>>),
    /// Block-scaled operands.
    Scaled(Vec<Vec<ScaledToken<'a>>>),
}

/// Per-task scratch of [`Planar2Tiles::outputs`].
#[derive(Default)]
struct TileScratch {
    /// Integer sums of every output (`Levels`).
    sums: Vec<i32>,
    /// Partial sums of every output (`Scaled`).
    partials: Vec<planar2::Partial>,
    /// Weight scales of the current row, zero padded to [`SCALE_PAD`].
    w_scales: Vec<f32>,
}

impl<'a> Planar2Tiles<'a> {
    fn new(x: &'a QuantizedRows, w: &'a PackedTernary) -> Self {
        let blocks = w.blocks();
        let chunks: Vec<Range<usize>> =
            if x.tokens() * x.stride <= L1_ACTIVATIONS { std::iter::once(0..blocks).collect() } else { planar2::chunks(blocks).collect() };
        let tokens = if blockwise(x, w) {
            TileTokens::Scaled(chunks.iter().map(|c| (0..x.tokens()).map(|t| x.scaled_token(t).from_block(c.start)).collect()).collect())
        } else {
            TileTokens::Levels(
                chunks.iter().map(|c| (0..x.tokens()).map(|t| &x.padded_row(t)[c.start * PLANAR_BLOCK..]).collect()).collect(),
            )
        };
        Self { x, w, tiles: planar2::tiles(x.tokens()).collect(), chunks, tokens }
    }

    /// Scratch for one task.
    fn scratch(&self) -> TileScratch {
        let mut scratch = TileScratch::default();
        if let TileTokens::Scaled(_) = self.tokens {
            // The tensor scale; rows with block scales overwrite it.
            scratch.w_scales.resize(self.x.scale_stride, 0.0);
            scratch.w_scales[..self.w.blocks()].fill(self.w.scale());
        }
        scratch
    }

    /// Outputs of rows `first..` for every token (one `tokens`-long column
    /// per row), in tiles of tokens that share each unpacked block of a row:
    /// `y[j, t] = Σ_b s_x(t, b) · s_w(j, b) · Σ_{i ∈ b} q[t, i] · W[j, i]`.
    fn outputs(&self, isa: Isa, first: usize, out: &mut [f32], scratch: &mut TileScratch) {
        let (x, w, tokens) = (self.x, self.w, self.x.tokens());
        let row = |r: usize, blocks: &Range<usize>| &w.row(first + r)[blocks.start * PLANAR_BLOCK_BYTES..blocks.end * PLANAR_BLOCK_BYTES];
        match &self.tokens {
            TileTokens::Levels(operands) => {
                let sums = &mut scratch.sums;
                sums.clear();
                sums.resize(out.len(), 0);
                for (blocks, xs) in self.chunks.iter().zip(operands) {
                    for (r, acc) in sums.chunks_mut(tokens).enumerate() {
                        let row = row(r, blocks);
                        for &(t, n) in &self.tiles {
                            planar2::sums(isa, row, &xs[t..t + n], &mut acc[t..t + n]);
                        }
                    }
                }
                for (col, acc) in out.chunks_mut(tokens).zip(sums.chunks(tokens)) {
                    for (t, (y, &sum)) in col.iter_mut().zip(acc).enumerate() {
                        *y = (sum - x.sums[t]) as f32 * x.scale(t, 0) * w.scale();
                    }
                }
            }
            TileTokens::Scaled(operands) => {
                let (partials, w_scales) = (&mut scratch.partials, &mut scratch.w_scales);
                partials.clear();
                partials.resize(out.len(), planar2::Partial::default());
                for (blocks, xs) in self.chunks.iter().zip(operands) {
                    for (r, acc) in partials.chunks_mut(tokens).enumerate() {
                        if let Some(raw) = w.row_block_scales(first + r) {
                            super::half::scale(Half::F16, w.scale(), &raw[blocks.start * HALF_BYTES..], &mut w_scales[blocks.clone()]);
                        }
                        let row = row(r, blocks);
                        for &(t, n) in &self.tiles {
                            planar2::scaled(isa, row, &w_scales[blocks.start..], &xs[t..t + n], &mut acc[t..t + n]);
                        }
                    }
                }
                out.iter_mut().zip(partials.iter()).for_each(|(y, p)| *y = planar2::finish(p));
            }
        }
    }
}

/// Output `j` of a decoded (`OneHot3`) row for every token.
fn decoded_output(x: &QuantizedRows, w: &PackedTernary, j: usize, row: &[i8], col: &mut [f32]) {
    for (t, dst) in col.iter_mut().enumerate() {
        let q = x.row(t);
        *dst = if blockwise(x, w) {
            q.chunks(PLANAR_BLOCK)
                .zip(row.chunks(PLANAR_BLOCK))
                .enumerate()
                .map(|(b, (q, r))| dot_i8(q, r) as f32 * x.scale(t, b) * w.scale_of(j, b))
                .sum()
        } else {
            dot_i8(q, row) as f32 * x.scale(t, 0) * w.scale()
        };
    }
}

/// `y[t, j] = Σ_i (s_x · q[t, i]) · W[j, i]` with int8 activations.
pub fn matmul_i8(x: &QuantizedRows, w: &PackedTernary, y: &mut [f32]) {
    matmul_i8_with(isa(), x, w, y)
}

/// [`matmul_i8`] with the `Planar2` tiles of a given instruction set.
fn matmul_i8_with(isa: Isa, x: &QuantizedRows, w: &PackedTernary, y: &mut [f32]) {
    assert_eq!(x.width, w.cols(), "activation width mismatch");
    match w.layout() {
        TernaryLayout::Planar2 => {
            let tiles = Planar2Tiles::new(x, w);
            let scratch = || tiles.scratch();
            for_each_output_run(w.rows(), w.cols(), x.tokens(), y, scratch, |scratch, first, out| tiles.outputs(isa, first, out, scratch))
        }
        TernaryLayout::OneHot3 => for_each_output(
            w.rows(),
            w.cols(),
            x.tokens(),
            y,
            || vec![0i8; w.cols()],
            |row, j, col| {
                w.decode_row(j, row);
                decoded_output(x, w, j, row, col)
            },
        ),
    }
}

/// [`matmul_i8`] of one activation batch against several matrices of the same
/// width (e.g. the q/k/v projections), returning one `[tokens, rows]` output
/// per matrix, in a single parallel pass (see [`matmul_i8_grouped`]).
pub fn matmul_i8_many(x: &QuantizedRows, ws: &[&PackedTernary]) -> Vec<Vec<f32>> {
    matmul_i8_grouped(&ws.iter().map(|w| (x, *w)).collect::<Vec<_>>())
}

/// [`matmul_i8`] of several `(activations, matrix)` pairs, each with its own
/// tokens (e.g. the active experts of a mixture-of-experts layer), returning
/// one `[tokens, rows]` output per pair. `Planar2` matrices share a single
/// parallel pass, which saves a thread-pool round trip per matrix in batch-1
/// decoding.
pub fn matmul_i8_grouped(pairs: &[(&QuantizedRows, &PackedTernary)]) -> Vec<Vec<f32>> {
    matmul_i8_grouped_with(isa(), pairs)
}

/// [`matmul_i8_grouped`] with the `Planar2` tiles of a given instruction set.
fn matmul_i8_grouped_with(isa: Isa, pairs: &[(&QuantizedRows, &PackedTernary)]) -> Vec<Vec<f32>> {
    let separate = |&(x, w): &(&QuantizedRows, &PackedTernary)| {
        let mut y = vec![0.0; x.tokens() * w.rows()];
        matmul_i8_with(isa, x, w, &mut y);
        y
    };
    if pairs.iter().any(|(_, w)| w.layout() != TernaryLayout::Planar2) {
        return pairs.iter().map(separate).collect();
    }
    assert!(pairs.iter().all(|(x, w)| x.width == w.cols()), "activation width mismatch");
    // Outputs are built transposed (`[rows, tokens]`) so that every task owns
    // a contiguous run of rows of one pair.
    let mut outs: Vec<Vec<f32>> = pairs.iter().map(|(x, w)| vec![0.0; w.rows() * x.tokens()]).collect();
    let mut tasks = Vec::new();
    for (p, ((x, w), out)) in pairs.iter().zip(outs.iter_mut()).enumerate() {
        let (tokens, per_task) = (x.tokens(), rows_per_task(w.cols(), x.tokens()));
        if tokens == 0 {
            continue;
        }
        for (k, chunk) in out.chunks_mut(per_task * tokens).enumerate() {
            tasks.push((p, k * per_task, Mutex::new(chunk)));
        }
    }
    let tiles: Vec<Planar2Tiles> = pairs.iter().map(|&(x, w)| Planar2Tiles::new(x, w)).collect();
    pool::run(tasks.len(), |i| {
        let (p, first, chunk) = &tasks[i];
        let mut chunk = chunk.lock().unwrap_or_else(|e| e.into_inner());
        tiles[*p].outputs(isa, *first, &mut chunk, &mut tiles[*p].scratch());
    });
    drop(tasks);
    outs.into_iter().zip(pairs).map(|(yt, (x, w))| if x.tokens() > 1 { transpose(&yt, w.rows(), x.tokens()) } else { yt }).collect()
}

/// `dx[t, i] += scale · Σ_j dy[t, j] · W[j, i]` (gradient w.r.t. the input).
pub fn matmul_transposed_f32(dy: &[f32], tokens: usize, w: &PackedTernary, dx: &mut [f32]) {
    let (out, inp) = w.shape();
    assert_eq!(dy.len(), tokens * out);
    assert_eq!(dx.len(), tokens * inp);
    let per_task = tokens.div_ceil(rayon::current_num_threads()).max(1);
    dx.par_chunks_mut(per_task * inp).enumerate().for_each(|(c, chunk)| {
        let t0 = c * per_task;
        let (mut levels, mut row) = (vec![0i8; inp], vec![0.0f32; inp]);
        for j in 0..out {
            w.dequantize_row(j, &mut levels, &mut row);
            for (tt, dst) in chunk.chunks_mut(inp).enumerate() {
                let g = dy[(t0 + tt) * out + j];
                if g != 0.0 {
                    axpy(g, &row, dst);
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::gemm::transpose;
    use crate::testing::{assert_close, naive_matmul, randn_vec};

    /// `x · Wᵀ` with the dequantised weights.
    fn reference(x: &[f32], tokens: usize, w: &PackedTernary) -> Vec<f32> {
        let (out, inp) = w.shape();
        naive_matmul(x, &transpose(&w.to_f32(), out, inp), tokens, inp, out)
    }

    fn random_matrix(rows: usize, cols: usize, seed: u64) -> PackedTernary {
        PackedTernary::quantize(&randn_vec(rows * cols, seed), rows, cols, TernaryLayout::Planar2).unwrap()
    }

    #[test]
    fn grouped_kernel_handles_different_token_counts() {
        let ws = [random_matrix(40, 300, 61), random_matrix(7, 300, 62)];
        let xs = [
            QuantizedRows::quantize(&randn_vec(300, 63), 300),
            QuantizedRows::quantize_with(&randn_vec(3 * 300, 64), 300, ActQuant::Block),
        ];
        let got = matmul_i8_grouped(&[(&xs[0], &ws[0]), (&xs[1], &ws[1]), (&xs[1], &ws[0])]);
        for ((x, w), y) in [(&xs[0], &ws[0]), (&xs[1], &ws[1]), (&xs[1], &ws[0])].into_iter().zip(&got) {
            let mut want = vec![0.0; x.tokens() * w.rows()];
            matmul_i8(x, w, &mut want);
            assert_eq!(y, &want);
        }
    }

    #[test]
    fn fused_kernel_matches_separate_kernels() {
        let ws = [random_matrix(5, 300, 31), random_matrix(9, 300, 32), random_matrix(2, 300, 33)];
        for tokens in [1, 3] {
            let x = QuantizedRows::quantize(&randn_vec(tokens * 300, 34), 300);
            for layout in [TernaryLayout::Planar2, TernaryLayout::OneHot3] {
                let ws: Vec<PackedTernary> = ws.iter().map(|w| w.to_layout(layout)).collect();
                let fused = matmul_i8_many(&x, &ws.iter().collect::<Vec<_>>());
                for (w, got) in ws.iter().zip(&fused) {
                    let mut want = vec![0.0; tokens * w.rows()];
                    matmul_i8(&x, w, &mut want);
                    assert_eq!(got, &want, "{layout:?}, {tokens} tokens");
                }
            }
        }
    }

    #[test]
    fn planar_dot_matches_decoded_dot() {
        for cols in [1, 100, 128, 300] {
            let w = random_matrix(3, cols, 21);
            let x = QuantizedRows::quantize(&randn_vec(cols, 22), cols);
            let mut row = vec![0i8; cols];
            for j in 0..3 {
                w.decode_row(j, &mut row);
                let want = dot_i8_scalar(x.row(0), &row);
                for isa in Isa::available() {
                    let mut sum = [0];
                    planar2::sums(isa, w.row(j), &[x.padded_row(0)], &mut sum);
                    assert_eq!(sum[0] - x.sums[0], want, "{isa:?}, cols {cols}");
                }
            }
        }
    }

    #[test]
    fn simd_dot_matches_scalar() {
        crate::rng::manual_seed(11);
        for n in [1, 31, 32, 33, 100, 257] {
            let x: Vec<i8> = (0..n).map(|i| ((i * 37 % 255) - 127) as i8).collect();
            let w: Vec<i8> = (0..n).map(|i| (i % 3) as i8 - 1).collect();
            assert_eq!(dot_i8(&x, &w), dot_i8_scalar(&x, &w), "n = {n}");
        }
    }

    #[test]
    fn f32_kernel_matches_reference() {
        for &(tokens, out, inp) in &[(1, 5, 7), (1, 9, 300), (3, 17, 33), (9, 64, 128)] {
            for layout in [TernaryLayout::Planar2, TernaryLayout::OneHot3] {
                let w = random_matrix(out, inp, 5).to_layout(layout);
                let x = randn_vec(tokens * inp, 6);
                let mut y = vec![0.0; tokens * out];
                matmul_f32(&x, tokens, &w, &mut y);
                assert_close(&y, &reference(&x, tokens, &w), 1e-4);
            }
        }
    }

    #[test]
    fn kernels_give_every_token_the_outputs_of_a_single_token_pass() {
        let (out, inp, tokens) = (24, 300, 5);
        let w: Vec<f32> = (0..out * inp).map(|i| [0.5, 0.0, -0.5][(i * 7 + i / 13) % 3] * (1 + (i % inp) / 128) as f32).collect();
        let blocked = PackedTernary::from_ternary_groups(&w, out, inp, TernaryLayout::Planar2).unwrap().unwrap();
        let x = randn_vec(tokens * inp, 71);
        for w in [random_matrix(out, inp, 72), random_matrix(out, inp, 72).to_layout(TernaryLayout::OneHot3), blocked] {
            let mut all = vec![0.0; tokens * out];
            matmul_f32(&x, tokens, &w, &mut all);
            let q = QuantizedRows::quantize_with(&x, inp, ActQuant::Block);
            let mut all_i8 = vec![0.0; tokens * out];
            matmul_i8(&q, &w, &mut all_i8);
            for t in 0..tokens {
                let row = &x[t * inp..(t + 1) * inp];
                let mut one = vec![0.0; out];
                matmul_f32(row, 1, &w, &mut one);
                assert_eq!(&all[t * out..(t + 1) * out], &one[..], "{:?}, token {t}", w.layout());
                matmul_i8(&QuantizedRows::quantize_with(row, inp, ActQuant::Block), &w, &mut one);
                assert_eq!(&all_i8[t * out..(t + 1) * out], &one[..], "{:?}, token {t}", w.layout());
            }
        }
    }

    #[test]
    fn block_scaled_weights_and_activations_match_reference() {
        use crate::quant::fake_quantize_row_i8;
        let (out, inp) = (11, 300);
        // Group-ternary weights with a different magnitude per 128-column block.
        let w: Vec<f32> = (0..out * inp).map(|i| [0.5, 0.0, -0.5][(i * 7 + i / 13) % 3] * (1 + (i % inp) / 128) as f32).collect();
        let packed = PackedTernary::from_ternary_groups(&w, out, inp, TernaryLayout::Planar2).unwrap().unwrap();
        assert!(packed.block_scales().is_some());
        for tokens in [1, 3] {
            let x = randn_vec(tokens * inp, 51);
            for mode in [ActQuant::Token, ActQuant::Block] {
                let group = mode.group(inp);
                let mut xq = vec![0.0; x.len()];
                for (o, row) in xq.chunks_mut(inp).zip(x.chunks(inp)) {
                    o.chunks_mut(group).zip(row.chunks(group)).for_each(|(o, part)| fake_quantize_row_i8(part, o));
                }
                let want = naive_matmul(&xq, &transpose(&w, out, inp), tokens, inp, out);
                let q = QuantizedRows::quantize_with(&x, inp, mode);
                for layout in [TernaryLayout::Planar2, TernaryLayout::OneHot3] {
                    let w = packed.to_layout(layout);
                    let mut y = vec![0.0; tokens * out];
                    matmul_i8(&q, &w, &mut y);
                    assert_close(&y, &want, 1e-3);
                    assert_close(&matmul_i8_many(&q, &[&w, &w])[1], &want, 1e-3);
                }
                let mut y = vec![0.0; tokens * out];
                matmul_f32(&x, tokens, &packed, &mut y);
                assert_close(&y, &naive_matmul(&x, &transpose(&w, out, inp), tokens, inp, out), 1e-3);
            }
        }
    }

    /// A `Planar2` matrix with random ternary weights and, optionally, random
    /// `f16` block scales.
    fn random_ternary(rows: usize, cols: usize, block_scales: bool, seed: u64) -> PackedTernary {
        let levels: Vec<i8> = randn_vec(rows * cols, seed).iter().map(|&v| (v * 1.5).round().clamp(-1.0, 1.0) as i8).collect();
        let w = PackedTernary::from_ternary(&levels, rows, cols, 0.75, TernaryLayout::Planar2).unwrap();
        if !block_scales {
            return w;
        }
        let scales: Vec<f32> = randn_vec(rows * w.blocks(), seed + 1).iter().map(|v| 0.25 + v.abs()).collect();
        let mut bytes = vec![0u8; scales.len() * crate::dtype::HALF_BYTES];
        Half::F16.encode_into(&scales, &mut bytes);
        w.with_block_scales(crate::storage::ByteStorage::owned(bytes)).unwrap()
    }

    /// `x · Wᵀ` straight from the definition: exact integer dot products of
    /// every block, then the scales (`f64` in block-scaled mode).
    fn int8_reference(x: &QuantizedRows, w: &PackedTernary) -> Vec<f32> {
        let mut y = vec![0.0; x.tokens() * w.rows()];
        let mut row = vec![0i8; w.cols()];
        for j in 0..w.rows() {
            w.decode_row(j, &mut row);
            for t in 0..x.tokens() {
                let dots = x.row(t).chunks(PLANAR_BLOCK).zip(row.chunks(PLANAR_BLOCK)).map(|(q, r)| dot_i8_scalar(q, r));
                y[t * w.rows() + j] = if blockwise(x, w) {
                    dots.enumerate().map(|(b, d)| d as f64 * x.scale(t, b) as f64 * w.scale_of(j, b) as f64).sum::<f64>() as f32
                } else {
                    dots.sum::<i32>() as f32 * x.scale(t, 0) * w.scale()
                };
            }
        }
        y
    }

    #[test]
    fn every_isa_matches_int8_reference() {
        let mut seed = 100;
        for isa in Isa::available() {
            for &(tokens, rows, cols) in &[
                (1, 9, 128),
                (2, 5, 300),
                (3, 7, 640),
                (5, 3, 1000),
                (8, 4, 256),
                (11, 6, 383),
                (16, 2, 512),
                (17, 5, 129),
                (17, 3, 2200),
                (9, 3, 4096),
                // Several column chunks, visited row by row and chunk by chunk.
                (1, 3, 13000),
                (4, 9, 13000),
            ] {
                for (mode, block_scales) in
                    [(ActQuant::Token, false), (ActQuant::Token, true), (ActQuant::Block, false), (ActQuant::Block, true)]
                {
                    seed += 2;
                    let w = random_ternary(rows, cols, block_scales, seed);
                    let x = QuantizedRows::quantize_with(&randn_vec(tokens * cols, seed + 7), cols, mode);
                    let want = int8_reference(&x, &w);
                    let mut got = vec![0.0; tokens * rows];
                    matmul_i8_with(isa, &x, &w, &mut got);
                    let what = format!("{isa:?}, {tokens}×{cols} → {rows}, {mode:?}, block scales {block_scales}");
                    if blockwise(&x, &w) {
                        // `f32` sums of `cols / 128` scaled block products.
                        assert_close(&got, &want, 1e-5 * (cols / 1024).max(1) as f32);
                    } else {
                        // One integer sum per output, scaled the same way: bit-exact.
                        assert_eq!(got, want, "{what}");
                    }
                    let grouped = matmul_i8_grouped_with(isa, &[(&x, &w), (&x, &w)]);
                    assert!(grouped.iter().all(|y| y == &got), "{what}: grouped");
                }
            }
        }
    }

    #[test]
    fn tokens_of_a_batch_match_single_tokens_exactly() {
        // Speculative verification must reproduce batch-1 decoding bit for bit,
        // whatever the tiles, column chunks and visiting order.
        for isa in Isa::available() {
            for (cols, block_scales) in [(300, true), (6144, true), (6200, false), (17408, true)] {
                let w = random_ternary(9, cols, block_scales, cols as u64);
                for (tokens, mode) in [(2, ActQuant::Block), (5, ActQuant::Block), (7, ActQuant::Token)] {
                    let xs = randn_vec(tokens * cols, 3);
                    let mut batch = vec![0.0; tokens * w.rows()];
                    matmul_i8_with(isa, &QuantizedRows::quantize_with(&xs, cols, mode), &w, &mut batch);
                    for (t, want) in batch.chunks(w.rows()).enumerate() {
                        let mut one = vec![0.0; w.rows()];
                        matmul_i8_with(isa, &QuantizedRows::quantize_with(&xs[t * cols..(t + 1) * cols], cols, mode), &w, &mut one);
                        assert_eq!(one, want, "{isa:?}, {cols} columns, token {t} of {tokens}, {mode:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn unsupported_isas_are_refused() {
        #[cfg(target_arch = "x86_64")]
        let all = [Isa::Scalar, Isa::Avx2, Isa::AvxVnni];
        #[cfg(target_arch = "aarch64")]
        let all = [Isa::Scalar, Isa::Neon, Isa::NeonDot];
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let all = [Isa::Scalar];
        let row = [0u8; PLANAR_BLOCK_BYTES];
        let x = [1i8; PLANAR_BLOCK];
        for isa in all {
            assert_eq!(isa.supported(), Isa::available().contains(&isa));
            let run = || planar2::sums(isa, &row, &[&x], &mut [0]);
            assert_eq!(std::panic::catch_unwind(run).is_ok(), isa.supported(), "{isa:?}");
        }
    }

    #[test]
    fn planar_f32_dot_matches_scalar_and_decoded() {
        for cols in [1, 100, 128, 256, 300] {
            let w = random_matrix(2, cols, 41);
            let x = randn_vec(cols, 42);
            let mut row = vec![0i8; cols];
            w.decode_row(1, &mut row);
            let want: f32 = x.iter().zip(&row).map(|(&a, &b)| a * b as f32).sum();
            assert!((dot_planar2_f32(&x, w.row(1)) - want).abs() < 1e-4, "cols {cols}");
            assert!((dot_planar2_f32_scalar(&x, w.row(1)) - want).abs() < 1e-4, "cols {cols}");
        }
    }

    #[test]
    fn i8_kernel_matches_fake_quant_reference() {
        let (tokens, out, inp) = (4, 19, 70);
        let w = random_matrix(out, inp, 9);
        let x = randn_vec(tokens * inp, 10);
        let mut xf = vec![0.0; x.len()];
        for (src, dst) in x.chunks(inp).zip(xf.chunks_mut(inp)) {
            crate::quant::fake_quantize_row_i8(src, dst);
        }
        let q = QuantizedRows::quantize(&x, inp);
        for layout in [TernaryLayout::Planar2, TernaryLayout::OneHot3] {
            let mut y = vec![0.0; tokens * out];
            matmul_i8(&q, &w.to_layout(layout), &mut y);
            assert_close(&y, &reference(&xf, tokens, &w), 1e-4);
        }
    }

    #[test]
    fn transposed_kernel_matches_reference() {
        let (tokens, out, inp) = (5, 12, 9);
        let w = random_matrix(out, inp, 13);
        let dy = randn_vec(tokens * out, 14);
        let mut dx = vec![0.0; tokens * inp];
        matmul_transposed_f32(&dy, tokens, &w, &mut dx);
        assert_close(&dx, &naive_matmul(&dy, &w.to_f32(), tokens, out, inp), 1e-4);
    }
}
