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
//! `w + 1 ∈ {0, 1, 2}`, and `vpmaddubsw` multiplies them with the activations.
//! `Σ (w + 1)·x − Σ x` then gives the ternary dot product without any decode
//! buffer, so the kernel streams weights at memory bandwidth (as in bitnet.cpp's
//! I2_S). Other paths decode a row once (256-entry tables) and reuse it for
//! every token in the batch.

use std::sync::{Mutex, OnceLock};

use rayon::prelude::*;

use super::gemm::transpose;
#[cfg(target_arch = "aarch64")]
use super::neon;
use super::par::{for_each_output, rows_per_task, PAR_ELEMS};
use super::pool;
use super::vector::{axpy, dot};
use crate::quant::{quantize_row_i8, ActQuant, PackedTernary, TernaryLayout, PLANAR_BLOCK, PLANAR_BLOCK_BYTES};

/// Which implementation the ternary dot products dispatch to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    Scalar,
    /// AVX2 with FMA (every AVX2 CPU since Haswell / Zen).
    #[cfg(target_arch = "x86_64")]
    Avx2,
    /// Baseline AArch64 NEON (e.g. Cortex-A72 in the Raspberry Pi 4).
    #[cfg(target_arch = "aarch64")]
    Neon,
    /// NEON with the ARMv8.2 `sdot` dot product (e.g. Cortex-A76 in the Pi 5).
    #[cfg(target_arch = "aarch64")]
    NeonDot,
}

/// Best instruction set available on this CPU (detected once).
pub fn isa() -> Isa {
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return Isa::Avx2;
        }
        #[cfg(target_arch = "aarch64")]
        return if std::arch::is_aarch64_feature_detected!("dotprod") { Isa::NeonDot } else { Isa::Neon };
        #[allow(unreachable_code)]
        Isa::Scalar
    })
}

/// `Σ x[i] · w[i]` for int8 activations and ternary weights.
#[inline]
pub fn dot_i8(x: &[i8], w: &[i8]) -> i32 {
    match isa() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: AVX2 support was verified at runtime by `isa()`.
        Isa::Avx2 => unsafe { dot_i8_avx2(x, w) },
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

/// `Σ (w[i] + 1) · x[i]` over a `Planar2` row; `x` holds a whole number of
/// 128-element blocks (zero padded).
#[inline]
pub fn dot_planar2(x: &[i8], row: &[u8]) -> i32 {
    match isa() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: AVX2 support was verified at runtime by `isa()`.
        Isa::Avx2 => unsafe { dot_planar2_avx2(x, row) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is baseline on AArch64.
        Isa::Neon => unsafe { neon::dot_planar2(x, row) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `dotprod` was detected at runtime by `isa()`.
        Isa::NeonDot => unsafe { neon::dot_planar2_dotprod(x, row) },
        Isa::Scalar => dot_planar2_scalar(x, row),
    }
}

pub fn dot_planar2_scalar(x: &[i8], row: &[u8]) -> i32 {
    let mut acc = 0i32;
    for (blk, bytes) in row.chunks_exact(PLANAR_BLOCK_BYTES).enumerate() {
        let xb = &x[blk * PLANAR_BLOCK..(blk + 1) * PLANAR_BLOCK];
        for (j, &b) in bytes.iter().enumerate() {
            for g in 0..4 {
                acc += ((b >> (2 * g)) & 0b11) as i32 * xb[g * PLANAR_BLOCK_BYTES + j] as i32;
            }
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_planar2_avx2(x: &[i8], row: &[u8]) -> i32 {
    use std::arch::x86_64::*;
    assert!(x.len() >= row.len() * 4, "activation row must be padded to whole blocks");
    let mask = _mm256_set1_epi8(0b11);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    for (blk, bytes) in row.chunks_exact(PLANAR_BLOCK_BYTES).enumerate() {
        let packed = _mm256_loadu_si256(bytes.as_ptr() as *const __m256i);
        let xb = x.as_ptr().add(blk * PLANAR_BLOCK) as *const __m256i;
        // Codes ≤ 2 and |x| ≤ 127: four pair-sums stay far below i16 saturation.
        let w0 = _mm256_and_si256(packed, mask);
        let w1 = _mm256_and_si256(_mm256_srli_epi16::<2>(packed), mask);
        let w2 = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask);
        let w3 = _mm256_and_si256(_mm256_srli_epi16::<6>(packed), mask);
        let s01 =
            _mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256(xb)), _mm256_maddubs_epi16(w1, _mm256_loadu_si256(xb.add(1))));
        let s23 = _mm256_add_epi16(
            _mm256_maddubs_epi16(w2, _mm256_loadu_si256(xb.add(2))),
            _mm256_maddubs_epi16(w3, _mm256_loadu_si256(xb.add(3))),
        );
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_add_epi16(s01, s23), ones16));
    }
    hsum_epi32(acc)
}

/// `Σ_b scales[b] · Σ_{i ∈ b} (w[i] + 1) · x[i]` over the 128-element blocks
/// of a `Planar2` row: the block-scaled form of [`dot_planar2`].
#[inline]
pub fn dot_planar2_scaled(x: &[i8], row: &[u8], scales: &[f32]) -> f32 {
    assert!(scales.len() * PLANAR_BLOCK_BYTES >= row.len(), "one scale per block");
    match isa() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: AVX2 and FMA support was verified at runtime by `isa()`.
        Isa::Avx2 => unsafe { dot_planar2_scaled_avx2(x, row, scales) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is baseline on AArch64.
        Isa::Neon => unsafe { neon::dot_planar2_scaled(x, row, scales) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `dotprod` was detected at runtime by `isa()`.
        Isa::NeonDot => unsafe { neon::dot_planar2_scaled_dotprod(x, row, scales) },
        Isa::Scalar => dot_planar2_scaled_scalar(x, row, scales),
    }
}

pub fn dot_planar2_scaled_scalar(x: &[i8], row: &[u8], scales: &[f32]) -> f32 {
    row.chunks_exact(PLANAR_BLOCK_BYTES)
        .enumerate()
        .map(|(b, bytes)| dot_planar2_scalar(&x[b * PLANAR_BLOCK..(b + 1) * PLANAR_BLOCK], bytes) as f32 * scales[b])
        .sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_planar2_scaled_avx2(x: &[i8], row: &[u8], scales: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    assert!(x.len() >= row.len() * 4, "activation row must be padded to whole blocks");
    let mask = _mm256_set1_epi8(0b11);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    for (blk, bytes) in row.chunks_exact(PLANAR_BLOCK_BYTES).enumerate() {
        let packed = _mm256_loadu_si256(bytes.as_ptr() as *const __m256i);
        let xb = x.as_ptr().add(blk * PLANAR_BLOCK) as *const __m256i;
        let w0 = _mm256_and_si256(packed, mask);
        let w1 = _mm256_and_si256(_mm256_srli_epi16::<2>(packed), mask);
        let w2 = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask);
        let w3 = _mm256_and_si256(_mm256_srli_epi16::<6>(packed), mask);
        let s01 =
            _mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256(xb)), _mm256_maddubs_epi16(w1, _mm256_loadu_si256(xb.add(1))));
        let s23 = _mm256_add_epi16(
            _mm256_maddubs_epi16(w2, _mm256_loadu_si256(xb.add(2))),
            _mm256_maddubs_epi16(w3, _mm256_loadu_si256(xb.add(3))),
        );
        let block = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_add_epi16(s01, s23), ones16));
        acc = _mm256_fmadd_ps(block, _mm256_set1_ps(*scales.get_unchecked(blk)), acc);
    }
    hsum_ps(acc)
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
        Isa::Avx2 => unsafe { dot_planar2_f32_avx2(x, row) },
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
    return isa() == Isa::Avx2;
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
/// With AVX2 a single token reads each `Planar2` row straight from its 2-bit
/// codes; otherwise each row is decoded once to `f32` and reused for every token.
pub fn matmul_f32(x: &[f32], tokens: usize, w: &PackedTernary, y: &mut [f32]) {
    let inp = w.cols();
    assert_eq!(x.len(), tokens * inp, "input buffer has wrong size");
    let scale = w.scale();
    // Elsewhere decoding whole rows (block LUT + vectorised dot) is faster.
    if tokens == 1 && w.layout() == TernaryLayout::Planar2 && w.block_scales().is_none() && has_fused_f32() {
        return for_each_output(w.rows(), inp, 1, y, || (), |_, j, col| col[0] = scale * dot_planar2_f32(x, w.row(j)));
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
/// ([`ActQuant::Block`]) and the level sum of every block (for the `w + 1`
/// code offset of `Planar2`).
pub struct QuantizedRows {
    values: Vec<i8>,
    /// One scale per scale group (`groups` per token).
    scales: Vec<f32>,
    /// `Σ q` of every 128-element block.
    block_sums: Vec<i32>,
    /// `Σ q` of every token.
    sums: Vec<i32>,
    pub width: usize,
    stride: usize,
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
        let blocks = stride / PLANAR_BLOCK;
        let group = mode.group(width);
        let groups = width.div_ceil(group);
        let mut values = vec![0i8; tokens * stride];
        let mut scales = vec![0.0f32; tokens * groups];
        let mut block_sums = vec![0i32; tokens * blocks];
        // One token: levels and group scales, then the level sum of every block.
        let token = |(t, q): (usize, &mut [i8])| -> (Vec<f32>, Vec<i32>) {
            let row = &x[t * width..(t + 1) * width];
            let s = row.chunks(group).zip(q[..width].chunks_mut(group)).map(|(part, out)| quantize_row_i8(part, out)).collect();
            (s, q.chunks(PLANAR_BLOCK).map(|b| b.iter().map(|&v| v as i32).sum()).collect())
        };
        let per_token: Vec<(Vec<f32>, Vec<i32>)> = if x.len() >= PAR_ELEMS {
            values.par_chunks_mut(stride).enumerate().map(token).collect()
        } else {
            values.chunks_mut(stride).enumerate().map(token).collect()
        };
        for (t, (s, bs)) in per_token.into_iter().enumerate() {
            scales[t * groups..(t + 1) * groups].copy_from_slice(&s);
            block_sums[t * blocks..(t + 1) * blocks].copy_from_slice(&bs);
        }
        let sums = block_sums.chunks(blocks.max(1)).map(|b| b.iter().sum()).collect();
        Self { values, scales, block_sums, sums, width, stride, mode }
    }

    pub fn tokens(&self) -> usize {
        self.sums.len()
    }

    pub fn mode(&self) -> ActQuant {
        self.mode
    }

    /// Scale groups per token.
    fn groups(&self) -> usize {
        self.width.div_ceil(self.mode.group(self.width))
    }

    /// Dequantisation scale of token `t`, block `b`.
    #[inline]
    pub fn scale(&self, t: usize, b: usize) -> f32 {
        match self.mode {
            ActQuant::Block => self.scales[t * self.groups() + b],
            _ => self.scales[t],
        }
    }

    /// Levels of row `t` (exactly `width` values).
    pub fn row(&self, t: usize) -> &[i8] {
        &self.padded_row(t)[..self.width]
    }

    /// Levels of row `t` including the zero padding.
    pub fn padded_row(&self, t: usize) -> &[i8] {
        &self.values[t * self.stride..(t + 1) * self.stride]
    }

    fn blocks(&self) -> usize {
        self.stride / PLANAR_BLOCK
    }

    /// Level sums of the blocks of row `t`.
    fn row_block_sums(&self, t: usize) -> &[i32] {
        let n = self.blocks();
        &self.block_sums[t * n..(t + 1) * n]
    }
}

/// Whether `x · Wᵀ` needs per-block scales (else one scale per token and matrix).
fn blockwise(x: &QuantizedRows, w: &PackedTernary) -> bool {
    x.mode == ActQuant::Block || w.block_scales().is_some()
}

/// Per-task scratch of the block-scaled kernels.
#[derive(Default)]
struct BlockScratch {
    /// Effective weight scale of every block of the current row.
    weight: Vec<f32>,
    /// Weight × activation scale of every block for the current token.
    combined: Vec<f32>,
}

/// Output `j` of a `Planar2` matrix for every token:
/// `col[t] = Σ_b s_x(t, b) · s_w(j, b) · Σ_{i ∈ b} q[t, i] · W[j, i]`.
fn planar2_output(x: &QuantizedRows, w: &PackedTernary, j: usize, col: &mut [f32], scratch: &mut BlockScratch) {
    let row = w.row(j);
    if !blockwise(x, w) {
        for (t, dst) in col.iter_mut().enumerate() {
            *dst = (dot_planar2(x.padded_row(t), row) - x.sums[t]) as f32 * x.scale(t, 0) * w.scale();
        }
        return;
    }
    let blocks = x.blocks();
    scratch.weight.clear();
    scratch.weight.extend((0..blocks).map(|b| w.scale_of(j, b)));
    scratch.combined.resize(blocks, 0.0);
    for (t, dst) in col.iter_mut().enumerate() {
        let mut offset = 0.0;
        for (b, ((s, &sw), &sum)) in scratch.combined.iter_mut().zip(&scratch.weight).zip(x.row_block_sums(t)).enumerate() {
            *s = x.scale(t, b) * sw;
            offset += *s * sum as f32;
        }
        *dst = dot_planar2_scaled(x.padded_row(t), row, &scratch.combined) - offset;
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
    assert_eq!(x.width, w.cols(), "activation width mismatch");
    match w.layout() {
        TernaryLayout::Planar2 => for_each_output(w.rows(), w.cols(), x.tokens(), y, BlockScratch::default, |scratch, j, col| {
            planar2_output(x, w, j, col, scratch)
        }),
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
    let separate = |&(x, w): &(&QuantizedRows, &PackedTernary)| {
        let mut y = vec![0.0; x.tokens() * w.rows()];
        matmul_i8(x, w, &mut y);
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
    pool::run(tasks.len(), |i| {
        let (p, first, chunk) = &tasks[i];
        let (x, w) = pairs[*p];
        let mut chunk = chunk.lock().unwrap_or_else(|e| e.into_inner());
        let mut scratch = BlockScratch::default();
        for (r, col) in chunk.chunks_mut(x.tokens()).enumerate() {
            planar2_output(x, w, first + r, col, &mut scratch);
        }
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
                assert_eq!(dot_planar2(x.padded_row(0), w.row(j)) - x.sums[0], want, "cols {cols}");
                assert_eq!(dot_planar2_scalar(x.padded_row(0), w.row(j)) - x.sums[0], want);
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
        let row_scales = [0.5f32, 2.0, 1.5];
        let x = QuantizedRows::quantize(&randn_vec(inp, 52), inp);
        let simd = dot_planar2_scaled(x.padded_row(0), packed.row(3), &row_scales);
        assert!((simd - dot_planar2_scaled_scalar(x.padded_row(0), packed.row(3), &row_scales)).abs() < 1e-3);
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
