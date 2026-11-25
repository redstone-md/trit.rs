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

use std::sync::OnceLock;

use rayon::prelude::*;

#[cfg(target_arch = "aarch64")]
use super::neon;
use super::par::{for_each_output, PAR_ELEMS};
use super::vector::{axpy_with, dot};
use crate::quant::{quantize_row_i8, PackedTernary, TernaryLayout, PLANAR_BLOCK, PLANAR_BLOCK_BYTES};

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

/// Like [`for_each_output`], handing `f` each weight row decoded to `i8`.
fn for_each_row(w: &PackedTernary, tokens: usize, y: &mut [f32], f: impl Fn(&[i8], &mut [f32]) + Sync + Send) {
    for_each_output(
        w.rows(),
        w.cols(),
        tokens,
        y,
        || vec![0i8; w.cols()],
        |row, j, col| {
            w.decode_row(j, row);
            f(row, col);
        },
    );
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
    let s = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
    _mm_cvtss_f32(s) + planar2_f32_tail(x, row, blocks * PLANAR_BLOCK)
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
    if tokens == 1 && w.layout() == TernaryLayout::Planar2 && has_fused_f32() {
        return for_each_output(w.rows(), inp, 1, y, || (), |_, j, col| col[0] = scale * dot_planar2_f32(x, w.row(j)));
    }
    for_each_output(
        w.rows(),
        inp,
        tokens,
        y,
        || (vec![0i8; inp], vec![0.0f32; inp]),
        |(levels, row), j, col| {
            w.decode_row(j, levels);
            row.iter_mut().zip(levels.iter()).for_each(|(r, &l)| *r = l as f32);
            for (t, dst) in col.iter_mut().enumerate() {
                *dst = scale * dot(&x[t * inp..(t + 1) * inp], row);
            }
        },
    );
}

/// Activations quantised to int8: one scale and one level sum per token row.
/// Rows are zero-padded to whole `Planar2` blocks.
pub struct QuantizedRows {
    values: Vec<i8>,
    pub scales: Vec<f32>,
    /// `Σ q` of each row (for the `w + 1` code offset of `Planar2`).
    sums: Vec<i32>,
    pub width: usize,
    stride: usize,
}

impl QuantizedRows {
    pub fn quantize(x: &[f32], width: usize) -> Self {
        let tokens = x.len() / width;
        let stride = TernaryLayout::Planar2.padded_cols(width);
        let mut values = vec![0i8; tokens * stride];
        // Returns the token's scale and level sum.
        let token = |(q, row): (&mut [i8], &[f32])| {
            let scale = quantize_row_i8(row, &mut q[..width]);
            (scale, q.iter().map(|&v| v as i32).sum::<i32>())
        };
        let (scales, sums) = if x.len() >= PAR_ELEMS {
            values.par_chunks_mut(stride).zip(x.par_chunks(width)).map(token).unzip()
        } else {
            values.chunks_mut(stride).zip(x.chunks(width)).map(token).unzip()
        };
        Self { values, scales, sums, width, stride }
    }

    pub fn tokens(&self) -> usize {
        self.scales.len()
    }

    /// Levels of row `t` (exactly `width` values).
    pub fn row(&self, t: usize) -> &[i8] {
        &self.padded_row(t)[..self.width]
    }

    /// Levels of row `t` including the zero padding.
    pub fn padded_row(&self, t: usize) -> &[i8] {
        &self.values[t * self.stride..(t + 1) * self.stride]
    }
}

/// Output `j` of a `Planar2` matrix for every token: `col[t] = scale · s_t · Σ_i q[t, i] · W[j, i]`.
fn planar2_output(x: &QuantizedRows, w: &PackedTernary, j: usize, col: &mut [f32]) {
    let row = w.row(j);
    for (t, dst) in col.iter_mut().enumerate() {
        *dst = (dot_planar2(x.padded_row(t), row) - x.sums[t]) as f32 * x.scales[t] * w.scale();
    }
}

/// `y[t, j] = scale · s_t · Σ_i q[t, i] · W[j, i]` with int8 activations.
pub fn matmul_i8(x: &QuantizedRows, w: &PackedTernary, y: &mut [f32]) {
    assert_eq!(x.width, w.cols(), "activation width mismatch");
    match w.layout() {
        TernaryLayout::Planar2 => for_each_output(w.rows(), w.cols(), x.tokens(), y, || (), |_, j, col| planar2_output(x, w, j, col)),
        TernaryLayout::OneHot3 => for_each_row(w, x.tokens(), y, |row, col| {
            for (t, dst) in col.iter_mut().enumerate() {
                *dst = dot_i8(x.row(t), row) as f32 * x.scales[t] * w.scale();
            }
        }),
    }
}

/// [`matmul_i8`] of one activation batch against several matrices of the same
/// width (e.g. the q/k/v projections), returning one `[tokens, rows]` output
/// per matrix. `Planar2` matrices share a single parallel pass, which saves a
/// thread-pool round trip per matrix in batch-1 decoding.
pub fn matmul_i8_many(x: &QuantizedRows, ws: &[&PackedTernary]) -> Vec<Vec<f32>> {
    let tokens = x.tokens();
    if ws.iter().any(|w| w.layout() != TernaryLayout::Planar2) {
        return ws
            .iter()
            .map(|w| {
                let mut y = vec![0.0; tokens * w.rows()];
                matmul_i8(x, w, &mut y);
                y
            })
            .collect();
    }
    assert!(ws.iter().all(|w| w.cols() == x.width), "activation width mismatch");
    let starts: Vec<usize> = ws.iter().scan(0, |at, w| Some(std::mem::replace(at, *at + w.rows()))).collect();
    let total: usize = ws.iter().map(|w| w.rows()).sum();
    let mut fused = vec![0.0; tokens * total];
    for_each_output(
        total,
        x.width,
        tokens,
        &mut fused,
        || (),
        |_, j, col| {
            let m = starts.partition_point(|&s| s <= j) - 1;
            planar2_output(x, ws[m], j - starts[m], col)
        },
    );
    ws.iter().zip(&starts).map(|(w, &start)| fused.chunks(total).flat_map(|row| &row[start..start + w.rows()]).copied().collect()).collect()
}

/// `dx[t, i] += scale · Σ_j dy[t, j] · W[j, i]` (gradient w.r.t. the input).
pub fn matmul_transposed_f32(dy: &[f32], tokens: usize, w: &PackedTernary, dx: &mut [f32]) {
    let (out, inp) = w.shape();
    assert_eq!(dy.len(), tokens * out);
    assert_eq!(dx.len(), tokens * inp);
    let scale = w.scale();
    let per_task = tokens.div_ceil(rayon::current_num_threads()).max(1);
    dx.par_chunks_mut(per_task * inp).enumerate().for_each(|(c, chunk)| {
        let t0 = c * per_task;
        let mut row = vec![0i8; inp];
        for j in 0..out {
            w.decode_row(j, &mut row);
            for (tt, dst) in chunk.chunks_mut(inp).enumerate() {
                let g = dy[(t0 + tt) * out + j] * scale;
                if g != 0.0 {
                    axpy_with(g, &row, dst);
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
