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

use super::gemm::transpose;
use super::vector::{axpy_with, dot_with};
use crate::quant::{quantize_row_i8, PackedTernary, TernaryLayout, PLANAR_BLOCK, PLANAR_BLOCK_BYTES};

/// Rows per rayon task.
const MIN_ROWS_PER_TASK: usize = 8;

/// Which implementation the integer dot product dispatches to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

/// Best instruction set available on this CPU (detected once).
pub fn isa() -> Isa {
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return Isa::Avx2;
        }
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

/// Evaluate `f(state, j, out_column)` for every weight row `j` in parallel,
/// writing a `[tokens, out]` result. `init` creates per-task scratch state.
fn for_each_output<S>(
    w: &PackedTernary,
    tokens: usize,
    y: &mut [f32],
    init: impl Fn() -> S + Sync + Send,
    f: impl Fn(&mut S, usize, &mut [f32]) + Sync + Send,
) {
    let out = w.rows();
    assert_eq!(y.len(), tokens * out, "output buffer has wrong size");
    let run = |yt: &mut [f32]| {
        yt.par_chunks_mut(tokens).enumerate().with_min_len(MIN_ROWS_PER_TASK).for_each_init(&init, |state, (j, col)| f(state, j, col));
    };
    if tokens == 1 {
        run(y);
    } else {
        let mut yt = vec![0.0; out * tokens];
        run(&mut yt);
        y.copy_from_slice(&transpose(&yt, out, tokens));
    }
}

/// Like [`for_each_output`], handing `f` each weight row decoded to `i8`.
fn for_each_row(w: &PackedTernary, tokens: usize, y: &mut [f32], f: impl Fn(&[i8], &mut [f32]) + Sync + Send) {
    for_each_output(
        w,
        tokens,
        y,
        || vec![0i8; w.cols()],
        |row, j, col| {
            w.decode_row(j, row);
            f(row, col);
        },
    );
}

/// `y[t, j] = scale · Σ_i x[t, i] · W[j, i]` with `f32` activations.
pub fn matmul_f32(x: &[f32], tokens: usize, w: &PackedTernary, y: &mut [f32]) {
    let inp = w.cols();
    assert_eq!(x.len(), tokens * inp, "input buffer has wrong size");
    let scale = w.scale();
    for_each_row(w, tokens, y, |row, col| {
        for (t, dst) in col.iter_mut().enumerate() {
            *dst = scale * dot_with(&x[t * inp..(t + 1) * inp], row);
        }
    });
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
        let mut scales = vec![0.0; tokens];
        values
            .par_chunks_mut(stride)
            .zip(scales.par_iter_mut())
            .zip(x.par_chunks(width))
            .for_each(|((q, s), row)| *s = quantize_row_i8(row, &mut q[..width]));
        let sums = values.par_chunks(stride).map(|q| q.iter().map(|&v| v as i32).sum()).collect();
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

/// `y[t, j] = scale · s_t · Σ_i q[t, i] · W[j, i]` with int8 activations.
pub fn matmul_i8(x: &QuantizedRows, w: &PackedTernary, y: &mut [f32]) {
    assert_eq!(x.width, w.cols(), "activation width mismatch");
    let scale = w.scale();
    match w.layout() {
        TernaryLayout::Planar2 => for_each_output(
            w,
            x.tokens(),
            y,
            || (),
            |_, j, col| {
                let row = w.row(j);
                for (t, dst) in col.iter_mut().enumerate() {
                    *dst = (dot_planar2(x.padded_row(t), row) - x.sums[t]) as f32 * x.scales[t] * scale;
                }
            },
        ),
        TernaryLayout::OneHot3 => for_each_row(w, x.tokens(), y, |row, col| {
            for (t, dst) in col.iter_mut().enumerate() {
                *dst = dot_i8(x.row(t), row) as f32 * x.scales[t] * scale;
            }
        }),
    }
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
        for &(tokens, out, inp) in &[(1, 5, 7), (3, 17, 33), (9, 64, 128)] {
            let w = random_matrix(out, inp, 5);
            let x = randn_vec(tokens * inp, 6);
            let mut y = vec![0.0; tokens * out];
            matmul_f32(&x, tokens, &w, &mut y);
            assert_close(&y, &reference(&x, tokens, &w), 1e-4);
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
