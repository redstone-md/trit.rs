//! Matrix kernels for packed ternary weights.
//!
//! A ternary dot product needs no multiplications: every weight either adds,
//! subtracts or skips an activation. With int8 activations the AVX2 path uses
//! `vpsignb` (`x · sign(w)`), which is exactly a ternary multiply, followed by
//! `vpmaddubsw`/`vpmaddwd` horizontal accumulation into `i32` lanes.
//!
//! Each kernel decodes a weight row once (byte → 2 weights via a 256-entry
//! table) and reuses it for every token in the batch.

use std::sync::OnceLock;

use rayon::prelude::*;

use super::gemm::transpose;
use super::vector::{axpy_with, dot_with};
use crate::quant::{quantize_row_i8, PackedTernary};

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
    let s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    let s = _mm_hadd_epi32(s, s);
    let s = _mm_hadd_epi32(s, s);
    _mm_cvtsi128_si32(s) + dot_i8_scalar(&x[i..n], &w[i..n])
}

/// Evaluate `f(row_index, decoded_row, out_column)` for every weight row in
/// parallel, writing a `[tokens, out]` result.
fn for_each_row(w: &PackedTernary, tokens: usize, y: &mut [f32], f: impl Fn(&[i8], &mut [f32]) + Sync) {
    let (out, inp) = w.shape();
    assert_eq!(y.len(), tokens * out, "output buffer has wrong size");
    let run = |yt: &mut [f32]| {
        yt.par_chunks_mut(tokens).enumerate().with_min_len(MIN_ROWS_PER_TASK).for_each_init(
            || vec![0i8; inp],
            |row, (j, col)| {
                w.decode_row(j, row);
                f(row, col);
            },
        );
    };
    if tokens == 1 {
        run(y);
    } else {
        let mut yt = vec![0.0; out * tokens];
        run(&mut yt);
        y.copy_from_slice(&transpose(&yt, out, tokens));
    }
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

/// Activations quantised to int8, one scale per token row.
pub struct QuantizedRows {
    pub values: Vec<i8>,
    pub scales: Vec<f32>,
    pub width: usize,
}

impl QuantizedRows {
    pub fn quantize(x: &[f32], width: usize) -> Self {
        let tokens = x.len() / width;
        let mut values = vec![0i8; x.len()];
        let mut scales = vec![0.0; tokens];
        values
            .par_chunks_mut(width)
            .zip(scales.par_iter_mut())
            .zip(x.par_chunks(width))
            .for_each(|((q, s), row)| *s = quantize_row_i8(row, q));
        Self { values, scales, width }
    }

    pub fn tokens(&self) -> usize {
        self.scales.len()
    }

    pub fn row(&self, t: usize) -> &[i8] {
        &self.values[t * self.width..(t + 1) * self.width]
    }
}

/// `y[t, j] = scale · s_t · Σ_i q[t, i] · W[j, i]` with int8 activations.
pub fn matmul_i8(x: &QuantizedRows, w: &PackedTernary, y: &mut [f32]) {
    assert_eq!(x.width, w.cols(), "activation width mismatch");
    let scale = w.scale();
    for_each_row(w, x.tokens(), y, |row, col| {
        for (t, dst) in col.iter_mut().enumerate() {
            *dst = dot_i8(x.row(t), row) as f32 * x.scales[t] * scale;
        }
    });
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
        PackedTernary::quantize(&randn_vec(rows * cols, seed), rows, cols).unwrap()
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
        let mut y = vec![0.0; tokens * out];
        matmul_i8(&q, &w, &mut y);
        assert_close(&y, &reference(&xf, tokens, &w), 1e-4);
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
