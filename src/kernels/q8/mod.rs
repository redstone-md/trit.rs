//! Kernels for [`Q8Matrix`] weights (int8 codes, `f16` scale per 32 values).
//! A weight costs one byte of memory traffic. On x86-64 with AVX2 the product
//! quantises the activations the same way and reduces whole blocks with
//! integer dot products (module `int8`); elsewhere codes are widened to `f32`.

#[cfg(target_arch = "x86_64")]
mod int8;

use super::par::for_each_output;
use crate::dtype::Half;
use crate::quant::{Q8Matrix, Q8_BLOCK};

/// `Σ x[i] · w[i]` for one row: `codes` and its `f16` block `scales`.
#[inline]
pub fn dot(x: &[f32], codes: &[i8], scales: &[u8]) -> f32 {
    assert!(codes.len() >= x.len(), "q8 row shorter than its input");
    #[cfg(target_arch = "x86_64")]
    if super::half::has_simd() {
        // SAFETY: AVX2 and FMA were detected; lengths were checked above.
        return unsafe { dot_avx2(x, codes, scales) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on AArch64; lengths were checked above.
        unsafe { super::neon::q8_dot(x, codes, scales) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    dot_scalar(x, codes, scales)
}

/// `y += alpha · w` for one row, given as in [`dot`].
#[inline]
pub fn axpy(alpha: f32, codes: &[i8], scales: &[u8], y: &mut [f32]) {
    assert!(codes.len() >= y.len(), "q8 row shorter than its output");
    #[cfg(target_arch = "x86_64")]
    if super::half::has_simd() {
        // SAFETY: AVX2 and FMA were detected.
        return unsafe { axpy_avx2(alpha, codes, scales, y) };
    }
    axpy_blocks(alpha, codes, scales, y)
}

/// [`axpy_blocks`] in vectors.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(alpha: f32, codes: &[i8], scales: &[u8], y: &mut [f32]) {
    axpy_blocks(alpha, codes, scales, y)
}

/// The loops index, since iterators are not inlined into [`axpy_avx2`].
#[inline(always)]
fn axpy_blocks(alpha: f32, codes: &[i8], scales: &[u8], y: &mut [f32]) {
    let (blocks, rest) = y.as_chunks_mut::<Q8_BLOCK>();
    let (whole, last) = codes.split_at(blocks.len() * Q8_BLOCK);
    let whole = whole.as_chunks::<Q8_BLOCK>().0;
    for b in 0..blocks.len() {
        let factor = alpha * Half::F16.get(scales, b);
        for i in 0..Q8_BLOCK {
            blocks[b][i] += factor * f32::from(whole[b][i]);
        }
    }
    if !rest.is_empty() {
        super::vector::axpy_with(alpha * Half::F16.get(scales, blocks.len()), last, rest);
    }
}

pub fn dot_scalar(x: &[f32], codes: &[i8], scales: &[u8]) -> f32 {
    x.chunks(Q8_BLOCK)
        .zip(codes.chunks(Q8_BLOCK))
        .enumerate()
        .map(|(b, (x, c))| Half::F16.get(scales, b) * x.iter().zip(c).map(|(&x, &c)| x * c as f32).sum::<f32>())
        .sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(x: &[f32], codes: &[i8], scales: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let full = x.len() / Q8_BLOCK;
    let mut total = _mm256_setzero_ps();
    for b in 0..full {
        let (xb, cb) = (x.as_ptr().add(b * Q8_BLOCK), codes.as_ptr().add(b * Q8_BLOCK));
        let mut acc = _mm256_setzero_ps();
        for k in 0..Q8_BLOCK / 8 {
            let c = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(cb.add(8 * k) as *const __m128i)));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(xb.add(8 * k)), c, acc);
        }
        total = _mm256_fmadd_ps(acc, _mm256_set1_ps(Half::F16.get(scales, b)), total);
    }
    let s = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let head = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)));
    let done = full * Q8_BLOCK;
    head + tail(x, codes, scales, done)
}

/// Scalar dot of the last, partial block starting at `from` (block aligned).
pub(crate) fn tail(x: &[f32], codes: &[i8], scales: &[u8], from: usize) -> f32 {
    if from >= x.len() {
        return 0.0;
    }
    Half::F16.get(scales, from / Q8_BLOCK) * x[from..].iter().zip(&codes[from..]).map(|(&x, &c)| x * c as f32).sum::<f32>()
}

/// `y[t, j] = Σ_i x[t, i] · W[j, i]`.
pub fn matmul(x: &[f32], tokens: usize, w: &Q8Matrix, y: &mut [f32]) {
    let inp = w.cols();
    assert_eq!(x.len(), tokens * inp, "input buffer has wrong size");
    #[cfg(target_arch = "x86_64")]
    if let Some(kernel) = int8_kernel() {
        let quantized: Vec<int8::Q8Activations> = x.chunks(inp).map(int8::Q8Activations::quantize).collect();
        let done = inp / Q8_BLOCK * Q8_BLOCK;
        for_each_output(
            w.rows(),
            inp,
            tokens,
            y,
            || (),
            |_, j, col| {
                let (codes, scales) = (w.row(j), w.row_scales(j));
                for (t, dst) in col.iter_mut().enumerate() {
                    // SAFETY: the features were detected; a row covers every
                    // whole block of its input.
                    *dst = unsafe { kernel(&quantized[t], codes, scales) } + tail(&x[t * inp..(t + 1) * inp], codes, scales, done);
                }
            },
        );
        return;
    }
    for_each_output(
        w.rows(),
        inp,
        tokens,
        y,
        || (),
        |_, j, col| {
            let (codes, scales) = (w.row(j), w.row_scales(j));
            for (t, dst) in col.iter_mut().enumerate() {
                *dst = dot(&x[t * inp..(t + 1) * inp], codes, scales);
            }
        },
    );
}

/// The integer kernel of the selected instruction set, if it has one.
#[cfg(target_arch = "x86_64")]
fn int8_kernel() -> Option<int8::Kernel> {
    use super::ternary::{isa, Isa};
    if !super::half::has_simd() {
        return None;
    }
    match isa() {
        Isa::Avx512Vnni => Some(int8::dot_evex),
        Isa::AvxVnni => Some(int8::dot_vnni),
        Isa::Avx2 => Some(int8::dot_avx2),
        Isa::Scalar => None,
    }
}

/// `dx[t, i] += Σ_j dy[t, j] · W[j, i]` (gradient w.r.t. the input).
pub fn matmul_transposed(dy: &[f32], tokens: usize, w: &Q8Matrix, dx: &mut [f32]) {
    super::vector::accumulate_rows(dy, tokens, w.shape(), |r, out| w.row_f32(r, out), dx);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every integer kernel equals the `f32` product of the dequantised
    /// operands, over group-sized and ragged block counts.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn integer_kernels_are_exact_on_quantised_activations() {
        use super::super::ternary::Isa;
        let kernels: [(Isa, int8::Kernel); 3] =
            [(Isa::Avx2, int8::dot_avx2), (Isa::AvxVnni, int8::dot_vnni), (Isa::Avx512Vnni, int8::dot_evex)];
        for inp in [32, 256, 352, 2048] {
            let w = Q8Matrix::quantize(&randn_vec(3 * inp, 7), 3, inp).unwrap();
            let x = randn_vec(inp, 8);
            let q = int8::Q8Activations::quantize(&x);
            let xd = q.dequantize();
            for j in 0..3 {
                let reference = dot_scalar(&xd, w.row(j), w.row_scales(j));
                for (isa, kernel) in kernels {
                    if isa.supported() && super::super::half::has_simd() {
                        // SAFETY: the CPU supports `isa`, AVX2, FMA and F16C; the row covers `q`.
                        let got = unsafe { kernel(&q, w.row(j), w.row_scales(j)) };
                        assert!((got - reference).abs() <= 1e-4 * (1.0 + reference.abs()), "{isa:?} {inp}: {got} vs {reference}");
                    }
                }
            }
        }
    }
    use crate::kernels::gemm::transpose;
    use crate::testing::{assert_close, naive_matmul, randn_vec};

    /// The activations `matmul` computes with: quantised whole blocks on the
    /// integer path (the ragged tail stays `f32`), else `x` itself.
    fn effective_input(x: &[f32], inp: usize) -> Vec<f32> {
        #[cfg(target_arch = "x86_64")]
        if int8_kernel().is_some() {
            return x
                .chunks(inp)
                .flat_map(|row| {
                    let mut q = int8::Q8Activations::quantize(row).dequantize();
                    q.extend_from_slice(&row[q.len()..]);
                    q
                })
                .collect();
        }
        let _ = inp;
        x.to_vec()
    }

    #[test]
    fn kernels_match_dequantised_reference() {
        for &(tokens, out, inp) in &[(1, 5, 7), (3, 17, 64), (2, 9, 100)] {
            let w = Q8Matrix::quantize(&randn_vec(out * inp, 1), out, inp).unwrap();
            let wf = w.to_f32();
            let x = randn_vec(tokens * inp, 2);
            let mut y = vec![0.0; tokens * out];
            matmul(&x, tokens, &w, &mut y);
            assert_close(&y, &naive_matmul(&effective_input(&x, inp), &transpose(&wf, out, inp), tokens, inp, out), 1e-4);
            assert!((dot(&x[..inp], w.row(1), w.row_scales(1)) - dot_scalar(&x[..inp], w.row(1), w.row_scales(1))).abs() < 1e-4);
            let dy = randn_vec(tokens * out, 3);
            let mut dx = vec![0.0; tokens * inp];
            matmul_transposed(&dy, tokens, &w, &mut dx);
            assert_close(&dx, &naive_matmul(&dy, &wf, tokens, out, inp), 1e-4);
        }
    }
}
