//! Integer path of the [`crate::quant::Q8Matrix`] product on x86-64: activations quantised
//! like the weights (int8 codes, one scale per [`Q8_BLOCK`] values) and every
//! block reduced with one 32-lane integer dot product, as llama.cpp does for
//! `Q8_0` weights. The `f32` path widens and converts every code instead,
//! which made the output head the most expensive matrix of a decoded token.
//!
//! The product of two signed bytes goes through the unsigned × signed
//! instructions with the sign trick: `|w| · (sign(w) · x)`. Codes lie in
//! `[-127, 127]`, so `vpmaddubsw` pair sums stay below `i16` saturation.

use std::arch::x86_64::*;

use crate::kernels::pool;
use crate::quant::{quantize_row_i8, Q8_BLOCK};

/// Blocks quantised by a parallel task: about two microseconds of work.
const TASK: usize = 64;

/// One token's activations as int8 codes with an `f32` scale per block.
pub struct Q8Activations {
    codes: Vec<i8>,
    scales: Vec<f32>,
}

impl Q8Activations {
    /// Quantise the whole blocks of `x` (a partial last block is left to the
    /// caller's `f32` tail).
    pub fn quantize(x: &[f32]) -> Self {
        let blocks = x.len() / Q8_BLOCK;
        let mut codes = vec![0i8; blocks * Q8_BLOCK];
        let mut scales = vec![0.0f32; blocks];
        // The workers are waiting for the product anyway.
        pool::for_each_chunk_pair(&mut codes, TASK * Q8_BLOCK, &mut scales, TASK, |i, codes, scales| {
            let blocks = &x.as_chunks::<Q8_BLOCK>().0[i * TASK..];
            for ((block, out), s) in blocks.iter().zip(codes.as_chunks_mut::<Q8_BLOCK>().0).zip(scales) {
                *s = quantize_row_i8(block, out);
            }
        });
        Self { codes, scales }
    }

    /// Whole blocks covered.
    pub fn blocks(&self) -> usize {
        self.scales.len()
    }

    /// The values the codes stand for.
    #[cfg(test)]
    pub fn dequantize(&self) -> Vec<f32> {
        self.codes.chunks(Q8_BLOCK).zip(&self.scales).flat_map(|(c, &s)| c.iter().map(move |&c| c as f32 * s)).collect()
    }
}

/// Signature of the integer row kernels.
pub type Kernel = unsafe fn(&Q8Activations, &[i8], &[u8]) -> f32;

/// Kernels of one instruction set; `$block` reduces one block to `i32` lanes.
macro_rules! q8_int_kernel {
    ($name:ident, $features:literal, $block:ident) => {
        /// `Σ_b s_w(b) · s_x(b) · Σ_{i ∈ b} w_i · x_i` over the whole blocks of
        /// `x`; `scales` are the row's little-endian `f16` block scales.
        ///
        /// # Safety
        /// The CPU must support the enabled features; `codes` and `scales`
        /// must cover `x.blocks()` blocks.
        #[target_feature(enable = $features)]
        pub unsafe fn $name(x: &Q8Activations, codes: &[i8], scales: &[u8]) -> f32 {
            const GROUP: usize = 8;
            let blocks = x.blocks();
            debug_assert!(codes.len() >= blocks * Q8_BLOCK && scales.len() >= blocks * 2);
            let (xc, wc) = (x.codes.as_ptr(), codes.as_ptr());
            let mut total = _mm256_setzero_ps();
            let mut combined = [0.0f32; GROUP];
            let mut b = 0;
            while b < blocks {
                let n = GROUP.min(blocks - b);
                if n == GROUP {
                    let sw = _mm256_cvtph_ps(_mm_loadu_si128(scales.as_ptr().add(2 * b) as *const __m128i));
                    _mm256_storeu_ps(combined.as_mut_ptr(), _mm256_mul_ps(sw, _mm256_loadu_ps(x.scales.as_ptr().add(b))));
                } else {
                    for (k, c) in combined.iter_mut().enumerate().take(n) {
                        *c = crate::dtype::Half::F16.get(scales, b + k) * x.scales[b + k];
                    }
                }
                for (k, c) in combined.iter().enumerate().take(n) {
                    let off = (b + k) * Q8_BLOCK;
                    let w = _mm256_loadu_si256(wc.add(off) as *const __m256i);
                    let v = _mm256_loadu_si256(xc.add(off) as *const __m256i);
                    let lanes = $block(_mm256_sign_epi8(w, w), _mm256_sign_epi8(v, w));
                    total = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lanes), _mm256_broadcast_ss(c), total);
                }
                b += n;
            }
            let s = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
        }
    };
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn maddubs(a: __m256i, b: __m256i) -> __m256i {
    _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1))
}

#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn dpbusd_vex(a: __m256i, b: __m256i) -> __m256i {
    _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), a, b)
}

#[inline]
#[target_feature(enable = "avx512vl,avx512vnni")]
unsafe fn dpbusd_evex(a: __m256i, b: __m256i) -> __m256i {
    _mm256_dpbusd_epi32(_mm256_setzero_si256(), a, b)
}

q8_int_kernel!(dot_avx2, "avx2,fma,f16c", maddubs);
q8_int_kernel!(dot_vnni, "avx2,fma,f16c,avxvnni", dpbusd_vex);
q8_int_kernel!(dot_evex, "avx512vl,avx512vnni,f16c", dpbusd_evex);
