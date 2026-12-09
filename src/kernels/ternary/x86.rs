//! AVX2 implementations of the single-row ternary dot products.

use super::{dot_i8_scalar, planar2_f32_tail};
use crate::quant::{PLANAR_BLOCK, PLANAR_BLOCK_BYTES};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot_i8_avx2(x: &[i8], w: &[i8]) -> i32 {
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn dot_planar2_f32_avx2(x: &[f32], row: &[u8]) -> f32 {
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
