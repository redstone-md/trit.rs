//! 256-bit implementations (AVX2, AVX-VNNI, AVX-512 VNNI) of the `Planar2` tile kernels.

use super::{tile_acc, Partial, ScaledToken, TileRows};
use crate::quant::{PLANAR_BLOCK, PLANAR_BLOCK_BYTES};

/// AVX2 tiles: `vpmaddubsw` multiplies the unsigned codes with the signed
/// activations (pair sums stay far below `i16` saturation), `vpmaddwd`
/// widens; with VNNI `vpdpbusd` does both in one instruction.
macro_rules! avx2_tiles {
    ($module:ident, $features:literal, $features_f16c:literal, $block_sum:ident) => {
        pub(super) mod $module {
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
            pub(in super::super) unsafe fn sums<const T: usize>(row: &[u8], x: &[&[i8]; T]) -> [i32; T] {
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

            /// [`scaled`] of every row of `w`, row `r` adding to
            /// `acc[r * acc_stride..]`.
            #[target_feature(enable = $features)]
            pub(in super::super) unsafe fn scaled_tile<const T: usize>(
                w: TileRows<'_>,
                x: &[ScaledToken; T],
                acc: &mut [Partial],
                acc_stride: usize,
            ) {
                for r in 0..w.rows {
                    scaled(w.row(r), w.scales(r), x, tile_acc(acc, r, acc_stride));
                }
            }

            #[inline]
            #[target_feature(enable = $features)]
            unsafe fn scaled<const T: usize>(row: &[u8], w_scales: &[f32], x: &[ScaledToken; T], partials: &mut [Partial; T]) {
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

            /// [`scaled`] and [`finish`](super::super::finish) of a run of
            /// consecutive rows (`row_bytes` each) in one call, converting each
            /// row's `f16` block scales (`raw`, else the `tensor` scale alone)
            /// in registers: the arithmetic of a row is the same, operation for
            /// operation, so a token gets the same output either way.
            /// `out[r * T + t]` receives row `r`, token `t`.
            ///
            /// With `raw`, every row must have a whole number of [`GROUP`]s.
            #[target_feature(enable = $features_f16c)]
            pub(in super::super) unsafe fn scaled_rows<const T: usize>(
                rows: &[u8],
                row_bytes: usize,
                raw: Option<&[u8]>,
                tensor: f32,
                x: &[ScaledToken; T],
                out: &mut [f32],
            ) {
                let blocks = row_bytes / PLANAR_BLOCK_BYTES;
                let ptrs = x.map(|t| t.x.as_ptr());
                let tensor_v = _mm256_set1_ps(tensor);
                let mut combined = [[0.0f32; GROUP]; T];
                for (r, outs) in out.chunks_exact_mut(T).enumerate() {
                    let row = rows.as_ptr().add(r * row_bytes);
                    prefetch_ahead(rows, r * row_bytes, row_bytes);
                    let mut total = [_mm256_setzero_ps(); T];
                    for first in (0..blocks).step_by(GROUP) {
                        let sw = match raw {
                            Some(raw) => _mm256_mul_ps(
                                tensor_v,
                                _mm256_cvtph_ps(_mm_loadu_si128(raw.as_ptr().add((r * blocks + first) * 2) as *const __m128i)),
                            ),
                            None => tensor_v,
                        };
                        for ((c, y), t) in combined.iter_mut().zip(&mut total).zip(x) {
                            _mm256_storeu_ps(c.as_mut_ptr(), _mm256_mul_ps(sw, _mm256_loadu_ps(t.scales.as_ptr().add(first))));
                            *y = _mm256_fnmadd_ps(sw, _mm256_loadu_ps(t.offsets.as_ptr().add(first)), *y);
                        }
                        for blk in first..blocks.min(first + GROUP) {
                            let sums = block(row.add(blk * PLANAR_BLOCK_BYTES), &ptrs, blk);
                            for ((y, s), c) in total.iter_mut().zip(sums).zip(&combined) {
                                *y = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(c[blk - first]), *y);
                            }
                        }
                    }
                    for (o, y) in outs.iter_mut().zip(total) {
                        let mut lanes = [0.0f32; 8];
                        _mm256_storeu_ps(lanes.as_mut_ptr(), y);
                        *o = super::super::finish(&lanes);
                    }
                }
            }
        }
    };
}

/// Distance of [`prefetch_ahead`]: two rows of a 4096-wide matrix. A thread
/// claims runs of rows that are not adjacent in memory, and the hardware
/// prefetchers (weak or disabled on many virtual machines) restart on each.
const PREFETCH_BYTES: usize = 1024;

/// Prefetch the weights [`PREFETCH_BYTES`] past the `len` bytes from `at` on,
/// within the run `rows`.
#[inline(always)]
pub(super) fn prefetch_ahead(rows: &[u8], at: usize, len: usize) {
    let from = at + PREFETCH_BYTES;
    for line in (from..rows.len().min(from + len)).step_by(64) {
        // SAFETY: a prefetch does not access memory; SSE is baseline on x86-64.
        unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(rows.as_ptr().wrapping_add(line) as *const i8) };
    }
}

/// `i32` lanes of `Σ codes · x` over one block (`vpmaddubsw` + `vpmaddwd`).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn maddubs_block(codes: &[std::arch::x86_64::__m256i; 4], x: &[std::arch::x86_64::__m256i; 4]) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let s01 = _mm256_add_epi16(_mm256_maddubs_epi16(codes[0], x[0]), _mm256_maddubs_epi16(codes[1], x[1]));
    let s23 = _mm256_add_epi16(_mm256_maddubs_epi16(codes[2], x[2]), _mm256_maddubs_epi16(codes[3], x[3]));
    _mm256_madd_epi16(_mm256_add_epi16(s01, s23), _mm256_set1_epi16(1))
}

/// `i32` lanes of `Σ codes · x` over one block (`vpdpbusd`), in the encoding
/// of either extension.
macro_rules! dpbusd_block {
    ($name:ident, $features:literal, $dpbusd:ident) => {
        #[inline]
        #[target_feature(enable = $features)]
        unsafe fn $name(codes: &[std::arch::x86_64::__m256i; 4], x: &[std::arch::x86_64::__m256i; 4]) -> std::arch::x86_64::__m256i {
            // One accumulation chain: the tiles keep several chains in flight,
            // and a chain needs no zeroing or merging of partial sums.
            let mut acc = std::arch::x86_64::_mm256_setzero_si256();
            for (c, x) in codes.iter().zip(x) {
                acc = std::arch::x86_64::$dpbusd(acc, *c, *x);
            }
            acc
        }
    };
}

dpbusd_block!(dpbusd_vex, "avx2,avxvnni", _mm256_dpbusd_avx_epi32);
dpbusd_block!(dpbusd_evex, "avx512vl,avx512vnni", _mm256_dpbusd_epi32);

avx2_tiles!(avx2, "avx2,fma", "avx2,fma,f16c", maddubs_block);
avx2_tiles!(vnni, "avx2,fma,avxvnni", "avx2,fma,f16c,avxvnni", dpbusd_vex);
avx2_tiles!(evex, "avx512vl,avx512vnni", "avx512vl,avx512vnni,f16c", dpbusd_evex);
