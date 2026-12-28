//! AVX-512 VNNI implementation of the `Planar2` row runs: two rows at once,
//! one in each half of a `zmm` register.
//!
//! Every token's activations are broadcast to both halves, so each half goes
//! through exactly the operations of the 256-bit kernel ([`evex`]) on its row
//! and gives the same output bit for bit; the decoding of the codes, the
//! integer dot products and the scaling take half as many instructions per
//! row. The tile stays at [`MAX_TILE`](super::MAX_TILE) tokens: twice as many
//! would fit the registers, but their activations not L1.

use std::arch::x86_64::*;

use super::x86::{evex, prefetch_ahead};
use super::{finish, Partial, ScaledToken};
use crate::quant::{PLANAR_BLOCK, PLANAR_BLOCK_BYTES};

/// Blocks sharing one vector of scales per row.
const GROUP: usize = 8;

/// [`evex::scaled_rows`] in pairs of rows, an odd last one on its own.
///
/// # Safety
///
/// As for [`evex::scaled_rows`]; the CPU supports AVX-512 F, BW, DQ, VL and
/// VNNI.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c")]
pub(super) unsafe fn scaled_rows<const T: usize>(
    rows: &[u8],
    row_bytes: usize,
    raw: Option<&[u8]>,
    tensor: f32,
    x: &[ScaledToken; T],
    out: &mut [f32],
) {
    let blocks = row_bytes / PLANAR_BLOCK_BYTES;
    let ptrs = x.map(|t| t.x.as_ptr());
    let (tensor_v, mask) = (_mm512_set1_ps(tensor), _mm512_set1_epi8(0b11));
    // `s_w · s_x` of every block of the group: the first row's, then the second's.
    let mut combined = [[0.0f32; 2 * GROUP]; T];
    let mut pairs = out.chunks_exact_mut(2 * T);
    let mut r = 0;
    for outs in &mut pairs {
        let row = rows.as_ptr().add(r * row_bytes);
        prefetch_ahead(rows, r * row_bytes, 2 * row_bytes);
        let mut total = [_mm512_setzero_ps(); T];
        for first in (0..blocks).step_by(GROUP) {
            let sw = match raw {
                Some(raw) => {
                    let of = |r: usize| _mm_loadu_si128(raw.as_ptr().add((r * blocks + first) * 2) as *const __m128i);
                    _mm512_mul_ps(tensor_v, _mm512_cvtph_ps(_mm256_set_m128i(of(r + 1), of(r))))
                }
                None => tensor_v,
            };
            for ((c, y), t) in combined.iter_mut().zip(&mut total).zip(x) {
                let sx = _mm512_broadcast_f32x8(_mm256_loadu_ps(t.scales.as_ptr().add(first)));
                let offsets = _mm512_broadcast_f32x8(_mm256_loadu_ps(t.offsets.as_ptr().add(first)));
                _mm512_storeu_ps(c.as_mut_ptr(), _mm512_mul_ps(sw, sx));
                *y = _mm512_fnmadd_ps(sw, offsets, *y);
            }
            for blk in first..blocks.min(first + GROUP) {
                let at = row.add(blk * PLANAR_BLOCK_BYTES);
                let halves = [at, at.add(row_bytes)].map(|p| _mm256_loadu_si256(p as *const __m256i));
                let packed = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(halves[0]), halves[1]);
                let codes = [
                    _mm512_and_si512(packed, mask),
                    _mm512_and_si512(_mm512_srli_epi16::<2>(packed), mask),
                    _mm512_and_si512(_mm512_srli_epi16::<4>(packed), mask),
                    _mm512_and_si512(_mm512_srli_epi16::<6>(packed), mask),
                ];
                for ((y, &x), c) in total.iter_mut().zip(&ptrs).zip(&combined) {
                    let xb = x.add(blk * PLANAR_BLOCK) as *const __m256i;
                    let mut sums = _mm512_setzero_si512();
                    for (k, &codes) in codes.iter().enumerate() {
                        sums = _mm512_dpbusd_epi32(sums, codes, _mm512_broadcast_i64x4(_mm256_loadu_si256(xb.add(k))));
                    }
                    let scale = _mm512_set1_ps(c[blk - first]);
                    let scale = _mm512_mask_broadcastss_ps(scale, 0xff00, _mm_load_ss(&c[blk - first + GROUP]));
                    *y = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sums), scale, *y);
                }
            }
        }
        let (upper, lower) = outs.split_at_mut(T);
        for ((a, b), y) in upper.iter_mut().zip(lower).zip(total) {
            let mut lanes: [Partial; 2] = [[0.0; 8]; 2];
            _mm512_storeu_ps(lanes.as_mut_ptr().cast(), y);
            (*a, *b) = (finish(&lanes[0]), finish(&lanes[1]));
        }
        r += 2;
    }
    let last = pairs.into_remainder();
    if !last.is_empty() {
        let raw = raw.map(|raw| &raw[r * blocks * 2..]);
        evex::scaled_rows(&rows[r * row_bytes..], row_bytes, raw, tensor, x, last);
    }
}
