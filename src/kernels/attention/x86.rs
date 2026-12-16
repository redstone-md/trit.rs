//! AVX2 inference attention over 16-bit keys and values ([`HalfBuffer`]).
//!
//! [`attend_rows`] widens every key and value row once per query head, and
//! each `axpy` loads and stores the whole output head once per value row.
//! Here the rows are taken in blocks that stay in L1, the next block
//! prefetched while one is processed. Each key row is widened once per pair
//! of query heads ([`dots_avx2`]); the weighted sum of a block of value rows
//! is accumulated in registers, a slice of the head dimension and up to four
//! heads at a time ([`axpy_rows_avx2`]), so every value row is widened once
//! per slice for all those heads and the outputs are loaded and stored once
//! per block and slice instead of once per row.
//!
//! Every score and output element still goes through exactly the operations
//! of `half::dot` and `half::axpy`, in the same order, so the results are
//! bit-identical to [`attend_rows`]: a query's output depends neither on the
//! kernel nor on the other queries of its batch.
//!
//! [`attend_rows`]: super::attend_rows

use std::ops::Range;

use super::{HalfBuffer, Task};
use crate::dtype::{Half, HALF_BYTES};
use crate::kernels::half::{axpy_rows_avx2, axpy_scalar, dots_avx2};
use crate::kernels::softmax::softmax_inplace;

/// Most key or value rows per block.
const MAX_BLOCK: usize = 64;
/// Bytes of key or value rows per block, well within L1.
const BLOCK_BYTES: usize = 16 << 10;

/// [`KvBuffer::attend`](super::KvBuffer::attend) for 16-bit keys and values.
///
/// # Safety
///
/// AVX2, FMA and F16C are available.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn attend<F: Fn(usize) -> usize>(k: &HalfBuffer, v: &HalfBuffer, t: &Task<F>, p: &mut [f32], o: &mut [f32]) {
    let (d, n) = (t.d, t.keys);
    let heads = o.len() / d;
    let p = &mut p[..heads * n];
    o.fill(0.0);
    if n == 0 {
        return;
    }
    let block = (BLOCK_BYTES / (d * HALF_BYTES)).clamp(1, MAX_BLOCK);
    for first in (0..n).step_by(block) {
        let keys = first..n.min(first + block);
        // The next block of keys (or the first of values) arrives while this
        // one is scored: hardware prefetchers lose track of rows `Hkv · D`
        // apart, or picked by an index.
        if keys.end < n {
            prefetch(k.data, t, keys.end..n.min(keys.end + block));
        } else {
            prefetch(v.data, t, 0..n.min(block));
        }
        let rows = rows(k.data, t, keys.clone());
        let rows = &rows[..keys.len()];
        let mut h = 0;
        while h < heads {
            if heads - h >= 2 {
                score::<2, _>(t, h, rows, first, p, k.half == Half::BF16);
                h += 2;
            } else {
                score::<1, _>(t, h, rows, first, p, k.half == Half::BF16);
                h += 1;
            }
        }
    }
    p.chunks_mut(n).for_each(softmax_inplace);
    for first in (0..n).step_by(block) {
        let keys = first..n.min(first + block);
        prefetch(v.data, t, keys.end..n.min(keys.end + block));
        let rows = rows(v.data, t, keys.clone());
        let rows = &rows[..keys.len()];
        let mut h = 0;
        while h < heads {
            let (p, o) = (&p[h * n..], &mut o[h * d..]);
            h += match heads - h {
                1 => sweep::<1, 8>(rows, p, n, first, o, d, v.half == Half::BF16),
                2 | 3 => sweep::<2, 4>(rows, p, n, first, o, d, v.half == Half::BF16),
                _ => sweep::<4, 2>(rows, p, n, first, o, d, v.half == Half::BF16),
            };
        }
    }
    // The elements past the last multiple of 8, as `half::axpy` leaves them.
    let d8 = d / 8 * 8;
    if d8 < d {
        for i in 0..n {
            let at = (t.at)(i) * HALF_BYTES;
            let w = &v.data[at + d8 * HALF_BYTES..at + d * HALF_BYTES];
            for (oh, p) in o.chunks_exact_mut(d).zip(p.chunks(n)) {
                axpy_scalar(v.half, p[i], w, &mut oh[d8..]);
            }
        }
    }
}

/// The rows `keys` (at most [`MAX_BLOCK`]) of `buf`, `t.d` elements each.
#[inline]
fn rows<'a, F: Fn(usize) -> usize>(buf: &'a [u8], t: &Task<F>, keys: Range<usize>) -> [&'a [u8]; MAX_BLOCK] {
    let mut rows = [&buf[..0]; MAX_BLOCK];
    for (row, i) in rows.iter_mut().zip(keys) {
        let at = (t.at)(i) * HALF_BYTES;
        *row = &buf[at..at + t.d * HALF_BYTES];
    }
    rows
}

/// Start loading the rows `keys` of `buf` into L1.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn prefetch<F: Fn(usize) -> usize>(buf: &[u8], t: &Task<F>, keys: Range<usize>) {
    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
    for i in keys {
        let row = buf.as_ptr().wrapping_add((t.at)(i) * HALF_BYTES);
        for line in (0..t.d * HALF_BYTES).step_by(64) {
            _mm_prefetch::<_MM_HINT_T0>(row.wrapping_add(line) as *const i8);
        }
    }
}

/// Scaled scores of the `M` query heads from `h` on against the key rows
/// `rows`, the first of them key `first`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn score<const M: usize, F: Fn(usize) -> usize>(t: &Task<F>, h: usize, rows: &[&[u8]], first: usize, p: &mut [f32], bf16: bool) {
    let (d, n) = (t.d, t.keys);
    let xs: [&[f32]; M] = std::array::from_fn(|j| &t.q[(h + j) * d..(h + j + 1) * d]);
    for (i, w) in rows.iter().enumerate() {
        for (j, s) in dots_avx2(xs, w, bf16).into_iter().enumerate() {
            p[(h + j) * n + first + i] = t.scale * s;
        }
    }
}

/// Add the value rows `rows` (from key `first` on), weighted by the
/// probabilities `p` (`n` per head), into the first `H` heads of `o` (`d`
/// each), `8·S` elements of each at a time. Returns `H`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn sweep<const H: usize, const S: usize>(
    rows: &[&[u8]],
    p: &[f32],
    n: usize,
    first: usize,
    o: &mut [f32],
    d: usize,
    bf16: bool,
) -> usize {
    let ps: [&[f32]; H] = std::array::from_fn(|j| &p[j * n + first..j * n + first + rows.len()]);
    let (d8, mut col) = (d / 8 * 8, 0);
    while col + 8 * S <= d8 {
        axpy_rows_avx2::<H, S>(rows, col, ps, outputs(o, d, col..col + 8 * S), bf16);
        col += 8 * S;
    }
    while col < d8 {
        axpy_rows_avx2::<H, 1>(rows, col, ps, outputs(o, d, col..col + 8), bf16);
        col += 8;
    }
    H
}

/// Elements `cols` of each of the first `H` heads of `o` (`d` each).
#[inline]
fn outputs<const H: usize>(o: &mut [f32], d: usize, cols: Range<usize>) -> [&mut [f32]; H] {
    let mut heads = o.chunks_exact_mut(d);
    std::array::from_fn(|_| &mut heads.next().expect("too few heads")[cols.clone()])
}
