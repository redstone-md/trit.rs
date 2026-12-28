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
use crate::dtype::HALF_BYTES;
use crate::kernels::half::{axpy_rows_avx2, axpy_scalar, dots_avx2, HalfRow, Lanes};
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
        let rows = rows(k, t, keys.clone());
        score_heads(t, 0..heads, &rows[..keys.len()], first, p);
    }
    p.chunks_mut(n).for_each(softmax_inplace);
    for first in (0..n).step_by(block) {
        let keys = first..n.min(first + block);
        prefetch(v.data, t, keys.end..n.min(keys.end + block));
        let rows = rows(v, t, keys.clone());
        sweep_heads(t, 0..heads, &rows[..keys.len()], first, p, o);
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
fn rows<'a, F: Fn(usize) -> usize>(buf: &HalfBuffer<'a>, t: &Task<F>, keys: Range<usize>) -> [HalfRow<'a>; MAX_BLOCK] {
    let mut rows = [HalfRow { bytes: &buf.data[..0], half: buf.half }; MAX_BLOCK];
    for (row, i) in rows.iter_mut().zip(keys) {
        let at = (t.at)(i) * HALF_BYTES;
        row.bytes = &buf.data[at..at + t.d * HALF_BYTES];
    }
    rows
}

/// Start loading the rows `keys` of `buf` into L1.
#[inline]
pub(super) fn prefetch<F: Fn(usize) -> usize>(buf: &[u8], t: &Task<F>, keys: Range<usize>) {
    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
    for i in keys {
        let row = buf.as_ptr().wrapping_add((t.at)(i) * HALF_BYTES);
        for line in (0..t.d * HALF_BYTES).step_by(64) {
            // SAFETY: a prefetch does not access memory, whatever the address;
            // SSE is baseline on x86-64.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(row.wrapping_add(line) as *const i8) };
        }
    }
}

/// Scaled scores of the query heads `heads` against the key rows `rows`, the
/// first of them key `first`, into `p` (`t.keys` per head).
///
/// # Safety
///
/// AVX2, FMA and F16C are available; every row holds `t.d` elements.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
pub(super) unsafe fn score_heads<W: Lanes, F>(t: &Task<F>, heads: Range<usize>, rows: &[W], first: usize, p: &mut [f32]) {
    let mut h = heads.start;
    while h < heads.end {
        h += match heads.end - h {
            1 => score::<1, _, _>(t, h, rows, first, p),
            _ => score::<2, _, _>(t, h, rows, first, p),
        };
    }
}

/// [`score_heads`] of the `M` heads from `h` on. Returns `M`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn score<const M: usize, W: Lanes, F>(t: &Task<F>, h: usize, rows: &[W], first: usize, p: &mut [f32]) -> usize {
    let (d, n) = (t.d, t.keys);
    let xs: [&[f32]; M] = std::array::from_fn(|j| &t.q[(h + j) * d..(h + j + 1) * d]);
    for (i, &w) in rows.iter().enumerate() {
        for (j, s) in dots_avx2(xs, w).into_iter().enumerate() {
            p[(h + j) * n + first + i] = t.scale * s;
        }
    }
    M
}

/// Add the value rows `rows` (from key `first` on), weighted by the
/// probabilities `p` (`t.keys` per head), into the outputs `o` (`t.d` per
/// head) of the heads `heads`, but for the elements past the last multiple of
/// eight.
///
/// # Safety
///
/// AVX2, FMA and F16C are available; every row holds `t.d` elements.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
pub(super) unsafe fn sweep_heads<W: Lanes, F>(t: &Task<F>, heads: Range<usize>, rows: &[W], first: usize, p: &[f32], o: &mut [f32]) {
    let mut h = heads.start;
    while h < heads.end {
        let (p, o) = (&p[h * t.keys..], &mut o[h * t.d..]);
        h += match heads.end - h {
            1 => sweep::<1, 8, _, _>(t, rows, first, p, o),
            2 | 3 => sweep::<2, 4, _, _>(t, rows, first, p, o),
            _ => sweep::<4, 2, _, _>(t, rows, first, p, o),
        };
    }
}

/// [`sweep_heads`] of the first `H` heads of `p` and `o`, `8·S` elements of
/// each at a time. Returns `H`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn sweep<const H: usize, const S: usize, W: Lanes, F>(t: &Task<F>, rows: &[W], first: usize, p: &[f32], o: &mut [f32]) -> usize {
    let (d, n) = (t.d, t.keys);
    let ps: [&[f32]; H] = std::array::from_fn(|j| &p[j * n + first..j * n + first + rows.len()]);
    let (d8, mut col) = (d / 8 * 8, 0);
    while col + 8 * S <= d8 {
        axpy_rows_avx2::<H, S, _>(rows, col, ps, outputs(o, d, col..col + 8 * S));
        col += 8 * S;
    }
    while col < d8 {
        axpy_rows_avx2::<H, 1, _>(rows, col, ps, outputs(o, d, col..col + 8));
        col += 8;
    }
    H
}

/// Elements `cols` of each of the first `H` heads of `o` (`d` each).
#[inline]
pub(super) fn outputs<const H: usize>(o: &mut [f32], d: usize, cols: Range<usize>) -> [&mut [f32]; H] {
    let mut heads = o.chunks_exact_mut(d);
    std::array::from_fn(|_| &mut heads.next().expect("too few heads")[cols.clone()])
}
