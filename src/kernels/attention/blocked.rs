//! Inference attention of several query rows at once ([`Tile`]) over 16-bit
//! keys and values on x86-64.
//!
//! A query at a time ([`x86::attend`]) widens every key and value row again
//! for each query of a prompt. Here a block of rows is widened once into a
//! buffer that stays in L1 and serves all query heads of the tile. The rows of
//! a tile see the same keys but for a few at either end (causal limit, sliding
//! window); within a block, neighbouring query rows that see the same keys run
//! together and the others on their own, each over exactly its keys in key
//! order. Every score and output therefore goes through the operations of
//! [`attend_rows`](super::attend_rows) in the same order, and is identical to
//! it bit for bit.

use std::ops::{Range, RangeInclusive};

use super::x86::{outputs, prefetch, score_heads, sweep_heads};
use super::{sized, HalfBuffer, Scratch, Task, Tile};
use crate::dtype::HALF_BYTES;
use crate::kernels::half::{self, axpy_rows_avx2, axpy_rows_avx512, dots_avx512};
use crate::kernels::softmax::softmax_inplace;
use crate::kernels::vector::axpy;

/// Most query rows per tile: more make widening hardly cheaper per query.
const TILE_ROWS: usize = 16;
/// Elements per block of widened rows: 16 KiB.
const WIDE_ELEMS: usize = 4096;
/// Most key or value rows per block.
const MAX_BLOCK: usize = 64;
/// Elements per cache line.
const LINE: usize = 16;

/// Query rows per tile for `group` heads of `d` elements per row; empty where
/// [`x86::attend`](super::x86::attend) on each row is as fast.
///
/// That kernel already widens a row only once per two heads (scores) and four
/// (sums), so a large group leaves a tile little to save, while the pass that
/// widens a block costs the most per element for short rows. The bounds are
/// fitted to `query_tile_speed` (tests), groups of 1 to 32 heads of 64 to 256:
/// with AVX2, whose wins are smaller, 6 or more such heads per row gain from
/// tiles over a long cache at best and lose otherwise.
pub(super) fn tile_rows(group: usize, d: usize, avx512: bool) -> RangeInclusive<usize> {
    let elems = 128 * group * if avx512 { 2 } else { group };
    let most = if d <= WIDE_ELEMS { TILE_ROWS } else { 1 };
    elems.div_ceil(d).max(2)..=most
}

/// A block of widened rows. A load that crosses a cache line costs two, and
/// with `zmm` registers every unaligned one does: the rows start on a line.
#[derive(Default)]
pub(super) struct WideRows(Vec<f32>);

impl WideRows {
    fn aligned(&mut self) -> &mut [f32] {
        let buf = sized(&mut self.0, WIDE_ELEMS + LINE);
        let skip = (buf.as_ptr().addr() / size_of::<f32>()).wrapping_neg() % LINE;
        &mut buf[skip..skip + WIDE_ELEMS]
    }
}

/// [`KvBuffer::attend_tile`](super::KvBuffer::attend_tile) for 16-bit keys
/// and values, with AVX-512 if `avx512`. The CPU must support it, or else AVX2,
/// FMA and F16C.
pub(super) fn attend<F, V>(k: &HalfBuffer, v: &HalfBuffer, t: &Tile<F, V>, scratch: &mut Scratch, o: &mut [f32], avx512: bool)
where
    F: Fn(usize) -> usize,
    V: Fn(usize) -> Range<usize>,
{
    assert!(if avx512 { half::has_avx512() } else { half::has_simd() }, "instruction set not supported by this CPU");
    let (d, n) = (t.all.d, t.all.keys);
    let heads = t.rows() * t.group;
    assert_eq!(o.len(), heads * d, "one output per query head");
    o.fill(0.0);
    if n == 0 {
        return;
    }
    let p = sized(&mut scratch.probs, heads * n);
    let wide = scratch.wide.aligned();
    let block = (WIDE_ELEMS / d).min(MAX_BLOCK);
    let blocks = || (0..n).step_by(block).map(|first| first..n.min(first + block));
    for keys in blocks() {
        let rows = widen(k, &t.all, keys.clone(), wide);
        t.runs(keys.clone(), |heads, seen| {
            let rows = &rows[seen.start - keys.start..seen.end - keys.start];
            // SAFETY: the features were checked above; `widen` made rows of `d` elements.
            unsafe {
                if avx512 {
                    score_avx512(&t.all, heads, rows, seen.start, p)
                } else {
                    score_heads(&t.all, heads, rows, seen.start, p)
                }
            }
        });
    }
    for (h, p) in p.chunks_mut(n).enumerate() {
        softmax_inplace(&mut p[(t.seen)(h / t.group)]);
    }
    for keys in blocks() {
        let rows = widen(v, &t.all, keys.clone(), wide);
        t.runs(keys.clone(), |heads, seen| {
            let rows = &rows[seen.start - keys.start..seen.end - keys.start];
            // SAFETY: as above.
            unsafe {
                if avx512 {
                    sweep_avx512(&t.all, heads.clone(), rows, seen.start, p, o)
                } else {
                    sweep_heads(&t.all, heads.clone(), rows, seen.start, p, o)
                }
            }
            // The elements past the last multiple of 8, as `half::axpy` leaves them.
            let d8 = d / 8 * 8;
            if d8 < d {
                for h in heads {
                    let (p, o) = (&p[h * n + seen.start..], &mut o[h * d + d8..(h + 1) * d]);
                    rows.iter().zip(p).for_each(|(w, &p)| axpy(p, &w[d8..], o));
                }
            }
        });
    }
}

impl<F: Fn(usize) -> usize, V: Fn(usize) -> Range<usize>> Tile<'_, F, V> {
    /// `f(heads, seen)` for runs of query rows that see the same part `seen`
    /// (not empty) of the keys `keys`.
    fn runs(&self, keys: Range<usize>, mut f: impl FnMut(Range<usize>, Range<usize>)) {
        let part = |r: usize| {
            let seen = (self.seen)(r);
            seen.start.max(keys.start)..seen.end.min(keys.end)
        };
        let mut first = 0;
        while first < self.rows() {
            let seen = part(first);
            let next = (first + 1..self.rows()).find(|&r| part(r) != seen).unwrap_or(self.rows());
            if !seen.is_empty() {
                f(first * self.group..next * self.group, seen);
            }
            first = next;
        }
    }
}

/// The rows `keys` (at most [`MAX_BLOCK`]) of `buf` widened into `wide`.
fn widen<'a, F: Fn(usize) -> usize>(buf: &HalfBuffer, t: &Task<F>, keys: Range<usize>, wide: &'a mut [f32]) -> [&'a [f32]; MAX_BLOCK] {
    // Hardware prefetchers lose track of rows `Hkv · D` apart.
    prefetch(buf.data, t, keys.end..t.keys.min(keys.end + keys.len()));
    for (i, row) in keys.clone().zip(wide.chunks_exact_mut(t.d)) {
        half::widen_exact(buf.half, &buf.data[(t.at)(i) * HALF_BYTES..], row);
    }
    let mut rows: [&[f32]; MAX_BLOCK] = [&[]; MAX_BLOCK];
    rows.iter_mut().zip(wide.chunks_exact(t.d)).take(keys.len()).for_each(|(r, w)| *r = w);
    rows
}

/// [`score_heads`] of widened rows on AVX-512.
///
/// # Safety
///
/// AVX-512F and F16C are available; every row holds `t.d` elements.
#[target_feature(enable = "avx512f,f16c")]
unsafe fn score_avx512<F>(t: &Task<F>, heads: Range<usize>, rows: &[&[f32]], first: usize, p: &mut [f32]) {
    #[target_feature(enable = "avx512f,f16c")]
    #[inline]
    unsafe fn score<const M: usize, F>(t: &Task<F>, h: usize, rows: &[&[f32]], first: usize, p: &mut [f32]) -> usize {
        let (d, n) = (t.d, t.keys);
        let xs: [&[f32]; M] = std::array::from_fn(|j| &t.q[(h + j) * d..(h + j + 1) * d]);
        for (i, w) in rows.iter().enumerate() {
            for (j, s) in dots_avx512(xs, w).into_iter().enumerate() {
                p[(h + j) * n + first + i] = t.scale * s;
            }
        }
        M
    }
    let mut h = heads.start;
    while h < heads.end {
        h += match heads.end - h {
            1 => score::<1, _>(t, h, rows, first, p),
            2 | 3 => score::<2, _>(t, h, rows, first, p),
            _ => score::<4, _>(t, h, rows, first, p),
        };
    }
}

/// [`sweep_heads`] of widened rows on AVX-512.
///
/// # Safety
///
/// AVX-512F and F16C are available; every row holds `t.d` elements.
#[target_feature(enable = "avx512f,f16c")]
unsafe fn sweep_avx512<F>(t: &Task<F>, heads: Range<usize>, rows: &[&[f32]], first: usize, p: &[f32], o: &mut [f32]) {
    #[target_feature(enable = "avx512f,f16c")]
    #[inline]
    unsafe fn sweep<const H: usize, F>(t: &Task<F>, rows: &[&[f32]], first: usize, p: &[f32], o: &mut [f32]) -> usize {
        let (d, n) = (t.d, t.keys);
        let ps: [&[f32]; H] = std::array::from_fn(|j| &p[j * n + first..j * n + first + rows.len()]);
        let mut col = 0;
        while col + 64 <= d {
            axpy_rows_avx512::<H, 4>(rows, col, ps, outputs(o, d, col..col + 64));
            col += 64;
        }
        while col + 16 <= d {
            axpy_rows_avx512::<H, 1>(rows, col, ps, outputs(o, d, col..col + 16));
            col += 16;
        }
        if col + 8 <= d {
            axpy_rows_avx2::<H, 1, _>(rows, col, ps, outputs(o, d, col..col + 8));
        }
        H
    }
    let mut h = heads.start;
    while h < heads.end {
        let (p, o) = (&p[h * t.keys..], &mut o[h * t.d..]);
        h += match heads.end - h {
            1 => sweep::<1, _>(t, rows, first, p, o),
            2 | 3 => sweep::<2, _>(t, rows, first, p, o),
            _ => sweep::<4, _>(t, rows, first, p, o),
        };
    }
}
