//! Scaled dot-product attention with grouped-query heads and causal masking.
//!
//! Layout follows the "tokens-major" convention used by flash attention:
//! queries `[B, Tq, Hq, D]`, keys/values `[B, Tk, Hkv, D]`. Keeping heads as the
//! inner axis means projections never need to be transposed, and the key/value
//! slices can point straight into a KV cache (via `kv_batch_stride`).

use std::ops::{Range, RangeInclusive};

use rayon::prelude::*;

use super::softmax::softmax_inplace;
use super::vector::{axpy, dot};
use super::{half, pool};
use crate::dtype::{Half, HALF_BYTES};

#[cfg(target_arch = "x86_64")]
mod blocked;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86;

/// Tiles of query rows and kv heads per thread at least, so that dynamic
/// claiming balances uneven progress.
const TILES_PER_THREAD: usize = 2;

/// Geometry of one attention call.
#[derive(Clone, Copy, Debug)]
pub struct AttentionShape {
    pub batch: usize,
    pub q_len: usize,
    pub kv_len: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Elements between consecutive batches in the key/value buffers.
    pub kv_batch_stride: usize,
    pub causal: bool,
    pub scale: f32,
    /// Sliding-window attention: a query at position `p` also sees only keys
    /// `p - window ..= p` (as flash attention's `window_size = (window, 0)`).
    pub window: Option<usize>,
}

impl AttentionShape {
    /// Contiguous keys/values of exactly `kv_len` positions.
    pub fn contiguous(batch: usize, q_len: usize, kv_len: usize, q_heads: usize, kv_heads: usize, head_dim: usize, causal: bool) -> Self {
        assert!(q_heads.is_multiple_of(kv_heads), "query heads must be a multiple of kv heads");
        assert!(!causal || kv_len >= q_len, "causal attention needs kv_len >= q_len");
        Self {
            batch,
            q_len,
            kv_len,
            q_heads,
            kv_heads,
            head_dim,
            kv_batch_stride: kv_len * kv_heads * head_dim,
            causal,
            scale: 1.0 / (head_dim as f32).sqrt(),
            window: None,
        }
    }

    /// The same geometry restricted to a sliding window of `window` past keys.
    pub fn with_window(mut self, window: Option<usize>) -> Self {
        self.window = window;
        self
    }

    fn group(&self) -> usize {
        self.q_heads / self.kv_heads
    }

    /// Number of keys query position `t` may attend to. Queries are aligned to
    /// the end of the key sequence (the usual KV-cache convention).
    fn visible(&self, t: usize) -> usize {
        if self.causal {
            (t + self.kv_len - self.q_len + 1).min(self.kv_len)
        } else {
            self.kv_len
        }
    }

    /// Keys query position `t` attends to (causal limit and sliding window).
    fn visible_range(&self, t: usize) -> std::ops::Range<usize> {
        let end = self.visible(t);
        let start = self.window.map_or(0, |w| end.saturating_sub(w + 1));
        start..end
    }

    /// Query rows per tile, one of `sizes` or 1: near-equal tiles of one batch,
    /// and smaller ones when few kv heads would leave threads without a task.
    fn rows_per_tile(&self, sizes: RangeInclusive<usize>) -> usize {
        if sizes.is_empty() || self.q_len <= 1 {
            return 1;
        }
        let threads = rayon::current_num_threads();
        let tiles = if threads > 1 { (TILES_PER_THREAD * threads).div_ceil(self.kv_heads) } else { 1 };
        let rows = self.q_len.div_ceil(self.q_len.div_ceil(*sizes.end()).max(tiles));
        if sizes.contains(&rows) {
            rows
        } else {
            1
        }
    }

    /// Element offset of the key or value vector of batch `b`, position `j`, kv head `kvh`.
    #[inline]
    fn kv_at(&self, b: usize, j: usize, kvh: usize) -> usize {
        b * self.kv_batch_stride + (j * self.kv_heads + kvh) * self.head_dim
    }

    /// Key or value vector of batch `b`, position `j`, kv head `kvh`.
    #[inline]
    fn kv_row<'a>(&self, buf: &'a [f32], b: usize, j: usize, kvh: usize) -> &'a [f32] {
        let o = self.kv_at(b, j, kvh);
        &buf[o..o + self.head_dim]
    }

    pub fn q_numel(&self) -> usize {
        self.batch * self.q_len * self.q_heads * self.head_dim
    }

    pub fn probs_numel(&self) -> usize {
        self.batch * self.q_len * self.q_heads * self.kv_len
    }
}

/// One attention task: query heads of one query row that share a kv head,
/// against the key/value rows that row may see.
pub struct Task<'a, F> {
    /// The query heads, `d` elements each.
    pub q: &'a [f32],
    /// Head size.
    pub d: usize,
    /// Number of key/value rows.
    pub keys: usize,
    /// Element offset of the `i`-th key and value row.
    pub at: F,
    /// Factor of every score.
    pub scale: f32,
}

/// Several consecutive query rows of one batch against one kv head: the rows
/// see nearly the same keys, so a kernel can go through these once for all.
pub struct Tile<'a, F, V> {
    /// The query heads of all rows, and every key any of them sees.
    pub all: Task<'a, F>,
    /// Query heads per row.
    pub group: usize,
    /// The keys of `all` that a row sees. Neither end decreases from one row
    /// to the next.
    pub seen: V,
}

impl<F: Fn(usize) -> usize, V: Fn(usize) -> Range<usize>> Tile<'_, F, V> {
    /// Number of query rows.
    pub fn rows(&self) -> usize {
        self.all.q.len() / (self.group * self.all.d)
    }
}

/// Keys or values the forward kernel can read: `f32` or 16-bit storage.
pub trait KvBuffer: Sync {
    /// `q · row`, where `row` holds `q.len()` elements starting at element `at`.
    fn dot(&self, q: &[f32], at: usize) -> f32;
    /// `out += a · row`, where `row` holds `out.len()` elements starting at `at`.
    fn axpy(&self, a: f32, at: usize, out: &mut [f32]);

    /// Run task `t` with these keys and the values `v`: probabilities into
    /// `p` (`t.keys` per head, at least that many for every head), outputs
    /// into `o` (`t.d` per head). An override must give exactly the results
    /// of [`attend_rows`], bit for bit.
    #[inline]
    fn attend<F: Fn(usize) -> usize>(&self, v: &Self, t: &Task<F>, p: &mut [f32], o: &mut [f32]) {
        attend_rows(self, v, t, p, o)
    }

    /// How many query rows, of `group` heads of `d` elements each, [`forward`]
    /// hands to [`Self::attend_tile`] at once: the counts for which that is
    /// faster than a row at a time.
    fn tile_rows(&self, _group: usize, _d: usize) -> RangeInclusive<usize> {
        1..=1
    }

    /// Run every query row of `t`: outputs into `o` (`t.all.d` per head). An
    /// override must give exactly the results of [`Self::attend`] on each row,
    /// bit for bit.
    fn attend_tile<F: Fn(usize) -> usize, V: Fn(usize) -> Range<usize>>(
        &self,
        v: &Self,
        t: &Tile<F, V>,
        scratch: &mut Scratch,
        o: &mut [f32],
    ) {
        let Task { q, d, ref at, scale, .. } = t.all;
        let len = t.group * d;
        for (r, (q, o)) in q.chunks(len).zip(o.chunks_mut(len)).enumerate() {
            let keys = (t.seen)(r);
            let row = Task { q, d, keys: keys.len(), at: |i| at(keys.start + i), scale };
            self.attend(v, &row, sized(&mut scratch.probs, t.group * keys.len()), o);
        }
    }
}

/// [`KvBuffer::attend`] through one [`KvBuffer::dot`] per key and head and one
/// [`KvBuffer::axpy`] per value and head, in key order. Every key and value
/// row is read once for all heads of the task while it is in L1: at long
/// contexts the keys and values of a kv head outgrow the L2 cache (4 MiB at 8K
/// positions of Bonsai 2), and a sweep per query head would stream them from
/// memory once per head.
pub fn attend_rows<K: KvBuffer + ?Sized, F: Fn(usize) -> usize>(k: &K, v: &K, t: &Task<F>, p: &mut [f32], o: &mut [f32]) {
    let (d, n) = (t.d, t.keys);
    let p = &mut p[..o.len() / d * n];
    o.fill(0.0);
    if n == 0 {
        return;
    }
    for i in 0..n {
        let at = (t.at)(i);
        for (qv, p) in t.q.chunks(d).zip(p.chunks_mut(n)) {
            p[i] = t.scale * k.dot(qv, at);
        }
    }
    p.chunks_mut(n).for_each(softmax_inplace);
    for i in 0..n {
        let at = (t.at)(i);
        for (oh, p) in o.chunks_mut(d).zip(p.chunks(n)) {
            v.axpy(p[i], at, oh);
        }
    }
}

impl KvBuffer for [f32] {
    #[inline]
    fn dot(&self, q: &[f32], at: usize) -> f32 {
        dot(q, &self[at..at + q.len()])
    }

    #[inline]
    fn axpy(&self, a: f32, at: usize, out: &mut [f32]) {
        axpy(a, &self[at..at + out.len()], out)
    }
}

/// Little-endian 16-bit keys or values (see [`Half`]).
pub struct HalfBuffer<'a> {
    pub data: &'a [u8],
    pub half: Half,
}

impl KvBuffer for HalfBuffer<'_> {
    #[inline]
    fn dot(&self, q: &[f32], at: usize) -> f32 {
        half::dot(self.half, q, &self.data[at * HALF_BYTES..])
    }

    #[inline]
    fn axpy(&self, a: f32, at: usize, out: &mut [f32]) {
        half::axpy(self.half, a, &self.data[at * HALF_BYTES..], out)
    }

    #[inline]
    fn attend<F: Fn(usize) -> usize>(&self, v: &Self, t: &Task<F>, p: &mut [f32], o: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if half::has_simd() {
            // SAFETY: AVX2, FMA and F16C were verified at runtime.
            return unsafe { x86::attend(self, v, t, p, o) };
        }
        attend_rows(self, v, t, p, o)
    }

    #[cfg(target_arch = "x86_64")]
    fn tile_rows(&self, group: usize, d: usize) -> RangeInclusive<usize> {
        if half::has_simd() {
            blocked::tile_rows(group, d, half::has_avx512())
        } else {
            1..=1
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn attend_tile<F: Fn(usize) -> usize, V: Fn(usize) -> Range<usize>>(
        &self,
        v: &Self,
        t: &Tile<F, V>,
        scratch: &mut Scratch,
        o: &mut [f32],
    ) {
        blocked::attend(self, v, t, scratch, o, half::has_avx512())
    }
}

/// Compute attention outputs `[B, Tq, Hq, D]`. When `probs` is given the
/// attention weights `[B, Tq, Hq, Tk]` are stored for the backward pass.
pub fn forward<K: KvBuffer + ?Sized>(s: &AttentionShape, q: &[f32], k: &K, v: &K, out: &mut [f32], probs: Option<&mut [f32]>) {
    let (hq, d, tk) = (s.q_heads, s.head_dim, s.kv_len);
    assert_eq!(q.len(), s.q_numel());
    assert_eq!(out.len(), s.q_numel());
    // Query heads `i = r · Hq + h` from `first` on, one per `D` elements of
    // `o`, all of one query row and kv head, over the keys `keys` of that row.
    let heads = |first: usize, keys: Range<usize>, o: &mut [f32], p: &mut [f32]| {
        let (r, h) = (first / hq, first % hq);
        let (b, kvh) = (r / s.q_len, h / s.group());
        let q = &q[first * d..first * d + o.len()];
        let t = Task { q, d, keys: keys.len(), at: |i| s.kv_at(b, keys.start + i, kvh), scale: s.scale };
        k.attend(v, &t, p, o);
    };
    match probs {
        Some(p) => {
            assert_eq!(p.len(), s.probs_numel());
            out.par_chunks_mut(d).zip(p.par_chunks_mut(tk)).enumerate().for_each(|(i, (o, p))| {
                let keys = s.visible_range(i / hq % s.q_len);
                heads(i, keys.clone(), o, &mut p[keys.clone()]);
                p[..keys.start].fill(0.0);
                p[keys.end..].fill(0.0);
            });
        }
        // Inference: a task is a tile of query rows and a kv head, or a single
        // query row and a kv head, so that one decoded token still spreads
        // over all threads.
        None => {
            let g = s.group();
            let rows = s.rows_per_tile(k.tile_rows(g, d));
            if rows > 1 {
                return forward_tiles(s, q, k, v, out, rows);
            }
            pool::for_each_chunk(out, g * d, |c, o| {
                let keys = s.visible_range(c / s.kv_heads % s.q_len);
                SCRATCH.with_borrow_mut(|scratch| {
                    let p = sized(&mut scratch.probs, g * keys.len());
                    heads(c * g, keys, o, p);
                })
            })
        }
    }
}

/// [`forward`] without probabilities over tiles of `rows` query rows.
fn forward_tiles<K: KvBuffer + ?Sized>(s: &AttentionShape, q: &[f32], k: &K, v: &K, out: &mut [f32], rows: usize) {
    let (d, g) = (s.head_dim, s.group());
    let (len, width) = (g * d, s.q_heads * d);
    for (b, (q, out)) in q.chunks(s.q_len * width).zip(out.chunks_mut(s.q_len * width)).enumerate() {
        pool::for_each_tile(out, width, rows, len, |r, kvh, mut tile| {
            let first = r * rows;
            let n = rows.min(s.q_len - first);
            // Both ends of the visible keys grow with the query position.
            let keys = s.visible_range(first).start..s.visible_range(first + n - 1).end;
            SCRATCH.with_borrow_mut(|scratch| {
                // The heads of the tile next to each other.
                let (mut tq, mut to) = (std::mem::take(&mut scratch.queries), std::mem::take(&mut scratch.outputs));
                tq.clear();
                (first..first + n).for_each(|t| tq.extend_from_slice(&q[t * width + kvh * len..][..len]));
                let o = sized(&mut to, n * len);
                let all = Task { q: &tq, d, keys: keys.len(), at: |i| s.kv_at(b, keys.start + i, kvh), scale: s.scale };
                let seen = |r| {
                    let seen = s.visible_range(first + r);
                    seen.start - keys.start..seen.end - keys.start
                };
                k.attend_tile(v, &Tile { all, group: g, seen }, scratch, o);
                tile.rows_mut().zip(o.chunks(len)).for_each(|(dst, o)| dst.copy_from_slice(o));
                (scratch.queries, scratch.outputs) = (tq, to);
            });
        });
    }
}

/// Per-thread buffers of inference attention, reused from task to task.
#[derive(Default)]
pub struct Scratch {
    /// Probabilities of every query head of the task.
    probs: Vec<f32>,
    /// Query heads and outputs of a tile.
    queries: Vec<f32>,
    outputs: Vec<f32>,
    /// A block of keys or values widened to `f32`.
    #[cfg(target_arch = "x86_64")]
    wide: blocked::WideRows,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::default();
}

/// The first `len` elements of `buf`, grown if it is shorter; they keep
/// whatever values they had.
fn sized(buf: &mut Vec<f32>, len: usize) -> &mut [f32] {
    if buf.len() < len {
        buf.resize(len, 0.0);
    }
    &mut buf[..len]
}

/// Attention of queries over explicitly selected positions (DeepSeek Sparse
/// Attention): query row `r` attends only to `indices[r]`, which the caller
/// has already causality-filtered — no causal or window logic applies here.
/// `indices.len()` must be `batch · q_len`; indexing, grouping and scaling are
/// otherwise exactly [`forward`]'s.
pub fn forward_indexed<K: KvBuffer + ?Sized>(s: &AttentionShape, q: &[f32], k: &K, v: &K, indices: &[&[u32]], out: &mut [f32]) {
    let d = s.head_dim;
    assert_eq!(q.len(), s.q_numel());
    assert_eq!(out.len(), s.q_numel());
    assert_eq!(indices.len(), s.batch * s.q_len);
    let g = s.group();
    // One task per query row and kv head, as in [`forward`]: the heads of the
    // group share the index list, so their reads of every selected row overlap
    // in cache.
    pool::for_each_chunk(out, g * d, |u, o| {
        let (r, kvh) = (u / s.kv_heads, u % s.kv_heads);
        let (b, idx) = (r / s.q_len, indices[r]);
        let q = &q[u * g * d..(u + 1) * g * d];
        let t = Task { q, d, keys: idx.len(), at: |i| s.kv_at(b, idx[i] as usize, kvh), scale: s.scale };
        SCRATCH.with_borrow_mut(|scratch| k.attend(v, &t, sized(&mut scratch.probs, g * idx.len()), o));
    });
}

/// Gradients `(dq, dk, dv)` for contiguous keys/values.
pub fn backward(s: &AttentionShape, q: &[f32], k: &[f32], v: &[f32], probs: &[f32], dout: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (hq, hkv, d, tk, tq) = (s.q_heads, s.kv_heads, s.head_dim, s.kv_len, s.q_len);
    let g = s.group();
    let mut ds = vec![0.0; probs.len()];
    let mut dq = vec![0.0; q.len()];

    // Phase 1: per query row — dS = P ⊙ (dP − Σ P·dP), dQ = dS · K.
    dq.par_chunks_mut(hq * d).zip(ds.par_chunks_mut(hq * tk)).enumerate().for_each(|(r, (dqr, dsr))| {
        let (b, t) = (r / tq, r % tq);
        let vis = s.visible(t);
        for h in 0..hq {
            let kvh = h / g;
            let go = &dout[(r * hq + h) * d..(r * hq + h + 1) * d];
            let p = &probs[(r * hq + h) * tk..(r * hq + h + 1) * tk];
            let dsh = &mut dsr[h * tk..(h + 1) * tk];
            let mut acc = 0.0;
            for j in 0..vis {
                dsh[j] = dot(go, s.kv_row(v, b, j, kvh));
                acc += p[j] * dsh[j];
            }
            let dqh = &mut dqr[h * d..(h + 1) * d];
            for j in 0..vis {
                dsh[j] = p[j] * (dsh[j] - acc) * s.scale;
                axpy(dsh[j], s.kv_row(k, b, j, kvh), dqh);
            }
        }
    });

    // Phase 2: per key row — dK = dSᵀ · Q, dV = Pᵀ · dO.
    let mut dk = vec![0.0; k.len()];
    let mut dv = vec![0.0; v.len()];
    dk.par_chunks_mut(hkv * d).zip(dv.par_chunks_mut(hkv * d)).enumerate().for_each(|(r, (dkr, dvr))| {
        let (b, j) = (r / tk, r % tk);
        for t in 0..tq {
            if j >= s.visible(t) {
                continue;
            }
            let qr = b * tq + t;
            for h in 0..hq {
                let kvh = h / g;
                let idx = (qr * hq + h) * tk + j;
                let off = (qr * hq + h) * d;
                axpy(ds[idx], &q[off..off + d], &mut dkr[kvh * d..(kvh + 1) * d]);
                axpy(probs[idx], &dout[off..off + d], &mut dvr[kvh * d..(kvh + 1) * d]);
            }
        }
    });
    (dq, dk, dv)
}
