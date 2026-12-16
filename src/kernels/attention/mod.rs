//! Scaled dot-product attention with grouped-query heads and causal masking.
//!
//! Layout follows the "tokens-major" convention used by flash attention:
//! queries `[B, Tq, Hq, D]`, keys/values `[B, Tk, Hkv, D]`. Keeping heads as the
//! inner axis means projections never need to be transposed, and the key/value
//! slices can point straight into a KV cache (via `kv_batch_stride`).

use std::ops::Range;

use rayon::prelude::*;

use super::softmax::softmax_inplace;
use super::vector::{axpy, dot};
use super::{half, pool};
use crate::dtype::{Half, HALF_BYTES};

#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86;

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
        // Inference: one task per query row and kv head, so a single decoded
        // token still spreads over all threads.
        None => {
            let g = s.group();
            pool::for_each_chunk(out, g * d, |c, o| {
                let keys = s.visible_range(c / s.kv_heads % s.q_len);
                SCRATCH.with_borrow_mut(|p| {
                    p.resize(g * keys.len(), 0.0);
                    heads(c * g, keys, o, p);
                })
            })
        }
    }
}

thread_local! {
    /// Per-thread probability rows for inference attention.
    static SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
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
        SCRATCH.with_borrow_mut(|p| {
            p.resize(g * idx.len(), 0.0);
            k.attend(v, &t, p, o);
        });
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
