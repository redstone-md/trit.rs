//! Scaled dot-product attention with grouped-query heads and causal masking.
//!
//! Layout follows the "tokens-major" convention used by flash attention:
//! queries `[B, Tq, Hq, D]`, keys/values `[B, Tk, Hkv, D]`. Keeping heads as the
//! inner axis means projections never need to be transposed, and the key/value
//! slices can point straight into a KV cache (via `kv_batch_stride`).

use rayon::prelude::*;

use super::softmax::softmax_inplace;
use super::vector::{axpy, dot};
use super::{half, pool};
use crate::dtype::{Half, HALF_BYTES};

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

/// Keys or values the forward kernel can read: `f32` or 16-bit storage.
pub trait KvBuffer: Sync {
    /// `q · row`, where `row` holds `q.len()` elements starting at element `at`.
    fn dot(&self, q: &[f32], at: usize) -> f32;
    /// `out += a · row`, where `row` holds `out.len()` elements starting at `at`.
    fn axpy(&self, a: f32, at: usize, out: &mut [f32]);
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
}

/// Compute attention outputs `[B, Tq, Hq, D]`. When `probs` is given the
/// attention weights `[B, Tq, Hq, Tk]` are stored for the backward pass.
pub fn forward<K: KvBuffer + ?Sized>(s: &AttentionShape, q: &[f32], k: &K, v: &K, out: &mut [f32], probs: Option<&mut [f32]>) {
    let (hq, d, tk) = (s.q_heads, s.head_dim, s.kv_len);
    assert_eq!(q.len(), s.q_numel());
    assert_eq!(out.len(), s.q_numel());
    // Query heads `i = r · Hq + h` from `first` on, one per `D` elements of
    // `o`, all of one query row and kv head: probabilities into `p` (`Tk` per
    // head), outputs into `o`. Every key and value row is read once for all
    // of them while it is in L1: at long contexts the keys and values of a kv
    // head outgrow the L2 cache (4 MiB at 8K positions of Bonsai 2), and a
    // sweep per query head would stream them from memory once per head.
    let heads = |first: usize, o: &mut [f32], p: &mut [f32]| {
        let (r, h) = (first / hq, first % hq);
        let (b, t) = (r / s.q_len, r % s.q_len);
        let (keys, kvh) = (s.visible_range(t), h / s.group());
        let qs = &q[first * d..first * d + o.len()];
        for j in keys.clone() {
            let at = s.kv_at(b, j, kvh);
            for (qv, p) in qs.chunks(d).zip(p.chunks_mut(tk)) {
                p[j] = s.scale * k.dot(qv, at);
            }
        }
        for p in p.chunks_mut(tk) {
            softmax_inplace(&mut p[keys.clone()]);
            p[..keys.start].fill(0.0);
            p[keys.end..].fill(0.0);
        }
        o.fill(0.0);
        for j in keys {
            let at = s.kv_at(b, j, kvh);
            for (oh, p) in o.chunks_mut(d).zip(p.chunks(tk)) {
                v.axpy(p[j], at, oh);
            }
        }
    };
    match probs {
        Some(p) => {
            assert_eq!(p.len(), s.probs_numel());
            out.par_chunks_mut(d).zip(p.par_chunks_mut(tk)).enumerate().for_each(|(i, (o, p))| heads(i, o, p));
        }
        // Inference: one task per query row and kv head, so a single decoded
        // token still spreads over all threads.
        None => {
            let g = s.group();
            pool::for_each_chunk(out, g * d, |c, o| {
                SCRATCH.with_borrow_mut(|p| {
                    p.resize(g * tk, 0.0);
                    heads(c * g, o, p);
                })
            })
        }
    }
}

thread_local! {
    /// Per-thread probability row for inference attention.
    static SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Attention of queries over explicitly selected positions (DeepSeek Sparse
/// Attention): query row `r` attends only to `indices[r]`, which the caller
/// has already causality-filtered — no causal or window logic applies here.
/// `indices.len()` must be `batch · q_len`; indexing, grouping and scaling are
/// otherwise exactly [`forward`]'s.
pub fn forward_indexed<K: KvBuffer + ?Sized>(s: &AttentionShape, q: &[f32], k: &K, v: &K, indices: &[&[u32]], out: &mut [f32]) {
    let (hq, d) = (s.q_heads, s.head_dim);
    assert_eq!(q.len(), s.q_numel());
    assert_eq!(out.len(), s.q_numel());
    assert_eq!(indices.len(), s.batch * s.q_len);
    let g = s.group();
    // One task per query row and kv head, as in [`forward`]: the heads of the
    // group share the index list, so their reads of every selected row overlap
    // in cache.
    pool::for_each_chunk(out, g * d, |u, out_row| {
        let (r, kvh) = (u / s.kv_heads, u % s.kv_heads);
        let b = r / s.q_len;
        let idx = indices[r];
        let qbase = (r * hq + kvh * g) * d;
        SCRATCH.with_borrow_mut(|p| {
            p.resize(g * idx.len(), 0.0);
            let p = &mut p[..];
            for (hh, p) in p.chunks_mut(idx.len()).enumerate() {
                let qv = &q[qbase + hh * d..qbase + (hh + 1) * d];
                for (j, &pos) in idx.iter().enumerate() {
                    p[j] = s.scale * k.dot(qv, s.kv_at(b, pos as usize, kvh));
                }
                softmax_inplace(p);
            }
            out_row.fill(0.0);
            for (j, &pos) in idx.iter().enumerate() {
                let at = s.kv_at(b, pos as usize, kvh);
                for hh in 0..g {
                    v.axpy(p[hh * idx.len() + j], at, &mut out_row[hh * d..(hh + 1) * d]);
                }
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{assert_close, randn_vec};

    #[test]
    fn causal_first_token_copies_value() {
        let s = AttentionShape::contiguous(1, 2, 2, 2, 1, 2, true);
        let q = vec![1.0; 8];
        let k = [0.5, 0.1, -0.3, 0.2];
        let v = [1.0, 2.0, 3.0, 4.0];
        let mut out = vec![0.0; 8];
        forward(&s, &q, &k[..], &v[..], &mut out, None);
        assert_eq!(&out[..4], &[1.0, 2.0, 1.0, 2.0]);
        assert!(out[4] > 1.0 && out[4] < 3.0);
    }

    #[test]
    fn decode_against_cache_matches_full() {
        let (t, hq, hkv, d) = (5, 4, 2, 8);
        let (q, k, v) = (randn_vec(t * hq * d, 2), randn_vec(t * hkv * d, 3), randn_vec(t * hkv * d, 4));
        let full = AttentionShape::contiguous(1, t, t, hq, hkv, d, true);
        let mut out = vec![0.0; q.len()];
        forward(&full, &q, &k[..], &v[..], &mut out, None);

        let last = AttentionShape::contiguous(1, 1, t, hq, hkv, d, true);
        let mut out_last = vec![0.0; hq * d];
        forward(&last, &q[(t - 1) * hq * d..], &k[..], &v[..], &mut out_last, None);
        assert_close(&out_last, &out[(t - 1) * hq * d..], 1e-5);
    }

    #[test]
    fn grouped_inference_heads_match_training_heads_bit_for_bit() {
        // Inference sweeps the keys once for all query heads of a kv head,
        // training once per query head: the same sums in the same order.
        let (t, hq, hkv, d) = (6, 8, 2, 16);
        let (q, k, v) = (randn_vec(t * hq * d, 11), randn_vec(t * hkv * d, 12), randn_vec(t * hkv * d, 13));
        let s = AttentionShape::contiguous(1, t, t, hq, hkv, d, true).with_window(Some(3));
        let (mut grouped, mut single) = (vec![0.0; q.len()], vec![0.0; q.len()]);
        forward(&s, &q, &k[..], &v[..], &mut grouped, None);
        forward(&s, &q, &k[..], &v[..], &mut single, Some(&mut vec![0.0; s.probs_numel()]));
        assert_eq!(grouped, single);
    }

    #[test]
    fn sliding_window_matches_explicit_truncation() {
        let (t, hq, hkv, d, w) = (9, 2, 1, 8, 3);
        let (q, k, v) = (randn_vec(t * hq * d, 8), randn_vec(t * hkv * d, 9), randn_vec(t * hkv * d, 10));
        let windowed = AttentionShape::contiguous(1, t, t, hq, hkv, d, true).with_window(Some(w));
        let mut out = vec![0.0; q.len()];
        forward(&windowed, &q, &k[..], &v[..], &mut out, None);
        // The last query sees exactly the last w + 1 keys.
        let keep = (t - w - 1) * hkv * d;
        let last = AttentionShape::contiguous(1, 1, w + 1, hq, hkv, d, true);
        let mut want = vec![0.0; hq * d];
        forward(&last, &q[(t - 1) * hq * d..], &k[keep..], &v[keep..], &mut want, None);
        assert_close(&out[(t - 1) * hq * d..], &want, 1e-5);
    }

    #[test]
    fn half_keys_and_values_match_f32() {
        let (t, hq, hkv, d) = (7, 4, 2, 24);
        let (q, k, v) = (randn_vec(t * hq * d, 5), randn_vec(t * hkv * d, 6), randn_vec(t * hkv * d, 7));
        let s = AttentionShape::contiguous(1, t, t, hq, hkv, d, true);
        let mut want = vec![0.0; q.len()];
        forward(&s, &q, &k[..], &v[..], &mut want, None);
        for half in [Half::F16, Half::BF16] {
            let encode = |x: &[f32]| {
                let mut bytes = vec![0; x.len() * HALF_BYTES];
                half.encode_into(x, &mut bytes);
                bytes
            };
            let (kb, vb) = (encode(&k), encode(&v));
            let mut got = vec![0.0; q.len()];
            forward(&s, &q, &HalfBuffer { data: &kb, half }, &HalfBuffer { data: &vb, half }, &mut got, None);
            assert_close(&got, &want, if half == Half::F16 { 5e-3 } else { 3e-2 });
        }
    }
}
