//! Scaled dot-product attention with grouped-query heads and causal masking.
//!
//! Layout follows the "tokens-major" convention used by flash attention:
//! queries `[B, Tq, Hq, D]`, keys/values `[B, Tk, Hkv, D]`. Keeping heads as the
//! inner axis means projections never need to be transposed, and the key/value
//! slices can point straight into a KV cache (via `kv_batch_stride`).

use rayon::prelude::*;

use super::gemm::{axpy, dot};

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
        }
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

    fn kv_offset(&self, b: usize, j: usize, kvh: usize) -> usize {
        b * self.kv_batch_stride + (j * self.kv_heads + kvh) * self.head_dim
    }

    pub fn q_numel(&self) -> usize {
        self.batch * self.q_len * self.q_heads * self.head_dim
    }

    pub fn probs_numel(&self) -> usize {
        self.batch * self.q_len * self.q_heads * self.kv_len
    }
}

fn softmax_inplace(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    x.iter_mut().for_each(|v| *v *= inv);
}

/// Compute attention outputs `[B, Tq, Hq, D]`. When `probs` is given the
/// attention weights `[B, Tq, Hq, Tk]` are stored for the backward pass.
pub fn forward(s: &AttentionShape, q: &[f32], k: &[f32], v: &[f32], out: &mut [f32], probs: Option<&mut [f32]>) {
    let (hq, d, tk) = (s.q_heads, s.head_dim, s.kv_len);
    assert_eq!(q.len(), s.q_numel());
    assert_eq!(out.len(), s.q_numel());
    let g = s.group();
    let row = |r: usize, o: &mut [f32], p: &mut [f32]| {
        let (b, t) = (r / s.q_len, r % s.q_len);
        let vis = s.visible(t);
        for h in 0..hq {
            let kvh = h / g;
            let qv = &q[(r * hq + h) * d..(r * hq + h + 1) * d];
            let pr = &mut p[h * tk..(h + 1) * tk];
            for (j, pj) in pr[..vis].iter_mut().enumerate() {
                let ko = s.kv_offset(b, j, kvh);
                *pj = s.scale * dot(qv, &k[ko..ko + d]);
            }
            softmax_inplace(&mut pr[..vis]);
            pr[vis..].fill(0.0);
            let oh = &mut o[h * d..(h + 1) * d];
            oh.fill(0.0);
            for (j, &pj) in pr[..vis].iter().enumerate() {
                let vo = s.kv_offset(b, j, kvh);
                axpy(pj, &v[vo..vo + d], oh);
            }
        }
    };
    match probs {
        Some(p) => {
            assert_eq!(p.len(), s.probs_numel());
            out.par_chunks_mut(hq * d).zip(p.par_chunks_mut(hq * tk)).enumerate().for_each(|(r, (o, p))| row(r, o, p));
        }
        None => {
            out.par_chunks_mut(hq * d).enumerate().for_each_init(|| vec![0.0; hq * tk], |p, (r, o)| row(r, o, p));
        }
    }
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
                let vo = s.kv_offset(b, j, kvh);
                dsh[j] = dot(go, &v[vo..vo + d]);
                acc += p[j] * dsh[j];
            }
            let dqh = &mut dqr[h * d..(h + 1) * d];
            for j in 0..vis {
                dsh[j] = p[j] * (dsh[j] - acc) * s.scale;
                let ko = s.kv_offset(b, j, kvh);
                axpy(dsh[j], &k[ko..ko + d], dqh);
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

    #[test]
    fn causal_first_token_copies_value() {
        let s = AttentionShape::contiguous(1, 2, 2, 2, 1, 2, true);
        let q = vec![1.0; 8];
        let k = vec![0.5, 0.1, -0.3, 0.2];
        let v = vec![1.0, 2.0, 3.0, 4.0];
        let mut out = vec![0.0; 8];
        forward(&s, &q, &k, &v, &mut out, None);
        assert_eq!(&out[..4], &[1.0, 2.0, 1.0, 2.0]);
        assert!(out[4] > 1.0 && out[4] < 3.0);
    }

    #[test]
    fn decode_against_cache_matches_full() {
        crate::rng::manual_seed(2);
        let (t, hq, hkv, d) = (5, 4, 2, 8);
        let mut q = vec![0.0; t * hq * d];
        let mut k = vec![0.0; t * hkv * d];
        let mut v = vec![0.0; t * hkv * d];
        for buf in [&mut q, &mut k, &mut v] {
            crate::rng::fill_normal(buf, 0.0, 1.0);
        }
        let full = AttentionShape::contiguous(1, t, t, hq, hkv, d, true);
        let mut out = vec![0.0; q.len()];
        forward(&full, &q, &k, &v, &mut out, None);

        let last = AttentionShape::contiguous(1, 1, t, hq, hkv, d, true);
        let mut out_last = vec![0.0; hq * d];
        forward(&last, &q[(t - 1) * hq * d..], &k, &v, &mut out_last, None);
        for (a, b) in out_last.iter().zip(&out[(t - 1) * hq * d..]) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
