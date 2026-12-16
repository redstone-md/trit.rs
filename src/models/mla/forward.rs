//! The forward pass of an MLA layer in absorbed form.

use rayon::prelude::*;

use super::indexer::{dsa_select, rope_indexer_slice};
use super::Mla;
use crate::kernels::attention::{self, AttentionShape};
use crate::models::kv_cache::LayerCache;
use crate::nn::{Forward, Positions};
use crate::tensor::Tensor;

impl Mla {
    /// `x: [B, T, H]` → `[B, T, H]`, attending over `cache` when given.
    /// `link` threads the DSA top-k indices between the layers of one forward
    /// pass: full-indexer layers overwrite it, shared-indexer layers read it.
    pub fn forward(
        &self,
        x: &Tensor,
        positions: &Positions<'_>,
        cache: Option<&mut LayerCache>,
        link: &mut Option<Vec<Vec<u32>>>,
    ) -> Tensor {
        let start = match positions {
            Positions::From(start) => *start,
            Positions::Grid(_) => panic!("MLA does not support grid positions"),
        };
        let (b, t, _) = (x.size(0), x.size(1), x.size(2));
        let cfg = &self.cfg;
        let (nope, rd, vl) = (cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.kv_lora_rank);
        let heads = self.heads;

        // ── queries ─────────────────────────────────────────────────────
        let (q, q_resid) = match (&self.q_a_proj, &self.q_proj) {
            (Some(qa), _) => {
                let q_resid = self.q_a_norm.as_ref().unwrap().forward(&qa.forward(x));
                (self.q_b_proj.as_ref().unwrap().forward(&q_resid).to_vec(), Some(q_resid))
            }
            (None, Some(qp)) => (qp.forward(x).to_vec(), None),
            _ => unreachable!(),
        }; // [B,T,heads*(nope+rope)]

        // ── compressed keys/values ───────────────────────────────────────
        let compressed = self.kv_a_proj.forward(x).to_vec(); // [B,T,vl+rd]
        let rows = b * t;
        let mut latents = vec![0.0f32; rows * vl];
        for r in 0..rows {
            latents[r * vl..(r + 1) * vl].copy_from_slice(&compressed[r * (vl + rd)..r * (vl + rd) + vl]);
        }
        let c_kv = self.kv_a_norm.forward(&Tensor::from_vec(latents, [rows, vl])).to_vec();

        // Rotary: interleaved over the rope slice only (none on NoPE layers). k_rot is one shared head.
        let mut k_rot = Tensor::from_vec(
            (0..rows).flat_map(|r| compressed[r * (vl + rd) + vl..(r + 1) * (vl + rd)].to_vec()).collect::<Vec<_>>(),
            [b, t, 1, rd],
        );
        if self.rotary {
            k_rot = self.rope.apply_interleaved(&k_rot, start);
        }

        // q rope slice: per head, after the nope part.
        let mut q_rot = vec![0.0f32; rows * heads * rd];
        for r in 0..rows {
            for hh in 0..heads {
                let src = r * heads * (nope + rd) + hh * (nope + rd) + nope;
                q_rot[(r * heads + hh) * rd..(r * heads + hh + 1) * rd].copy_from_slice(&q[src..src + rd]);
            }
        }
        let q_rot =
            if self.rotary { self.rope.apply_interleaved(&Tensor::from_vec(q_rot, [b, t, heads, rd]), start).to_vec() } else { q_rot };

        // ── cache rows: cat(c_kv, k_rot) ────────────────────────────────
        let width = cfg.cache_width();
        let mut rows_kv = vec![0.0f32; rows * width];
        let k_rot_v = k_rot.to_vec();
        for r in 0..rows {
            rows_kv[r * width..r * width + vl].copy_from_slice(&c_kv[r * vl..(r + 1) * vl]);
            rows_kv[r * width + vl..(r + 1) * width].copy_from_slice(&k_rot_v[r * rd..(r + 1) * rd]);
        }

        // ── absorbed queries: qa[h] = W_k[h]ᵀ q_nope[h], then cat(qa, q_rot) ──
        let kv_b = self.kv_b.data();
        let stride = nope + cfg.v_head_dim;
        let mut queries = vec![0.0f32; rows * heads * width];
        queries.par_chunks_mut(heads * width).enumerate().for_each(|(r, qr)| {
            for hh in 0..heads {
                let wk = &kv_b[hh * stride * vl..(hh * stride + nope) * vl]; // [nope, vl] rows
                let qn = &q[r * heads * (nope + rd) + hh * (nope + rd)..r * heads * (nope + rd) + hh * (nope + rd) + nope];
                let out = &mut qr[hh * width..hh * width + vl];
                // out[j] = Σ_d qn[d] · W_k[h][d][j] — columnwise accumulation.
                for d in 0..nope {
                    let a = qn[d];
                    if a != 0.0 {
                        let row = &wk[d * vl..(d + 1) * vl];
                        out.iter_mut().zip(row).for_each(|(o, &w)| *o += a * w);
                    }
                }
                qr[hh * width + vl..(hh + 1) * width].copy_from_slice(&q_rot[(r * heads + hh) * rd..(r * heads + hh + 1) * rd]);
            }
        });

        // ── DSA indexer keys/queries/weights of the new rows ────────────
        // The keys are position-immutable once written; scoring happens after
        // the cache append below, where all positions are in place.
        let indexer_rows = self.indexer.as_ref().map(|idx| {
            let idim = idx.cfg.head_dim;
            let ih = idx.cfg.heads;
            let rd2 = cfg.qk_rope_head_dim;
            let mut ikeys = idx.keys(x); // [rows, idim], rope slice first
            rope_indexer_slice(&mut ikeys, rows, 1, idim, rd2, &self.rope, b, t, start);
            let qr = q_resid.as_ref().expect("DSA indexer needs the low-rank query path");
            let mut iq = idx.wq_b.forward(qr).to_vec(); // [rows, ih*idim]
            rope_indexer_slice(&mut iq, rows, ih, idim, rd2, &self.rope, b, t, start);
            let iw = idx.weights(x); // [rows, ih], already scaled
            (ikeys, iq, iw)
        });

        // ── attention over the compressed rows (MQA, one kv head) ───────
        let scale = self.gain_sq / (cfg.qk_head_dim() as f32).sqrt();
        let mut attn = vec![0.0f32; rows * heads * width];
        let span = t * heads * width;
        match cache {
            None => {
                // Without a cache every position is a new row; full-indexer
                // layers score them directly, shared layers reuse the link.
                let idim = self.indexer.as_ref().map_or(0, |idx| idx.cfg.head_dim);
                let ikeys = indexer_rows.as_ref().map_or(&[][..], |(ikeys, _, _)| &ikeys[..]);
                let lists = self.dsa_lists(indexer_rows.as_ref(), b, t, t, |batch| &ikeys[batch * t * idim..(batch + 1) * t * idim], link);
                for batch in 0..b {
                    let shape = mqa_shape(heads, width, t, t, t * width, scale);
                    let (q_off, k_off) = (batch * span, batch * t * width);
                    let kv = &rows_kv[k_off..k_off + t * width];
                    let (q, out) = (&queries[q_off..q_off + span], &mut attn[q_off..q_off + span]);
                    match &lists {
                        Some(lists) => attention::forward_indexed(&shape, q, kv, kv, &batch_lists(lists, batch, t), out),
                        None => attention::forward(&shape, q, kv, kv, out, None),
                    }
                }
            }
            Some(cache) => {
                cache.append(&rows_kv, &rows_kv, t);
                if let Some((ikeys, _, _)) = &indexer_rows {
                    cache.append_indexer(ikeys, t);
                }
                let kv_len = cache.len();
                // Full-indexer layers score the fresh cache and publish the
                // indices; shared layers reuse the last published selection.
                let lists = self.dsa_lists(indexer_rows.as_ref(), b, t, kv_len, |batch| cache.indexer_keys(batch), link);
                for batch in 0..b {
                    let shape = mqa_shape(heads, width, t, kv_len, cache.batch_stride(), scale);
                    let q_off = batch * span;
                    let (q, out) = (&queries[q_off..q_off + span], &mut attn[q_off..q_off + span]);
                    match &lists {
                        Some(lists) => cache.attend_indexed(&shape, q, &batch_lists(lists, batch, t), out),
                        None => cache.attend(&shape, q, out),
                    }
                }
            }
        }

        // ── expand values: out_v[h] = W_v[h] · attn_latent[h] ───────────
        let vd = cfg.v_head_dim;
        let mut expanded = vec![0.0f32; rows * heads * vd];
        expanded.par_chunks_mut(heads * vd).enumerate().for_each(|(r, er)| {
            for hh in 0..heads {
                let latent = &attn[r * heads * width + hh * width..r * heads * width + hh * width + vl];
                let wv = &kv_b[(hh * stride + nope) * vl..(hh * stride + nope + vd) * vl]; // [vd, vl] rows
                let out = &mut er[hh * vd..(hh + 1) * vd];
                for row in 0..vd {
                    let w = &wv[row * vl..(row + 1) * vl];
                    out[row] = w.iter().zip(latent).map(|(&a, &b)| a * b).sum();
                }
            }
        });

        let merged = Tensor::from_vec(expanded, [b, t, heads * vd]);
        self.o_proj.forward(&merged)
    }

    /// DSA index lists of the `t` query rows of every batch entry, `None`
    /// without an indexer (dense attention). Full-indexer layers score their
    /// queries against `keys(batch)` (the `kv_len` indexer key rows of one
    /// batch entry) and publish the lists to `link`; shared-indexer layers
    /// reuse the last published selection.
    fn dsa_lists<'k>(
        &self,
        rows: Option<&IndexerRows>,
        b: usize,
        t: usize,
        kv_len: usize,
        keys: impl Fn(usize) -> &'k [f32],
        link: &mut Option<Vec<Vec<u32>>>,
    ) -> Option<Vec<Vec<u32>>> {
        match (rows, self.shared_indexer) {
            (Some((_, iq, iw)), _) => {
                let idx = self.indexer.as_ref().unwrap();
                let (ih, idim) = (idx.cfg.heads, idx.cfg.head_dim);
                let mut all = Vec::new();
                for batch in 0..b {
                    let bt = batch * t;
                    let (q, w) = (&iq[bt * ih * idim..(bt + t) * ih * idim], &iw[bt * ih..(bt + t) * ih]);
                    all.extend(dsa_select(keys(batch), kv_len, q, w, t, ih, idim, idx.cfg.topk));
                }
                *link = Some(all.clone());
                Some(all)
            }
            (None, true) => Some(link.clone().expect("shared-indexer layer before any full-indexer layer")),
            _ => None,
        }
    }
}

/// DSA indexer keys `[rows, dim]`, rotated queries `[rows, heads·dim]` and
/// scaled combining weights `[rows, heads]` of the new rows.
type IndexerRows = (Vec<f32>, Vec<f32>, Vec<f32>);

/// Shape of the attention of one batch entry's `t` queries over `kv_len`
/// rows shared by all `heads` (MQA of width `width`).
fn mqa_shape(heads: usize, width: usize, t: usize, kv_len: usize, kv_batch_stride: usize, scale: f32) -> AttentionShape {
    AttentionShape {
        batch: 1,
        q_len: t,
        kv_len,
        q_heads: heads,
        kv_heads: 1,
        head_dim: width,
        kv_batch_stride,
        causal: true,
        scale,
        window: None,
    }
}

/// The index lists of the `t` query rows of batch entry `batch`.
fn batch_lists(lists: &[Vec<u32>], batch: usize, t: usize) -> Vec<&[u32]> {
    lists[batch * t..(batch + 1) * t].iter().map(Vec::as_slice).collect()
}
