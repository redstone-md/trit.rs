//! Gated DeltaNet linear attention (Qwen3.5 / Qwen3-Next hybrids).
//!
//! Every value head keeps a `key_dim × value_dim` state `S`. For each token:
//! the projected queries, keys and values pass a causal depthwise convolution
//! with SiLU; queries and keys are L2-normalised (queries also scaled by
//! `1/√key_dim`); then `S ← exp(g)·S`, `δ = β·(v − Sᵀk)`, `S ← S + k δᵀ` and
//! the output is `Sᵀq`, with the decay `g = −exp(A)·softplus(a + dt_bias)` and
//! the write strength `β = sigmoid(b)` predicted per token and head. The
//! output of each head is RMS-normalised and gated by `silu(z)` before the
//! output projection. The recurrent form is used for prompts too: it is exact
//! and cheap next to the projections on a CPU. Speculative decoding rewinds
//! the state by replaying recorded inputs (see [`LinearState`]).

use super::config::LinearAttentionConfig;
use super::kv_cache::LinearState;
use super::transformer::LayerFactory;
use crate::kernels::pool;
use crate::kernels::vector::{axpy, dot};
use crate::nn::{join_path, project_all, Forward, Init, Module, Projection, ProjectionKind, RMSNorm};
use crate::tensor::{will_record, Tensor};
use crate::Result;

pub const IN_PROJ_QKV: &str = "in_proj_qkv";
pub const IN_PROJ_Z: &str = "in_proj_z";
pub const IN_PROJ_B: &str = "in_proj_b";
pub const IN_PROJ_A: &str = "in_proj_a";
pub const CONV1D: &str = "conv1d";
pub const DT_BIAS: &str = "dt_bias";
pub const A_LOG: &str = "A_log";
pub const NORM: &str = "norm";
pub const OUT_PROJ: &str = "out_proj";

/// One Gated DeltaNet layer.
pub struct GatedDeltaNet {
    in_proj_qkv: Box<dyn Projection>,
    in_proj_z: Box<dyn Projection>,
    in_proj_b: Box<dyn Projection>,
    in_proj_a: Box<dyn Projection>,
    /// Depthwise convolution `[conv_dim, kernel]` (oldest tap first).
    conv: Tensor,
    dt_bias: Tensor,
    a_log: Tensor,
    norm: RMSNorm,
    out_proj: Box<dyn Projection>,
    cfg: LinearAttentionConfig,
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// `x / sqrt(Σx² + 1e-6)` (as the FLA kernels) times `scale`.
fn l2_normalize(x: &[f32], scale: f32) -> Vec<f32> {
    let inv = 1.0 / (dot(x, x) + 1e-6).sqrt() * scale;
    x.iter().map(|v| v * inv).collect()
}

/// Run value head `h` over `seq` positions of convolved inputs `mixed`
/// (`[seq, conv_dim]`) and `gates` (`[seq, value_heads]`), updating its
/// `[dk, dv]` state `s` in place, or, with `start`, writing `s` from the
/// state in `start` (folded into the first step's decay: one sweep over the
/// state instead of a copy and a sweep); with `out`, the outputs `[seq, dv]`
/// are written there (a replay of known positions needs none).
pub(super) fn scan_head(
    c: &LinearAttentionConfig,
    h: usize,
    mixed: &[f32],
    gates: &[(f32, f32)],
    seq: usize,
    (s, mut start): (&mut [f32], Option<&[f32]>),
    mut out: Option<&mut [f32]>,
) {
    let (dk, dv, conv_dim) = (c.key_dim, c.value_dim, c.conv_dim());
    let kh = h / (c.value_heads / c.key_heads);
    let mut kv = vec![0.0f32; dv];
    for t in 0..seq {
        let row = &mixed[t * conv_dim..(t + 1) * conv_dim];
        let k = l2_normalize(&row[c.key_size() + kh * dk..c.key_size() + (kh + 1) * dk], 1.0);
        let v = &row[2 * c.key_size() + h * dv..2 * c.key_size() + (h + 1) * dv];
        let (decay, beta) = gates[t * c.value_heads + h];
        // The state before this step: `start` for the first one, else `s`.
        // The decay is applied on the fly in both sweeps below (recomputed,
        // so bit for bit as a separate decay sweep), one sweep fewer per
        // step. The head's state (64 KiB at 128 × 128) stays in L2 between
        // the sweeps of a step, so this saves cache bandwidth and multiplies,
        // not memory traffic: decoding reads and writes it once either way.
        let from = start.take();
        kv.fill(0.0);
        for (i, &ki) in k.iter().enumerate() {
            let prev = from.map_or(&s[i * dv..(i + 1) * dv], |f| &f[i * dv..(i + 1) * dv]);
            kv.iter_mut().zip(prev).for_each(|(m, &x)| *m += ki * (x * decay));
        }
        let delta: Vec<f32> = v.iter().zip(&kv).map(|(v, m)| (v - m) * beta).collect();
        let q = out.is_some().then(|| l2_normalize(&row[kh * dk..(kh + 1) * dk], 1.0 / (dk as f32).sqrt()));
        let mut o = out.as_deref_mut().map(|out| {
            let o = &mut out[t * dv..(t + 1) * dv];
            o.fill(0.0);
            o
        });
        // `S ← decay·S + k δᵀ`, and the output `Sᵀq` from each updated row.
        for (i, &ki) in k.iter().enumerate() {
            let si = &mut s[i * dv..(i + 1) * dv];
            match from {
                Some(f) => si.iter_mut().zip(&f[i * dv..(i + 1) * dv]).zip(&delta).for_each(|((y, &x), &d)| *y = x * decay + ki * d),
                None => si.iter_mut().zip(&delta).for_each(|(y, &d)| *y = *y * decay + ki * d),
            }
            if let (Some(o), Some(q)) = (o.as_deref_mut(), &q) {
                axpy(q[i], si, o);
            }
        }
    }
    // No positions: the state is the starting one.
    if let Some(from) = start {
        s.copy_from_slice(from);
    }
}

impl GatedDeltaNet {
    pub(super) fn build(f: &mut LayerFactory<'_>, path: &str, cfg: LinearAttentionConfig) -> Result<Self> {
        let h = f.cfg.hidden_size;
        let (k, v, heads) = (cfg.key_size(), cfg.value_size(), cfg.value_heads);
        let conv = f.builder.tensor(
            &join_path(&join_path(path, CONV1D), crate::nn::names::WEIGHT),
            &[cfg.conv_dim(), cfg.conv_kernel],
            Init::Normal { mean: 0.0, std: 0.1 },
        )?;
        Ok(Self {
            in_proj_qkv: f.block_projection(&join_path(path, IN_PROJ_QKV), h, 2 * k + v, false)?,
            in_proj_z: f.block_projection(&join_path(path, IN_PROJ_Z), h, v, false)?,
            // The small gate projections stay dense unless stored ternary.
            in_proj_b: f.projection(&join_path(path, IN_PROJ_B), h, heads, ProjectionKind::Dense, 0.02)?,
            in_proj_a: f.projection(&join_path(path, IN_PROJ_A), h, heads, ProjectionKind::Dense, 0.02)?,
            conv,
            dt_bias: f.builder.tensor(&join_path(path, DT_BIAS), &[heads], Init::Ones)?,
            a_log: f.builder.tensor(&join_path(path, A_LOG), &[heads], Init::Zeros)?,
            norm: f.norm_of(&join_path(path, NORM), cfg.value_dim)?,
            out_proj: f.block_projection(&join_path(path, OUT_PROJ), v, h, true)?,
            cfg,
        })
    }

    /// `x: [B, T, H]` → `[B, T, H]`, continuing from (and updating) `state`;
    /// without one, from an empty state. Inference only.
    pub fn forward(&self, x: &Tensor, state: Option<&mut LinearState>) -> Tensor {
        assert!(!will_record([x]), "linear-attention layers support inference only");
        let (batch, seq, hidden) = (x.size(0), x.size(1), x.size(2));
        let mut fresh;
        let state = match state {
            Some(s) => s,
            None => {
                fresh = LinearState::for_config(batch, &self.cfg);
                &mut fresh
            }
        };
        let [qkv, z, b, a] = project_all(x, [&*self.in_proj_qkv, &*self.in_proj_z, &*self.in_proj_b, &*self.in_proj_a]);
        let (qkv, z, b, a) = (qkv.to_vec(), z.to_vec(), b.to_vec(), a.to_vec());
        let c = self.cfg;
        let (conv_dim, heads, dk, dv) = (c.conv_dim(), c.value_heads, c.key_dim, c.value_dim);
        let mut out = vec![0.0f32; batch * seq * c.value_size()];
        let (from, to) = state.begin_pass();
        for bi in 0..batch {
            let rows = bi * seq..(bi + 1) * seq;
            let mixed = self.convolve(&qkv[rows.start * conv_dim..rows.end * conv_dim], seq, state.conv_mut(bi));
            let gates: Vec<(f32, f32)> = (rows.start * heads..rows.end * heads)
                .map(|i| {
                    let h = i % heads;
                    let decay = (-self.a_log.data()[h].exp() * softplus(a[i] + self.dt_bias.data()[h])).exp();
                    (decay, 1.0 / (1.0 + (-b[i]).exp()))
                })
                .collect();
            // Head-major output `[heads, seq, dv]`, one task per value head.
            let mut head_out = vec![0.0f32; heads * seq * dv];
            pool::for_each_chunk_pair(&mut head_out, seq * dv, state.slots_mut(bi), 2 * dk * dv, |h, o, slots| {
                scan_head(&c, h, &mixed, &gates, seq, LinearState::work_slot(slots, from, to), Some(o))
            });
            state.record(bi, &qkv[rows.start * conv_dim..rows.end * conv_dim], &mixed, &gates);
            for t in 0..seq {
                for h in 0..heads {
                    let row = (rows.start + t) * c.value_size() + h * dv;
                    let o = &head_out[(h * seq + t) * dv..(h * seq + t + 1) * dv];
                    out[row..row + dv].copy_from_slice(&self.gated_norm(o, &z[row..row + dv]));
                }
            }
        }
        self.out_proj.forward(&Tensor::from_vec(out, [batch, seq, c.value_size()])).reshape([batch, seq, hidden])
    }

    /// Causal depthwise convolution + SiLU of `[seq, conv_dim]` inputs, with
    /// `history` (`[conv_dim, kernel - 1]`) holding the previous inputs.
    fn convolve(&self, x: &[f32], seq: usize, history: &mut [f32]) -> Vec<f32> {
        let (dim, k) = (self.cfg.conv_dim(), self.cfg.conv_kernel);
        let w = self.conv.data();
        let mut out = vec![0.0f32; seq * dim];
        let mut window = vec![0.0f32; k - 1 + seq];
        for ch in 0..dim {
            let hist = &mut history[ch * (k - 1)..(ch + 1) * (k - 1)];
            window[..k - 1].copy_from_slice(hist);
            for t in 0..seq {
                window[k - 1 + t] = x[t * dim + ch];
            }
            let taps = &w[ch * k..(ch + 1) * k];
            for t in 0..seq {
                out[t * dim + ch] = silu(dot(taps, &window[t..t + k]));
            }
            hist.copy_from_slice(&window[seq..seq + k - 1]);
        }
        out
    }

    /// `rmsnorm(o) · w · silu(z)` for one head.
    fn gated_norm(&self, o: &[f32], z: &[f32]) -> Vec<f32> {
        let inv = 1.0 / (dot(o, o) / o.len() as f32 + self.norm.eps()).sqrt();
        let w = self.norm.weight().data();
        o.iter().zip(z).zip(w.iter()).map(|((&o, &z), &w)| o * inv * w * silu(z)).collect()
    }
}

impl Module for GatedDeltaNet {
    fn own_params(&self) -> Vec<crate::nn::Param> {
        vec![
            crate::nn::Param::dense(&join_path(CONV1D, crate::nn::names::WEIGHT), &self.conv),
            crate::nn::Param::dense(DT_BIAS, &self.dt_bias),
            crate::nn::Param::dense(A_LOG, &self.a_log),
        ]
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            (IN_PROJ_QKV.into(), self.in_proj_qkv.as_ref() as &dyn Module),
            (IN_PROJ_Z.into(), self.in_proj_z.as_ref()),
            (IN_PROJ_B.into(), self.in_proj_b.as_ref()),
            (IN_PROJ_A.into(), self.in_proj_a.as_ref()),
            (NORM.into(), &self.norm),
            (OUT_PROJ.into(), self.out_proj.as_ref()),
        ]
    }
}
