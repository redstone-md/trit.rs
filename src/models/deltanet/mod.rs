//! Delta-rule linear attention: Gated DeltaNet (Qwen3.5 / Qwen3-Next
//! hybrids) and Kimi Delta Attention (KDA, Kimi Linear).
//!
//! Every value head keeps a `key_dim × value_dim` state `S`. For each token:
//! the projected queries, keys and values pass a causal depthwise convolution
//! with SiLU; queries and keys are L2-normalised (queries also scaled by
//! `1/√key_dim`); then `S ← diag(α)·S`, `δ = β·(v − Sᵀk)`, `S ← S + k δᵀ` and
//! the output is `Sᵀq`, with the decay `α = exp(−exp(A)·softplus(a + dt_bias))`
//! and the write strength `β = sigmoid(b)` predicted per token and head.
//! Gated DeltaNet decays the whole state at one rate (`α` is a scalar); KDA
//! decays every state row, i.e. every key channel, at its own (`a` comes from
//! a low-rank projection with one output per head and key channel), in
//! GLM-5.3-Flash bounded below as `exp(bound · sigmoid(exp(A)·(a + dt_bias)))`. The
//! output of each head is RMS-normalised and gated (`silu(z)` in Gated
//! DeltaNet, `sigmoid(g)` in KDA and in Qwen4) before the output projection. The two
//! layers differ only in their projections ([`GatedDeltaNet`],
//! [`KimiDeltaAttention`]); the convolution, the gates, the recurrence and
//! the output norm are one implementation ([`Recurrence`]). The recurrent
//! form is used for prompts too: it is exact and cheap next to the
//! projections on a CPU. Speculative decoding rewinds the state by replaying
//! recorded inputs (see [`LinearState`]).

mod gated;
mod kda;

pub use gated::GatedDeltaNet;
pub use kda::KimiDeltaAttention;

use super::config::{LinearAttentionConfig, LinearKind};
use super::kv_cache::LinearState;
use super::transformer::names::{LINEAR_ATTN, SELF_ATTN};
use super::transformer::LayerFactory;
use crate::kernels::pool;
use crate::kernels::vector::{axpy, dot};
use crate::nn::{join_path, Init, Module, Param, RMSNorm};
use crate::tensor::Tensor;
use crate::Result;

pub const DT_BIAS: &str = "dt_bias";
pub const A_LOG: &str = "A_log";

/// Channels a parallel task convolves.
const CHANNELS: usize = 1024;

/// A delta-rule layer of either kind.
pub enum DeltaRule {
    Gated(GatedDeltaNet),
    Kimi(KimiDeltaAttention),
}

impl DeltaRule {
    /// Checkpoint name of the layer inside its block: Qwen3.5 calls it
    /// `linear_attn`, Kimi Linear `self_attn` like its MLA layers.
    pub fn module_name(kind: LinearKind) -> &'static str {
        match kind {
            LinearKind::GatedDeltaNet => LINEAR_ATTN,
            LinearKind::Kda => SELF_ATTN,
        }
    }

    /// The layer of `cfg.kind` in the block at `block`.
    pub(super) fn build(f: &mut LayerFactory<'_>, block: &str, cfg: LinearAttentionConfig) -> Result<Self> {
        let path = join_path(block, Self::module_name(cfg.kind));
        Ok(match cfg.kind {
            LinearKind::GatedDeltaNet => Self::Gated(GatedDeltaNet::build(f, &path, cfg)?),
            LinearKind::Kda => Self::Kimi(KimiDeltaAttention::build(f, &path, cfg)?),
        })
    }

    pub fn name(&self) -> &'static str {
        Self::module_name(self.inner().1.cfg.kind)
    }

    fn inner(&self) -> (&dyn Module, &Recurrence) {
        match self {
            Self::Gated(l) => (l, &l.core),
            Self::Kimi(l) => (l, &l.core),
        }
    }

    /// `x: [B, T, H]` → `[B, T, H]`, continuing from (and updating) `state`;
    /// without one, from an empty state. Inference only.
    pub fn forward(&self, x: &Tensor, state: Option<&mut LinearState>) -> Tensor {
        match self {
            Self::Gated(l) => l.forward(x, state),
            Self::Kimi(l) => l.forward(x, state),
        }
    }
}

impl Module for DeltaRule {
    fn own_params(&self) -> Vec<Param> {
        self.inner().0.own_params()
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        self.inner().0.children()
    }
}

#[inline]
pub(super) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(super) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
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

/// The inputs of one pass of a delta-rule layer over `batch × seq` rows.
pub(super) struct Pass<'a> {
    /// Convolution inputs `[rows, conv_dim]`: queries, keys, values.
    pub qkv: &'a [f32],
    /// Decay logits `[rows, value_heads, decay_width]` (before `dt_bias`).
    pub decay: &'a [f32],
    /// Write-strength logits `[rows, value_heads]`.
    pub beta: &'a [f32],
    /// Output-gate logits `[rows, value_size]`.
    pub gate: &'a [f32],
    pub batch: usize,
    pub seq: usize,
}

/// What every delta-rule layer has besides its projections: the
/// convolution, the decay parameters, the output norm and the shape.
pub(super) struct Recurrence {
    /// Depthwise convolution `[conv_dim, kernel]` (oldest tap first).
    conv: Tensor,
    /// `[value_heads]`.
    a_log: Tensor,
    /// `[value_heads, decay_width]`.
    dt_bias: Tensor,
    /// RMS norm of every head's output, `[value_dim]`.
    norm: RMSNorm,
    cfg: LinearAttentionConfig,
}

impl Recurrence {
    /// Decay parameters and the output norm `norm` of the layer at `path`, with the convolution `conv`.
    fn build(f: &mut LayerFactory<'_>, path: &str, conv: Tensor, norm: &str, cfg: LinearAttentionConfig) -> Result<Self> {
        let heads = cfg.value_heads;
        Ok(Self {
            conv,
            dt_bias: f.builder.tensor(&join_path(path, DT_BIAS), &[heads * cfg.decay_width()], Init::Ones)?,
            a_log: f.builder.tensor(&join_path(path, A_LOG), &[heads], Init::Zeros)?,
            norm: f.norm_of(&join_path(path, norm), cfg.value_dim)?,
            cfg,
        })
    }

    /// The decay parameters (the convolution and the norm are the layers' to name).
    fn params(&self) -> [Param; 2] {
        [Param::dense(DT_BIAS, &self.dt_bias), Param::dense(A_LOG, &self.a_log)]
    }

    /// Run the recurrence over a pass, continuing from (and updating)
    /// `state`, or from an empty state: the gated, normalised outputs of
    /// every head, `[batch, seq, value_size]`.
    fn run(&self, pass: Pass<'_>, state: Option<&mut LinearState>) -> Tensor {
        let Pass { qkv, gate, batch, seq, .. } = pass;
        let mut fresh;
        let state = match state {
            Some(s) => s,
            None => {
                fresh = LinearState::for_config(batch, &self.cfg);
                &mut fresh
            }
        };
        let c = self.cfg;
        let (conv_dim, heads, dk, dv, stride) = (c.conv_dim(), c.value_heads, c.key_dim, c.value_dim, c.gate_stride());
        let gates = self.gates(pass.decay, pass.beta);
        let mut out = vec![0.0f32; batch * seq * c.value_size()];
        let (from, to) = state.begin_pass();
        for bi in 0..batch {
            let rows = bi * seq..(bi + 1) * seq;
            let inputs = &qkv[rows.start * conv_dim..rows.end * conv_dim];
            let mixed = self.convolve(inputs, seq, state.conv_mut(bi));
            let gates = &gates[rows.start * heads * stride..rows.end * heads * stride];
            // Head-major output `[heads, seq, dv]`, one task per value head.
            let mut head_out = vec![0.0f32; heads * seq * dv];
            pool::for_each_chunk_pair(&mut head_out, seq * dv, state.slots_mut(bi), 2 * dk * dv, |h, o, slots| {
                scan_head(&c, h, &mixed, gates, seq, LinearState::work_slot(slots, from, to), Some(o))
            });
            state.record(bi, inputs, &mixed, gates);
            let (out, gate) = (&mut out[rows.start * c.value_size()..rows.end * c.value_size()], &gate[rows.start * c.value_size()..]);
            pool::for_each_chunk(out, dv, |i, out| {
                let (t, h) = (i / heads, i % heads);
                self.gated_norm(&head_out[(h * seq + t) * dv..][..dv], &gate[i * dv..][..dv], out);
            });
        }
        Tensor::from_vec(out, [batch, seq, c.value_size()])
    }

    /// Gates `[rows, value_heads, gate_stride]`: the decay rates
    /// of every head (see [`Self::decay_rate`]), then `β = sigmoid(b)`.
    fn gates(&self, decay: &[f32], beta: &[f32]) -> Vec<f32> {
        let (heads, width) = (self.cfg.value_heads, self.cfg.decay_width());
        let (a_log, dt_bias) = (self.a_log.data(), self.dt_bias.data());
        let mut gates = vec![0.0; beta.len() * (width + 1)];
        pool::for_each_chunk(&mut gates, width + 1, |i, gates| {
            let h = i % heads;
            let (rate, logits, bias) = (a_log[h].exp(), &decay[i * width..(i + 1) * width], &dt_bias[h * width..(h + 1) * width]);
            let (rates, strength) = gates.split_at_mut(width);
            rates.iter_mut().zip(logits).zip(bias).for_each(|((r, &a), &d)| *r = self.decay_rate(rate, a + d));
            strength[0] = sigmoid(beta[i]);
        });
        gates
    }

    /// The decay rate of a logit, bias included, at the head's rate `exp(A)`:
    /// `exp(−rate·softplus(logit))`, or `exp(bound·sigmoid(rate·logit))`.
    fn decay_rate(&self, rate: f32, logit: f32) -> f32 {
        match self.cfg.gate_lower_bound {
            Some(bound) => (bound * sigmoid(rate * logit)).exp(),
            None => (-rate * softplus(logit)).exp(),
        }
    }

    /// Causal depthwise convolution + SiLU of `[seq, conv_dim]` inputs, with
    /// `history` (`[conv_dim, kernel - 1]`) holding the previous inputs.
    fn convolve(&self, x: &[f32], seq: usize, history: &mut [f32]) -> Vec<f32> {
        let (dim, k) = (self.cfg.conv_dim(), self.cfg.conv_kernel);
        let w = self.conv.data();
        // Channel by channel, `[dim, seq]`.
        let mut mixed = vec![0.0f32; dim * seq];
        pool::for_each_chunk_pair(&mut mixed, CHANNELS * seq, history, CHANNELS * (k - 1), |c, mixed, history| {
            let mut window = vec![0.0f32; k - 1 + seq];
            for (i, (out, hist)) in mixed.chunks_exact_mut(seq).zip(history.chunks_exact_mut(k - 1)).enumerate() {
                let ch = c * CHANNELS + i;
                let (before, new) = window.split_at_mut(k - 1);
                before.copy_from_slice(hist);
                new.iter_mut().enumerate().for_each(|(t, new)| *new = x[t * dim + ch]);
                let taps = &w[ch * k..(ch + 1) * k];
                out.iter_mut().zip(window.windows(k)).for_each(|(o, window)| *o = silu(dot(taps, window)));
                hist.copy_from_slice(&window[seq..]);
            }
        });
        if seq == 1 {
            return mixed;
        }
        let mut out = vec![0.0f32; seq * dim];
        pool::for_each_chunk(&mut out, dim, |t, row| row.iter_mut().enumerate().for_each(|(ch, o)| *o = mixed[ch * seq + t]));
        out
    }

    /// `rmsnorm(o) · w · act(z)` for one head into `out`, with the output
    /// gate `act` of the layer's kind.
    fn gated_norm(&self, o: &[f32], z: &[f32], out: &mut [f32]) {
        let inv = 1.0 / (dot(o, o) / o.len() as f32 + self.norm.eps()).sqrt();
        let w = self.norm.weight().data();
        let act = if self.cfg.sigmoid_gate || self.cfg.kind == LinearKind::Kda { sigmoid } else { silu };
        for (((y, &o), &z), &w) in out.iter_mut().zip(o).zip(z).zip(w.iter()) {
            *y = o * inv * w * act(z);
        }
    }
}

/// Run value head `h` over `seq` positions of convolved inputs `mixed`
/// (`[seq, conv_dim]`) and `gates` (`[seq, value_heads, gate_stride]`),
/// updating its `[dk, dv]` state `s` in place, or, with `start`, writing `s`
/// from the state in `start` (folded into the first step's decay: one sweep
/// over the state instead of a copy and a sweep); with `out`, the outputs
/// `[seq, dv]` are written there (a replay of known positions needs none).
pub(super) fn scan_head(
    c: &LinearAttentionConfig,
    h: usize,
    mixed: &[f32],
    gates: &[f32],
    seq: usize,
    (s, mut start): (&mut [f32], Option<&[f32]>),
    mut out: Option<&mut [f32]>,
) {
    let (dk, dv, conv_dim, stride) = (c.key_dim, c.value_dim, c.conv_dim(), c.gate_stride());
    let kh = h / (c.value_heads / c.key_heads);
    // State row `i` decays at rate `decay[i · step]`: its own (KDA) or the
    // head's single one (Gated DeltaNet).
    let step = usize::from(stride > 2);
    let mut kv = vec![0.0f32; dv];
    for t in 0..seq {
        let row = &mixed[t * conv_dim..(t + 1) * conv_dim];
        let k = l2_normalize(&row[c.key_size() + kh * dk..c.key_size() + (kh + 1) * dk], 1.0);
        let v = &row[2 * c.key_size() + h * dv..2 * c.key_size() + (h + 1) * dv];
        let gate = &gates[(t * c.value_heads + h) * stride..(t * c.value_heads + h + 1) * stride];
        let (decay, beta) = (&gate[..stride - 1], gate[stride - 1]);
        // The state before this step: `start` for the first one, else `s`.
        // The decay is applied on the fly in both sweeps below (recomputed,
        // so bit for bit as a separate decay sweep), one sweep fewer per
        // step. The head's state (64 KiB at 128 × 128) stays in L2 between
        // the sweeps of a step, so this saves cache bandwidth and multiplies,
        // not memory traffic: decoding reads and writes it once either way.
        let from = start.take();
        kv.fill(0.0);
        for (i, &ki) in k.iter().enumerate() {
            let (prev, d) = (from.map_or(&s[i * dv..(i + 1) * dv], |f| &f[i * dv..(i + 1) * dv]), decay[i * step]);
            kv.iter_mut().zip(prev).for_each(|(m, &x)| *m += ki * (x * d));
        }
        let delta: Vec<f32> = v.iter().zip(&kv).map(|(v, m)| (v - m) * beta).collect();
        let q = out.is_some().then(|| l2_normalize(&row[kh * dk..(kh + 1) * dk], 1.0 / (dk as f32).sqrt()));
        let mut o = out.as_deref_mut().map(|out| {
            let o = &mut out[t * dv..(t + 1) * dv];
            o.fill(0.0);
            o
        });
        // `S ← diag(α)·S + k δᵀ`, and the output `Sᵀq` from each updated row.
        for (i, &ki) in k.iter().enumerate() {
            let (si, d) = (&mut s[i * dv..(i + 1) * dv], decay[i * step]);
            match from {
                Some(f) => si.iter_mut().zip(&f[i * dv..(i + 1) * dv]).zip(&delta).for_each(|((y, &x), &dl)| *y = x * d + ki * dl),
                None => si.iter_mut().zip(&delta).for_each(|(y, &dl)| *y = *y * d + ki * dl),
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
