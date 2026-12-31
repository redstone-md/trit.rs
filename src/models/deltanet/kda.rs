//! Kimi Delta Attention (Kimi Linear, `modeling_kimi.py` with the FLA
//! kernels): separate `q`/`k`/`v` projections and convolutions, one decay
//! rate per key channel from a low-rank projection (`f_a_proj` → `f_b_proj`),
//! and a `sigmoid`-gated output norm whose gate is low-rank too
//! (`g_a_proj` → `g_b_proj`).

use super::{Pass, Recurrence};
use crate::models::config::LinearAttentionConfig;
use crate::models::kv_cache::LinearState;
use crate::models::transformer::names::{K_PROJ, O_PROJ, Q_PROJ, V_PROJ};
use crate::models::transformer::LayerFactory;
use crate::nn::names::WEIGHT;
use crate::nn::{join_path, project_all, Forward, Init, Module, Param, Projection, ProjectionKind};
use crate::tensor::{will_record, Tensor};
use crate::Result;

pub const Q_CONV1D: &str = "q_conv1d";
pub const K_CONV1D: &str = "k_conv1d";
pub const V_CONV1D: &str = "v_conv1d";
pub const F_A_PROJ: &str = "f_a_proj";
pub const F_B_PROJ: &str = "f_b_proj";
pub const B_PROJ: &str = "b_proj";
pub const G_A_PROJ: &str = "g_a_proj";
pub const G_B_PROJ: &str = "g_b_proj";
pub const O_NORM: &str = "o_norm";

/// One KDA layer.
pub struct KimiDeltaAttention {
    q_proj: Box<dyn Projection>,
    k_proj: Box<dyn Projection>,
    v_proj: Box<dyn Projection>,
    /// Depthwise convolutions of the queries, keys and values as stored
    /// (`[channels, kernel]`); the recurrence convolves their concatenation.
    convs: [Tensor; 3],
    f_a_proj: Box<dyn Projection>,
    f_b_proj: Box<dyn Projection>,
    b_proj: Box<dyn Projection>,
    g_a_proj: Box<dyn Projection>,
    g_b_proj: Box<dyn Projection>,
    pub(super) core: Recurrence,
    o_proj: Box<dyn Projection>,
}

impl KimiDeltaAttention {
    /// Projections that stay dense unless stored ternary: the low-rank decay
    /// and output gates and `β`.
    pub const DENSE_PROJECTIONS: [&str; 5] = [F_A_PROJ, F_B_PROJ, B_PROJ, G_A_PROJ, G_B_PROJ];

    pub(super) fn build(f: &mut LayerFactory<'_>, path: &str, cfg: LinearAttentionConfig) -> Result<Self> {
        let h = f.cfg.hidden_size;
        let (k, v, heads, rank) = (cfg.key_size(), cfg.value_size(), cfg.value_heads, cfg.value_dim);
        let mut conv = |name: &str, channels: usize| {
            let init = Init::Normal { mean: 0.0, std: 0.1 };
            f.builder.tensor(&join_path(&join_path(path, name), WEIGHT), &[channels, cfg.conv_kernel], init)
        };
        let convs = [conv(Q_CONV1D, k)?, conv(K_CONV1D, k)?, conv(V_CONV1D, v)?];
        let joined = Tensor::from_vec(convs.iter().flat_map(|c| c.to_vec()).collect::<Vec<_>>(), [cfg.conv_dim(), cfg.conv_kernel]);
        let mut dense = |name: &str, inp: usize, out: usize| f.projection(&join_path(path, name), inp, out, ProjectionKind::Dense, 0.02);
        let (f_a_proj, f_b_proj) = (dense(F_A_PROJ, h, rank)?, dense(F_B_PROJ, rank, heads * cfg.decay_width())?);
        let (g_a_proj, g_b_proj) = (dense(G_A_PROJ, h, rank)?, dense(G_B_PROJ, rank, v)?);
        let b_proj = dense(B_PROJ, h, heads)?;
        Ok(Self {
            q_proj: f.block_projection(&join_path(path, Q_PROJ), h, k, false)?,
            k_proj: f.block_projection(&join_path(path, K_PROJ), h, k, false)?,
            v_proj: f.block_projection(&join_path(path, V_PROJ), h, v, false)?,
            convs,
            f_a_proj,
            f_b_proj,
            b_proj,
            g_a_proj,
            g_b_proj,
            core: Recurrence::build(f, path, joined, O_NORM, cfg)?,
            o_proj: f.block_projection(&join_path(path, O_PROJ), v, h, true)?,
        })
    }

    /// `x: [B, T, H]` → `[B, T, H]`, continuing from (and updating) `state`;
    /// without one, from an empty state. Inference only.
    pub fn forward(&self, x: &Tensor, state: Option<&mut LinearState>) -> Tensor {
        assert!(!will_record([x]), "linear-attention layers support inference only");
        let (batch, seq, hidden) = (x.size(0), x.size(1), x.size(2));
        let projections = [&*self.q_proj, &*self.k_proj, &*self.v_proj, &*self.f_a_proj, &*self.b_proj, &*self.g_a_proj];
        let [q, k, v, f_a, b, g_a] = project_all(x, projections);
        let (decay, gate) = (self.f_b_proj.forward(&f_a).to_vec(), self.g_b_proj.forward(&g_a).to_vec());
        // Rows of the convolution input: queries, keys, values.
        let (q, k, v) = (q.to_vec(), k.to_vec(), v.to_vec());
        let (kw, vw) = (self.core.cfg.key_size(), self.core.cfg.value_size());
        let mut qkv = Vec::with_capacity(q.len() + k.len() + v.len());
        for r in 0..batch * seq {
            [(&q, kw), (&k, kw), (&v, vw)].iter().for_each(|(x, width)| qkv.extend_from_slice(&x[r * width..(r + 1) * width]));
        }
        let out = self.core.run(Pass { qkv: &qkv, decay: &decay, beta: &b.to_vec(), gate: &gate, batch, seq }, state);
        self.o_proj.forward(&out).reshape([batch, seq, hidden])
    }
}

impl Module for KimiDeltaAttention {
    fn own_params(&self) -> Vec<Param> {
        let names = [Q_CONV1D, K_CONV1D, V_CONV1D];
        let mut params: Vec<Param> = names.iter().zip(&self.convs).map(|(n, c)| Param::dense(&join_path(n, WEIGHT), c)).collect();
        params.extend(self.core.params());
        params
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            (Q_PROJ.into(), self.q_proj.as_ref() as &dyn Module),
            (K_PROJ.into(), self.k_proj.as_ref()),
            (V_PROJ.into(), self.v_proj.as_ref()),
            (F_A_PROJ.into(), self.f_a_proj.as_ref()),
            (F_B_PROJ.into(), self.f_b_proj.as_ref()),
            (B_PROJ.into(), self.b_proj.as_ref()),
            (G_A_PROJ.into(), self.g_a_proj.as_ref()),
            (G_B_PROJ.into(), self.g_b_proj.as_ref()),
            (O_NORM.into(), &self.core.norm),
            (O_PROJ.into(), self.o_proj.as_ref()),
        ]
    }
}
