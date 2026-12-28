//! Gated DeltaNet (Qwen3.5 / Qwen3-Next): fused `q|k|v` input projection,
//! one decay rate per head, `silu`-gated output norm.

use super::{Pass, Recurrence};
use crate::models::config::LinearAttentionConfig;
use crate::models::kv_cache::LinearState;
use crate::models::transformer::LayerFactory;
use crate::nn::names::WEIGHT;
use crate::nn::{join_path, project_all, Forward, Init, Module, Param, Projection, ProjectionKind};
use crate::tensor::{will_record, Tensor};
use crate::Result;

pub const IN_PROJ_QKV: &str = "in_proj_qkv";
pub const IN_PROJ_Z: &str = "in_proj_z";
pub const IN_PROJ_B: &str = "in_proj_b";
pub const IN_PROJ_A: &str = "in_proj_a";
pub const CONV1D: &str = "conv1d";
pub const NORM: &str = "norm";
pub const OUT_PROJ: &str = "out_proj";

/// One Gated DeltaNet layer.
pub struct GatedDeltaNet {
    in_proj_qkv: Box<dyn Projection>,
    in_proj_z: Box<dyn Projection>,
    in_proj_b: Box<dyn Projection>,
    in_proj_a: Box<dyn Projection>,
    pub(super) core: Recurrence,
    out_proj: Box<dyn Projection>,
}

impl GatedDeltaNet {
    /// Projections of the block's weight type; the other two, one row per
    /// head, stay dense unless stored ternary.
    pub const BLOCK_PROJECTIONS: [&str; 3] = [IN_PROJ_QKV, IN_PROJ_Z, OUT_PROJ];

    pub(super) fn build(f: &mut LayerFactory<'_>, path: &str, cfg: LinearAttentionConfig) -> Result<Self> {
        let h = f.cfg.hidden_size;
        let (k, v, heads) = (cfg.key_size(), cfg.value_size(), cfg.value_heads);
        let conv = f.builder.tensor(
            &join_path(&join_path(path, CONV1D), WEIGHT),
            &[cfg.conv_dim(), cfg.conv_kernel],
            Init::Normal { mean: 0.0, std: 0.1 },
        )?;
        Ok(Self {
            in_proj_qkv: f.block_projection(&join_path(path, IN_PROJ_QKV), h, 2 * k + v, false)?,
            in_proj_z: f.block_projection(&join_path(path, IN_PROJ_Z), h, v, false)?,
            in_proj_b: f.projection(&join_path(path, IN_PROJ_B), h, heads, ProjectionKind::Dense, 0.02)?,
            in_proj_a: f.projection(&join_path(path, IN_PROJ_A), h, heads, ProjectionKind::Dense, 0.02)?,
            core: Recurrence::build(f, path, conv, NORM, cfg)?,
            out_proj: f.block_projection(&join_path(path, OUT_PROJ), v, h, true)?,
        })
    }

    /// `x: [B, T, H]` → `[B, T, H]`, continuing from (and updating) `state`;
    /// without one, from an empty state. Inference only.
    pub fn forward(&self, x: &Tensor, state: Option<&mut LinearState>) -> Tensor {
        assert!(!will_record([x]), "linear-attention layers support inference only");
        let (batch, seq, hidden) = (x.size(0), x.size(1), x.size(2));
        let [qkv, z, b, a] = project_all(x, [&*self.in_proj_qkv, &*self.in_proj_z, &*self.in_proj_b, &*self.in_proj_a]);
        let (qkv, z, b, a) = (qkv.to_vec(), z.to_vec(), b.to_vec(), a.to_vec());
        let out = self.core.run(Pass { qkv: &qkv, decay: &a, beta: &b, gate: &z, batch, seq }, state);
        self.out_proj.forward(&out).reshape([batch, seq, hidden])
    }
}

impl Module for GatedDeltaNet {
    fn own_params(&self) -> Vec<Param> {
        let mut params = vec![Param::dense(&join_path(CONV1D, WEIGHT), &self.core.conv)];
        params.extend(self.core.params());
        params
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            (IN_PROJ_QKV.into(), self.in_proj_qkv.as_ref() as &dyn Module),
            (IN_PROJ_Z.into(), self.in_proj_z.as_ref()),
            (IN_PROJ_B.into(), self.in_proj_b.as_ref()),
            (IN_PROJ_A.into(), self.in_proj_a.as_ref()),
            (NORM.into(), &self.core.norm),
            (OUT_PROJ.into(), self.out_proj.as_ref()),
        ]
    }
}
