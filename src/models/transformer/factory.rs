//! Construction of projections and norms from a model configuration.

use super::INIT_STD;
use crate::models::config::TransformerConfig;
use crate::nn::join_path;
use crate::nn::names::WEIGHT;
use crate::nn::{Init, LoRA, ParamBuilder, Projection, ProjectionKind, ProjectionSpec, RMSNorm, RotatedProjection, Rotation, SIGNS};
use crate::Result;

/// Builds projections for one model, attaching LoRA adapters where configured.
pub(in crate::models) struct LayerFactory<'a> {
    pub(in crate::models) cfg: &'a TransformerConfig,
    pub(in crate::models) builder: &'a mut dyn ParamBuilder,
}

impl LayerFactory<'_> {
    pub(in crate::models) fn projection(
        &mut self,
        path: &str,
        inp: usize,
        out: usize,
        kind: ProjectionKind,
        std: f32,
    ) -> Result<Box<dyn Projection>> {
        let spec = ProjectionSpec {
            in_features: inp,
            out_features: out,
            kind,
            // Dense layers ignore it unless their weights turn out to be packed (group-ternary sources).
            act_quant: self.cfg.act_quant(),
            init: Init::Normal { mean: 0.0, std },
        };
        let base = self.builder.projection(path, &spec)?;
        let base: Box<dyn Projection> = match &self.cfg.lora {
            Some(lora) if lora.applies_to(path) => Box::new(LoRA::build(base, path, lora, self.builder)?),
            _ => base,
        };
        Ok(match self.rotation(path, inp)? {
            Some(r) => Box::new(RotatedProjection::new(r, base)),
            None => base,
        })
    }

    /// The input rotation stored for the module at `path` (`<path>.signs`), if any.
    pub(in crate::models) fn rotation(&mut self, path: &str, width: usize) -> Result<Option<Rotation>> {
        let Some(block) = self.cfg.hadamard_block else { return Ok(None) };
        self.builder.optional(&join_path(path, SIGNS), &[width])?.map(|signs| Rotation::new(block, signs)).transpose()
    }

    pub(in crate::models) fn block_projection(
        &mut self,
        path: &str,
        inp: usize,
        out: usize,
        residual: bool,
    ) -> Result<Box<dyn Projection>> {
        let std = if residual { INIT_STD / (2.0 * self.cfg.num_layers as f32).sqrt() } else { INIT_STD };
        self.projection(path, inp, out, self.cfg.projection, std)
    }

    pub(in crate::models) fn norm(&mut self, path: &str) -> Result<RMSNorm> {
        self.norm_of(path, self.cfg.hidden_size)
    }

    pub(in crate::models) fn norm_of(&mut self, path: &str, size: usize) -> Result<RMSNorm> {
        let w = self.builder.tensor(&join_path(path, WEIGHT), &[size], Init::Ones)?;
        Ok(RMSNorm::from_weight(w, self.cfg.norm_eps))
    }
}
