//! Rotary position embedding module.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::functional::{self as F, RopeTables};
use super::Module;
use crate::tensor::Tensor;

/// Context extension of rotary embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum RopeScaling {
    /// YaRN (Peng et al. 2023), as in HuggingFace `rope_type: "yarn"`:
    /// frequencies below the `beta` correction range are interpolated by
    /// `factor`, those above kept, with a linear ramp between; `cos`/`sin`
    /// are multiplied by `attention_factor`.
    Yarn { factor: f32, original_max_positions: usize, beta_fast: f32, beta_slow: f32, attention_factor: f32, truncate: bool },
}

impl RopeScaling {
    /// YaRN with HuggingFace's defaults for the unspecified parameters.
    pub fn yarn(factor: f32, original_max_positions: usize) -> Self {
        Self::Yarn {
            factor,
            original_max_positions,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attention_factor: if factor <= 1.0 { 1.0 } else { 0.1 * factor.ln() + 1.0 },
            truncate: true,
        }
    }

    /// Rotation frequencies of a `head_dim`-wide head and the `cos`/`sin` gain.
    pub fn frequencies(scaling: Option<&Self>, head_dim: usize, theta: f32) -> (Vec<f32>, f32) {
        let base: Vec<f32> = (0..head_dim / 2).map(|i| 1.0 / theta.powf((2 * i) as f32 / head_dim as f32)).collect();
        match scaling {
            None => (base, 1.0),
            Some(&Self::Yarn { factor, original_max_positions, beta_fast, beta_slow, attention_factor, truncate }) => {
                let dim = head_dim as f32;
                let correction = |rotations: f32| {
                    dim * (original_max_positions as f32 / (rotations * 2.0 * std::f32::consts::PI)).ln() / (2.0 * theta.ln())
                };
                let (mut low, mut high) = (correction(beta_fast), correction(beta_slow));
                if truncate {
                    (low, high) = (low.floor(), high.ceil());
                }
                let (low, high) = (low.max(0.0), high.min(dim - 1.0));
                let span = if low == high { 0.001 } else { high - low };
                let freqs = base
                    .iter()
                    .enumerate()
                    .map(|(i, &f)| {
                        let extrapolate = 1.0 - ((i as f32 - low) / span).clamp(0.0, 1.0);
                        f / factor * (1.0 - extrapolate) + f * extrapolate
                    })
                    .collect();
                (freqs, attention_factor)
            }
        }
    }
}

/// Rotary position embedding with cached `cos`/`sin` tables.
#[derive(Clone)]
pub struct RotaryEmbedding {
    tables: Arc<RopeTables>,
}

impl RotaryEmbedding {
    pub fn new(head_dim: usize, max_positions: usize, theta: f32) -> Self {
        Self::with_scaling(head_dim, max_positions, theta, None)
    }

    /// Rotation of the first `rotary_dim` dimensions of every head (all of them
    /// unless the model uses partial rotary embeddings).
    pub fn with_scaling(rotary_dim: usize, max_positions: usize, theta: f32, scaling: Option<&RopeScaling>) -> Self {
        assert!(rotary_dim.is_multiple_of(2), "rotary embedding needs an even dimension");
        let (freqs, gain) = RopeScaling::frequencies(scaling, rotary_dim, theta);
        Self { tables: Arc::new(RopeTables::from_frequencies(&freqs, max_positions, gain)) }
    }

    pub fn max_positions(&self) -> usize {
        self.tables.max_positions
    }

    /// Rotate `x: [B, T, H, D]` for positions `start..start + T`.
    pub fn apply(&self, x: &Tensor, start: usize) -> Tensor {
        F::rope(x, &self.tables, start)
    }
}

impl Module for RotaryEmbedding {}
