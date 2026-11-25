//! Rotary position embedding module.

use std::sync::Arc;

use super::functional::{self as F, RopeTables};
use super::Module;
use crate::tensor::Tensor;

/// Rotary position embedding with cached `cos`/`sin` tables.
#[derive(Clone)]
pub struct RotaryEmbedding {
    tables: Arc<RopeTables>,
}

impl RotaryEmbedding {
    pub fn new(head_dim: usize, max_positions: usize, theta: f32) -> Self {
        Self { tables: Arc::new(RopeTables::new(head_dim, max_positions, theta)) }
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
