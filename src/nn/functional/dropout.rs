//! Inverted dropout.

use crate::rng;
use crate::tensor::{Backward, Ctx, Tensor};

struct MaskBackward {
    mask: Vec<f32>,
}

impl Backward for MaskBackward {
    fn name(&self) -> &'static str {
        "DropoutBackward"
    }

    fn backward(&self, _ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        vec![Some(grad.iter().zip(&self.mask).map(|(g, m)| g * m).collect())]
    }
}

/// Inverted dropout (identity when `!training` or `p == 0`).
pub fn dropout(x: &Tensor, p: f32, training: bool) -> Tensor {
    if !training || p <= 0.0 {
        return x.clone();
    }
    assert!(p < 1.0, "dropout probability must be < 1");
    let keep = 1.0 / (1.0 - p);
    let mut mask = rng::uniform_vec(x.numel(), 0.0, 1.0);
    mask.iter_mut().for_each(|m| *m = if *m >= p { keep } else { 0.0 });
    let out = x.data().iter().zip(&mask).map(|(v, m)| v * m).collect();
    Tensor::from_op(out, x.shape().clone(), MaskBackward { mask }, vec![x.clone()])
}
