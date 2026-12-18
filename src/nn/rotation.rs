//! Signed Walsh–Hadamard input rotations (PrismML's "folded" ternary packs).
//!
//! Some ternary checkpoints store `W · Hᵀ` instead of `W`, where `H` applies
//! a sign flip followed by a normalised Walsh–Hadamard transform to every
//! `block` consecutive inputs: the rotation spreads activation outliers, so
//! the weights ternarise with less error. Such a projection must rotate its
//! input the same way (`x' = H(s ⊙ x)`), and a rotated embedding table must
//! be rotated back after lookup (`e = s ⊙ H e'`). `H` is symmetric and
//! orthonormal, so the backward pass of a rotation is the inverse rotation.

use std::sync::Arc;

use super::{Forward, Module, Param, Projection};
use crate::quant::{ActQuant, PackedTernary};
use crate::tensor::{Backward, Ctx, Tensor};

/// Name of the sign vector next to a rotated weight (`<module>.signs`).
pub const SIGNS: &str = "signs";

/// In-place normalised Walsh–Hadamard transform of one block (Sylvester order).
fn fwht(x: &mut [f32]) {
    let n = x.len();
    let mut h = 1;
    while h < n {
        for i in (0..n).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (x[j], x[j + h]);
                (x[j], x[j + h]) = (a + b, a - b);
            }
        }
        h *= 2;
    }
    let scale = 1.0 / (n as f32).sqrt();
    x.iter_mut().for_each(|v| *v *= scale);
}

/// A signed block Hadamard rotation of `signs.len()`-wide rows.
#[derive(Clone, Debug)]
pub struct Rotation {
    block: usize,
    signs: Tensor,
}

impl Rotation {
    pub fn new(block: usize, signs: Tensor) -> crate::Result<Self> {
        let width = signs.numel();
        if !block.is_power_of_two() || !width.is_multiple_of(block) {
            crate::bail!(Shape, "Hadamard block {block} must be a power of two dividing the width {width}");
        }
        if signs.data().iter().any(|&s| s != 1.0 && s != -1.0) {
            crate::bail!(Format, "Hadamard signs must be ±1");
        }
        Ok(Self { block, signs })
    }

    pub fn width(&self) -> usize {
        self.signs.numel()
    }

    pub fn signs(&self) -> &Tensor {
        &self.signs
    }

    /// Same transform as `other`.
    pub fn same_as(&self, other: &Rotation) -> bool {
        self.block == other.block && *self.signs.data() == *other.signs.data()
    }

    /// Rotate every row of `data` in place (`inverse`: `s ⊙ H x`, else `H(s ⊙ x)`).
    pub fn apply(&self, data: &mut [f32], inverse: bool) {
        let signs = self.signs.data();
        crate::kernels::pool::for_each_chunk(data, self.width(), |_, row| {
            if !inverse {
                row.iter_mut().zip(signs.iter()).for_each(|(x, s)| *x *= s);
            }
            row.chunks_mut(self.block).for_each(fwht);
            if inverse {
                row.iter_mut().zip(signs.iter()).for_each(|(x, s)| *x *= s);
            }
        });
    }

    /// Differentiable rotation of the last dimension of `x`.
    pub fn rotate(&self, x: &Tensor, inverse: bool) -> Tensor {
        assert_eq!(x.size(-1), self.width(), "rotation of {} values for inputs of {}", self.width(), x.size(-1));
        let mut out = x.to_vec();
        self.apply(&mut out, inverse);
        Tensor::from_op(out, x.shape().clone(), RotationBackward { rotation: self.clone(), inverse }, vec![x.clone()])
    }
}

struct RotationBackward {
    rotation: Rotation,
    inverse: bool,
}

impl Backward for RotationBackward {
    fn name(&self) -> &'static str {
        "HadamardRotationBackward"
    }

    fn backward(&self, _ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let mut g = grad.to_vec();
        self.rotation.apply(&mut g, !self.inverse);
        vec![Some(g)]
    }
}

/// A projection whose weights expect rotated inputs.
pub struct RotatedProjection {
    rotation: Rotation,
    inner: Box<dyn Projection>,
}

impl RotatedProjection {
    pub fn new(rotation: Rotation, inner: Box<dyn Projection>) -> Self {
        assert_eq!(rotation.width(), inner.in_features(), "rotation width must match the projection input");
        Self { rotation, inner }
    }
}

impl Module for RotatedProjection {
    /// The signs next to the wrapped projection's own weights (`<path>.signs`
    /// beside `<path>.weight`).
    fn own_params(&self) -> Vec<Param> {
        let mut params = vec![Param::dense(SIGNS, &self.rotation.signs)];
        params.extend(self.inner.own_params());
        params
    }

    fn own_buffers(&self) -> Vec<(String, super::Buffer)> {
        self.inner.own_buffers()
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        self.inner.children()
    }

    fn on_mode_change(&self, training: bool) {
        self.inner.on_mode_change(training)
    }

    /// The walk reaches the wrapped projection only through this hook:
    /// its children are those of the wrapped projection.
    fn on_adapter_switch(&self, enabled: bool) {
        self.inner.on_adapter_switch(enabled)
    }
}

impl Forward for RotatedProjection {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.inner.forward(&self.rotation.rotate(x, false))
    }
}

impl Projection for RotatedProjection {
    fn in_features(&self) -> usize {
        self.inner.in_features()
    }

    fn out_features(&self) -> usize {
        self.inner.out_features()
    }

    fn rotation(&self) -> Option<(&Rotation, &dyn Projection)> {
        Some((&self.rotation, self.inner.as_ref()))
    }

    fn packed_int8(&self) -> Option<(&Arc<PackedTernary>, ActQuant)> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotated_projection_exposes_the_wrapped_parameters() {
        let rotation = Rotation::new(4, Tensor::from_vec(vec![1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0], [8])).unwrap();
        let p = RotatedProjection::new(rotation, Box::new(crate::nn::Linear::new(8, 4, true)));
        let mut names = p.parameter_names();
        names.sort();
        assert_eq!(names, ["bias", "signs", "weight"]);
    }

    #[test]
    fn rotation_is_orthonormal_and_inverts() {
        let signs = Tensor::from_vec((0..8).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect(), [8]);
        let r = Rotation::new(4, signs).unwrap();
        let x: Vec<f32> = (0..16).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut y = x.clone();
        r.apply(&mut y, false);
        let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>();
        assert!((norm(&x) - norm(&y)).abs() < 1e-4);
        r.apply(&mut y, true);
        assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-5));
        // H of a basis vector is a constant row ±1/2.
        let mut e = vec![0.0; 4];
        e[0] = 1.0;
        fwht(&mut e);
        assert_eq!(e, vec![0.5; 4]);
        assert!(Rotation::new(3, Tensor::ones([6])).is_err());
    }
}
