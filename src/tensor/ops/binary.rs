//! Element-wise binary operations with broadcasting.

use crate::kernels::par::par_zip_map;
use crate::tensor::{Backward, BroadcastMap, Ctx, Tensor};

#[derive(Clone, Copy, Debug)]
pub(crate) enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Maximum,
    Minimum,
}

impl Binary {
    #[inline]
    fn forward(self, a: f32, b: f32) -> f32 {
        match self {
            Self::Add => a + b,
            Self::Sub => a - b,
            Self::Mul => a * b,
            Self::Div => a / b,
            Self::Maximum => a.max(b),
            Self::Minimum => a.min(b),
        }
    }

    /// `(∂/∂a, ∂/∂b)` at `(a, b)`.
    #[inline]
    fn partials(self, a: f32, b: f32) -> (f32, f32) {
        match self {
            Self::Add => (1.0, 1.0),
            Self::Sub => (1.0, -1.0),
            Self::Mul => (b, a),
            Self::Div => (1.0 / b, -a / (b * b)),
            Self::Maximum => {
                if a >= b {
                    (1.0, 0.0)
                } else {
                    (0.0, 1.0)
                }
            }
            Self::Minimum => {
                if a <= b {
                    (1.0, 0.0)
                } else {
                    (0.0, 1.0)
                }
            }
        }
    }
}

struct BinaryBackward {
    op: Binary,
    map_a: BroadcastMap,
    map_b: BroadcastMap,
}

impl Backward for BinaryBackward {
    fn name(&self) -> &'static str {
        "BinaryBackward"
    }

    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let (a, b) = (ctx.input(0).data(), ctx.input(1).data());
        let pairs = |i: usize| self.op.partials(a[self.map_a.at(i)], b[self.map_b.at(i)]);
        let side = |which: usize, map: &BroadcastMap, numel: usize| {
            let full: Vec<f32> = (0..grad.len())
                .map(|i| {
                    let (da, db) = pairs(i);
                    grad[i] * if which == 0 { da } else { db }
                })
                .collect();
            map.reduce(&full, numel)
        };
        vec![ctx.grad_for(0, || side(0, &self.map_a, a.len())), ctx.grad_for(1, || side(1, &self.map_b, b.len()))]
    }
}

impl Tensor {
    pub(crate) fn binary(&self, other: &Tensor, op: Binary) -> Tensor {
        let shape = self.shape().broadcast(other.shape()).unwrap_or_else(|e| panic!("{e}"));
        let map_a = BroadcastMap::new(&shape, self.shape());
        let map_b = BroadcastMap::new(&shape, other.shape());
        let data = {
            let (a, b) = (self.data(), other.data());
            match (&map_a, &map_b) {
                (BroadcastMap::Same, BroadcastMap::Same) => par_zip_map(&a, &b, |x, y| op.forward(x, y)),
                _ => (0..shape.numel()).map(|i| op.forward(a[map_a.at(i)], b[map_b.at(i)])).collect(),
            }
        };
        Tensor::from_op(data, shape, BinaryBackward { op, map_a, map_b }, vec![self.clone(), other.clone()])
    }

    pub fn add(&self, other: &Tensor) -> Tensor {
        self.binary(other, Binary::Add)
    }

    pub fn sub(&self, other: &Tensor) -> Tensor {
        self.binary(other, Binary::Sub)
    }

    pub fn mul(&self, other: &Tensor) -> Tensor {
        self.binary(other, Binary::Mul)
    }

    pub fn div(&self, other: &Tensor) -> Tensor {
        self.binary(other, Binary::Div)
    }

    pub fn maximum(&self, other: &Tensor) -> Tensor {
        self.binary(other, Binary::Maximum)
    }

    pub fn minimum(&self, other: &Tensor) -> Tensor {
        self.binary(other, Binary::Minimum)
    }
}
