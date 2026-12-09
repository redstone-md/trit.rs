//! Element-wise unary operations.

use crate::kernels::par::{par_map, par_zip_map};
use crate::tensor::{Backward, Ctx, Tensor};

#[derive(Clone, Copy, Debug)]
pub(crate) enum Unary {
    Neg,
    Exp,
    Log,
    Sqrt,
    Rsqrt,
    Abs,
    Tanh,
    Sigmoid,
    Relu,
    Silu,
    Gelu,
    Sin,
    Cos,
    Square,
    Powf(f32),
    AddScalar(f32),
    MulScalar(f32),
    Clamp(f32, f32),
}

const GELU_C: f32 = 0.797_884_6; // sqrt(2/pi)
const GELU_A: f32 = 0.044_715;

/// `sqrt(2/pi) · (x + a·x³)`, the argument of tanh in the GELU approximation.
#[inline]
fn gelu_inner(x: f32) -> f32 {
    GELU_C * (x + GELU_A * x * x * x)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Unary {
    #[inline]
    fn forward(self, x: f32) -> f32 {
        match self {
            Self::Neg => -x,
            Self::Exp => x.exp(),
            Self::Log => x.ln(),
            Self::Sqrt => x.sqrt(),
            Self::Rsqrt => 1.0 / x.sqrt(),
            Self::Abs => x.abs(),
            Self::Tanh => x.tanh(),
            Self::Sigmoid => sigmoid(x),
            Self::Relu => x.max(0.0),
            Self::Silu => x * sigmoid(x),
            Self::Gelu => 0.5 * x * (1.0 + gelu_inner(x).tanh()),
            Self::Sin => x.sin(),
            Self::Cos => x.cos(),
            Self::Square => x * x,
            Self::Powf(p) => x.powf(p),
            Self::AddScalar(c) => x + c,
            Self::MulScalar(c) => x * c,
            Self::Clamp(lo, hi) => x.clamp(lo, hi),
        }
    }

    /// `d forward / dx` evaluated at `x`.
    #[inline]
    fn derivative(self, x: f32) -> f32 {
        match self {
            Self::Neg => -1.0,
            Self::Exp => x.exp(),
            Self::Log => 1.0 / x,
            Self::Sqrt => 0.5 / x.sqrt(),
            Self::Rsqrt => -0.5 / (x * x.sqrt()),
            Self::Abs => {
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }
            Self::Tanh => 1.0 - x.tanh().powi(2),
            Self::Sigmoid => {
                let s = sigmoid(x);
                s * (1.0 - s)
            }
            Self::Relu => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Silu => {
                let s = sigmoid(x);
                s * (1.0 + x * (1.0 - s))
            }
            Self::Gelu => {
                let t = gelu_inner(x).tanh();
                0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_C * (1.0 + 3.0 * GELU_A * x * x)
            }
            Self::Sin => x.cos(),
            Self::Cos => -x.sin(),
            Self::Square => 2.0 * x,
            Self::Powf(p) => p * x.powf(p - 1.0),
            Self::AddScalar(_) => 1.0,
            Self::MulScalar(c) => c,
            Self::Clamp(lo, hi) => {
                if x >= lo && x <= hi {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }
}

struct UnaryBackward(Unary);

impl Backward for UnaryBackward {
    fn name(&self) -> &'static str {
        "UnaryBackward"
    }

    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let op = self.0;
        let x = ctx.input(0).data();
        vec![Some(par_zip_map(&x, grad, |x, g| g * op.derivative(x)))]
    }
}

impl Tensor {
    pub(crate) fn unary(&self, op: Unary) -> Tensor {
        let data = par_map(&self.data(), |x| op.forward(x));
        Tensor::from_op(data, self.shape().clone(), UnaryBackward(op), vec![self.clone()])
    }

    pub fn neg(&self) -> Tensor {
        self.unary(Unary::Neg)
    }

    pub fn exp(&self) -> Tensor {
        self.unary(Unary::Exp)
    }

    pub fn log(&self) -> Tensor {
        self.unary(Unary::Log)
    }

    pub fn sqrt(&self) -> Tensor {
        self.unary(Unary::Sqrt)
    }

    pub fn rsqrt(&self) -> Tensor {
        self.unary(Unary::Rsqrt)
    }

    pub fn abs(&self) -> Tensor {
        self.unary(Unary::Abs)
    }

    pub fn tanh(&self) -> Tensor {
        self.unary(Unary::Tanh)
    }

    pub fn sigmoid(&self) -> Tensor {
        self.unary(Unary::Sigmoid)
    }

    pub fn relu(&self) -> Tensor {
        self.unary(Unary::Relu)
    }

    pub fn silu(&self) -> Tensor {
        self.unary(Unary::Silu)
    }

    /// GELU (tanh approximation).
    pub fn gelu(&self) -> Tensor {
        self.unary(Unary::Gelu)
    }

    pub fn sin(&self) -> Tensor {
        self.unary(Unary::Sin)
    }

    pub fn cos(&self) -> Tensor {
        self.unary(Unary::Cos)
    }

    pub fn square(&self) -> Tensor {
        self.unary(Unary::Square)
    }

    pub fn powf(&self, p: f32) -> Tensor {
        self.unary(Unary::Powf(p))
    }

    pub fn add_scalar(&self, c: f32) -> Tensor {
        self.unary(Unary::AddScalar(c))
    }

    pub fn mul_scalar(&self, c: f32) -> Tensor {
        self.unary(Unary::MulScalar(c))
    }

    pub fn clamp(&self, lo: f32, hi: f32) -> Tensor {
        self.unary(Unary::Clamp(lo, hi))
    }
}
