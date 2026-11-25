//! Differentiable tensor operations.

use rayon::prelude::*;

use super::autograd::{Backward, Ctx};
use super::{BroadcastMap, Shape, Tensor};
use crate::kernels::gemm;

/// Element count above which element-wise loops run in parallel.
pub(crate) const PAR_ELEMS: usize = 1 << 15;

pub(crate) fn par_map(src: &[f32], f: impl Fn(f32) -> f32 + Sync) -> Vec<f32> {
    if src.len() >= PAR_ELEMS {
        src.par_iter().map(|&x| f(x)).collect()
    } else {
        src.iter().map(|&x| f(x)).collect()
    }
}

pub(crate) fn par_zip_map(a: &[f32], b: &[f32], f: impl Fn(f32, f32) -> f32 + Sync) -> Vec<f32> {
    if a.len() >= PAR_ELEMS {
        a.par_iter().zip(b.par_iter()).map(|(&x, &y)| f(x, y)).collect()
    } else {
        a.iter().zip(b).map(|(&x, &y)| f(x, y)).collect()
    }
}

// ── element-wise unary ─────────────────────────────────────────────────────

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
            Self::Gelu => 0.5 * x * (1.0 + (GELU_C * (x + 0.044715 * x * x * x)).tanh()),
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
                let inner = GELU_C * (x + 0.044715 * x * x * x);
                let t = inner.tanh();
                0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_C * (1.0 + 3.0 * 0.044715 * x * x)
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

// ── element-wise binary with broadcasting ─────────────────────────────────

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

// ── reductions ─────────────────────────────────────────────────────────────

struct SumAllBackward;

impl Backward for SumAllBackward {
    fn name(&self) -> &'static str {
        "SumAllBackward"
    }

    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        vec![Some(vec![grad[0]; ctx.input(0).numel()])]
    }
}

struct SumDimBackward {
    outer: usize,
    size: usize,
    inner: usize,
}

impl Backward for SumDimBackward {
    fn name(&self) -> &'static str {
        "SumDimBackward"
    }

    fn backward(&self, _ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let (o, d, n) = (self.outer, self.size, self.inner);
        let mut out = vec![0.0; o * d * n];
        for oi in 0..o {
            let g = &grad[oi * n..(oi + 1) * n];
            for di in 0..d {
                out[(oi * d + di) * n..(oi * d + di + 1) * n].copy_from_slice(g);
            }
        }
        vec![Some(out)]
    }
}

/// Routes the gradient of a `max` reduction to the arg-max positions.
struct GatherBackward {
    indices: Vec<usize>,
}

impl Backward for GatherBackward {
    fn name(&self) -> &'static str {
        "GatherBackward"
    }

    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let mut out = vec![0.0; ctx.input(0).numel()];
        for (&i, &g) in self.indices.iter().zip(grad) {
            out[i] += g;
        }
        vec![Some(out)]
    }
}

// ── views and layout ───────────────────────────────────────────────────────

struct ReshapeBackward;

impl Backward for ReshapeBackward {
    fn name(&self) -> &'static str {
        "ReshapeBackward"
    }

    fn backward(&self, _ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        vec![Some(grad.to_vec())]
    }
}

struct PermuteBackward {
    out_shape: Shape,
    inverse: Vec<usize>,
}

impl Backward for PermuteBackward {
    fn name(&self) -> &'static str {
        "PermuteBackward"
    }

    fn backward(&self, _ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        vec![Some(permute_data(grad, &self.out_shape, &self.inverse).0)]
    }
}

/// Copy `data` (shape `shape`) into the axis order `perm`.
pub(crate) fn permute_data(data: &[f32], shape: &Shape, perm: &[usize]) -> (Vec<f32>, Shape) {
    let dims = shape.dims();
    let out_dims: Vec<usize> = perm.iter().map(|&p| dims[p]).collect();
    let in_strides = shape.strides();
    let src_strides: Vec<usize> = perm.iter().map(|&p| in_strides[p]).collect();
    let n = data.len();
    let nd = out_dims.len();
    let mut out = Vec::with_capacity(n);
    if nd == 0 || n == 0 {
        return (data.to_vec(), Shape::new(out_dims));
    }
    // The last output axis is iterated in a tight inner loop.
    let last = out_dims[nd - 1];
    let last_stride = src_strides[nd - 1];
    let mut counter = vec![0usize; nd - 1];
    let mut base = 0usize;
    for _ in 0..n / last {
        out.extend((0..last).map(|j| data[base + j * last_stride]));
        for d in (0..nd - 1).rev() {
            counter[d] += 1;
            base += src_strides[d];
            if counter[d] < out_dims[d] {
                break;
            }
            base -= src_strides[d] * out_dims[d];
            counter[d] = 0;
        }
    }
    (out, Shape::new(out_dims))
}

struct NarrowBackward {
    outer: usize,
    size: usize,
    inner: usize,
    start: usize,
    len: usize,
}

impl Backward for NarrowBackward {
    fn name(&self) -> &'static str {
        "NarrowBackward"
    }

    fn backward(&self, _ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let mut out = vec![0.0; self.outer * self.size * self.inner];
        let block = self.len * self.inner;
        for o in 0..self.outer {
            let dst = (o * self.size + self.start) * self.inner;
            out[dst..dst + block].copy_from_slice(&grad[o * block..(o + 1) * block]);
        }
        vec![Some(out)]
    }
}

struct CatBackward {
    outer: usize,
    inner: usize,
    sizes: Vec<usize>,
}

impl Backward for CatBackward {
    fn name(&self) -> &'static str {
        "CatBackward"
    }

    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let total: usize = self.sizes.iter().sum();
        let mut offset = 0;
        self.sizes
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let start = offset;
                offset += s;
                ctx.grad_for(i, || {
                    let mut out = Vec::with_capacity(self.outer * s * self.inner);
                    for o in 0..self.outer {
                        let src = (o * total + start) * self.inner;
                        out.extend_from_slice(&grad[src..src + s * self.inner]);
                    }
                    out
                })
            })
            .collect()
    }
}

// ── softmax ────────────────────────────────────────────────────────────────

struct SoftmaxBackward {
    out: Vec<f32>,
    width: usize,
    log: bool,
}

impl Backward for SoftmaxBackward {
    fn name(&self) -> &'static str {
        if self.log {
            "LogSoftmaxBackward"
        } else {
            "SoftmaxBackward"
        }
    }

    fn backward(&self, _ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let w = self.width;
        let mut dx = vec![0.0; grad.len()];
        dx.par_chunks_mut(w).zip(grad.par_chunks(w)).zip(self.out.par_chunks(w)).for_each(|((dx, g), y)| {
            if self.log {
                let sum: f32 = g.iter().sum();
                for i in 0..w {
                    dx[i] = g[i] - y[i].exp() * sum;
                }
            } else {
                let dot: f32 = g.iter().zip(y).map(|(a, b)| a * b).sum();
                for i in 0..w {
                    dx[i] = y[i] * (g[i] - dot);
                }
            }
        });
        vec![Some(dx)]
    }
}

pub(crate) fn softmax_rows(x: &[f32], width: usize, log: bool) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    out.par_chunks_mut(width).zip(x.par_chunks(width)).for_each(|(o, x)| softmax_row(x, o, log));
    out
}

#[inline]
pub(crate) fn softmax_row(x: &[f32], out: &mut [f32], log: bool) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for (o, &v) in out.iter_mut().zip(x) {
        *o = (v - max).exp();
        sum += *o;
    }
    if log {
        let lse = max + sum.ln();
        out.iter_mut().zip(x).for_each(|(o, &v)| *o = v - lse);
    } else {
        let inv = 1.0 / sum;
        out.iter_mut().for_each(|o| *o *= inv);
    }
}

// ── matmul ─────────────────────────────────────────────────────────────────

struct MatmulBackward {
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    b_shared: bool,
}

impl Backward for MatmulBackward {
    fn name(&self) -> &'static str {
        "MatmulBackward"
    }

    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let (a, b) = (ctx.input(0).data(), ctx.input(1).data());
        let (bt, m, k, n) = (self.batch, self.m, self.k, self.n);
        let da = ctx.grad_for(0, || {
            let mut da = vec![0.0; bt * m * k];
            for i in 0..bt {
                let bo = if self.b_shared { 0 } else { i * k * n };
                gemm::matmul_nt(&grad[i * m * n..(i + 1) * m * n], &b[bo..bo + k * n], &mut da[i * m * k..(i + 1) * m * k], m, n, k, false);
            }
            da
        });
        let db = ctx.grad_for(1, || {
            if self.b_shared {
                let mut db = vec![0.0; k * n];
                gemm::matmul_tn(&a, grad, &mut db, k, bt * m, n, false);
                db
            } else {
                let mut db = vec![0.0; bt * k * n];
                for i in 0..bt {
                    gemm::matmul_tn(
                        &a[i * m * k..(i + 1) * m * k],
                        &grad[i * m * n..(i + 1) * m * n],
                        &mut db[i * k * n..(i + 1) * k * n],
                        k,
                        m,
                        n,
                        false,
                    );
                }
                db
            }
        });
        vec![da, db]
    }
}

// ── public API ─────────────────────────────────────────────────────────────

impl Tensor {
    pub(crate) fn unary(&self, op: Unary) -> Tensor {
        let data = par_map(&self.data(), |x| op.forward(x));
        Tensor::from_op(data, self.shape().clone(), UnaryBackward(op), vec![self.clone()])
    }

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

    /// Sum of all elements (scalar).
    pub fn sum(&self) -> Tensor {
        let s: f32 = self.data().par_iter().sum();
        Tensor::from_op(vec![s], (), SumAllBackward, vec![self.clone()])
    }

    /// Mean of all elements (scalar).
    pub fn mean(&self) -> Tensor {
        self.sum().mul_scalar(1.0 / self.numel().max(1) as f32)
    }

    /// Sum over one dimension.
    pub fn sum_dim(&self, dim: isize, keepdim: bool) -> Tensor {
        let d = self.shape().normalize(dim);
        let (outer, size, inner) = self.shape().split_at_dim(d);
        let x = self.data();
        let mut out = vec![0.0; outer * inner];
        for o in 0..outer {
            let dst = &mut out[o * inner..(o + 1) * inner];
            for s in 0..size {
                let src = &x[(o * size + s) * inner..(o * size + s + 1) * inner];
                dst.iter_mut().zip(src).for_each(|(a, b)| *a += b);
            }
        }
        drop(x);
        Tensor::from_op(out, self.shape().reduced(d, keepdim), SumDimBackward { outer, size, inner }, vec![self.clone()])
    }

    /// Mean over one dimension.
    pub fn mean_dim(&self, dim: isize, keepdim: bool) -> Tensor {
        let n = self.size(dim);
        self.sum_dim(dim, keepdim).mul_scalar(1.0 / n as f32)
    }

    /// Variance over one dimension (biased).
    pub fn var_dim(&self, dim: isize, keepdim: bool) -> Tensor {
        let mean = self.mean_dim(dim, true);
        self.sub(&mean).square().mean_dim(dim, keepdim)
    }

    fn arg_reduce(&self, dim: isize, better: impl Fn(f32, f32) -> bool) -> (Vec<usize>, Shape, usize) {
        let d = self.shape().normalize(dim);
        let (outer, size, inner) = self.shape().split_at_dim(d);
        let x = self.data();
        let mut idx = Vec::with_capacity(outer * inner);
        for o in 0..outer {
            for i in 0..inner {
                let mut best = (o * size) * inner + i;
                for s in 1..size {
                    let j = (o * size + s) * inner + i;
                    if better(x[j], x[best]) {
                        best = j;
                    }
                }
                idx.push(best);
            }
        }
        (idx, self.shape().reduced(d, false), inner * size)
    }

    /// Maximum over one dimension (differentiable w.r.t. the selected elements).
    pub fn max_dim(&self, dim: isize, keepdim: bool) -> Tensor {
        let (idx, _, _) = self.arg_reduce(dim, |a, b| a > b);
        let d = self.shape().normalize(dim);
        let vals = {
            let x = self.data();
            idx.iter().map(|&i| x[i]).collect()
        };
        Tensor::from_op(vals, self.shape().reduced(d, keepdim), GatherBackward { indices: idx }, vec![self.clone()])
    }

    /// Index of the maximum along `dim` (not differentiable).
    pub fn argmax(&self, dim: isize) -> Vec<usize> {
        let d = self.shape().normalize(dim);
        let (_, size, inner) = self.shape().split_at_dim(d);
        let (idx, _, _) = self.arg_reduce(dim, |a, b| a > b);
        idx.into_iter().map(|flat| (flat / inner) % size).collect()
    }

    /// Same data, new shape (shares storage).
    pub fn reshape(&self, shape: impl Into<Shape>) -> Tensor {
        let shape = shape.into();
        assert_eq!(shape.numel(), self.numel(), "cannot reshape {} into {shape}", self.shape());
        self.view_op(shape, ReshapeBackward)
    }

    /// Flatten to 1-D.
    pub fn flatten(&self) -> Tensor {
        self.reshape(self.numel())
    }

    /// Insert a singleton dimension at `dim`.
    pub fn unsqueeze(&self, dim: isize) -> Tensor {
        let n = self.ndim() as isize + 1;
        let d = if dim < 0 { dim + n } else { dim } as usize;
        let mut dims = self.dims().to_vec();
        dims.insert(d, 1);
        self.reshape(dims)
    }

    /// Remove a singleton dimension.
    pub fn squeeze(&self, dim: isize) -> Tensor {
        let d = self.shape().normalize(dim);
        assert_eq!(self.dims()[d], 1, "squeeze of non-singleton dimension");
        let mut dims = self.dims().to_vec();
        dims.remove(d);
        self.reshape(dims)
    }

    /// Reorder axes.
    pub fn permute(&self, perm: &[usize]) -> Tensor {
        assert_eq!(perm.len(), self.ndim(), "permutation rank mismatch");
        let mut inverse = vec![0; perm.len()];
        for (i, &p) in perm.iter().enumerate() {
            inverse[p] = i;
        }
        let (data, shape) = permute_data(&self.data(), self.shape(), perm);
        let op = PermuteBackward { out_shape: shape.clone(), inverse };
        Tensor::from_op(data, shape, op, vec![self.clone()])
    }

    /// Swap two axes.
    pub fn transpose(&self, d0: isize, d1: isize) -> Tensor {
        let (a, b) = (self.shape().normalize(d0), self.shape().normalize(d1));
        let mut perm: Vec<usize> = (0..self.ndim()).collect();
        perm.swap(a, b);
        self.permute(&perm)
    }

    /// Matrix transpose of a 2-D tensor.
    pub fn t(&self) -> Tensor {
        assert_eq!(self.ndim(), 2, "t() expects a 2-D tensor");
        self.transpose(0, 1)
    }

    /// Slice `len` elements starting at `start` along `dim`.
    pub fn narrow(&self, dim: isize, start: usize, len: usize) -> Tensor {
        let d = self.shape().normalize(dim);
        let (outer, size, inner) = self.shape().split_at_dim(d);
        assert!(start + len <= size, "narrow out of range");
        let x = self.data();
        let mut out = Vec::with_capacity(outer * len * inner);
        for o in 0..outer {
            let src = (o * size + start) * inner;
            out.extend_from_slice(&x[src..src + len * inner]);
        }
        drop(x);
        let mut dims = self.dims().to_vec();
        dims[d] = len;
        Tensor::from_op(out, dims, NarrowBackward { outer, size, inner, start, len }, vec![self.clone()])
    }

    /// Split into chunks of `size` along `dim` (last chunk may be smaller).
    pub fn split(&self, size: usize, dim: isize) -> Vec<Tensor> {
        let total = self.size(dim);
        (0..total).step_by(size).map(|s| self.narrow(dim, s, size.min(total - s))).collect()
    }

    /// Concatenate tensors along `dim`.
    pub fn cat(tensors: &[Tensor], dim: isize) -> Tensor {
        assert!(!tensors.is_empty(), "cat of an empty list");
        let first = tensors[0].shape();
        let d = first.normalize(dim);
        let (outer, _, inner) = first.split_at_dim(d);
        for t in tensors {
            let ok = t.ndim() == first.ndim() && t.dims().iter().zip(first.dims()).enumerate().all(|(i, (a, b))| i == d || a == b);
            assert!(ok, "cat shape mismatch: {} vs {}", t.shape(), first);
        }
        let sizes: Vec<usize> = tensors.iter().map(|t| t.dims()[d]).collect();
        let guards: Vec<_> = tensors.iter().map(|t| t.data()).collect();
        let mut out = Vec::with_capacity(outer * sizes.iter().sum::<usize>() * inner);
        for o in 0..outer {
            for (g, &s) in guards.iter().zip(&sizes) {
                out.extend_from_slice(&g[o * s * inner..(o + 1) * s * inner]);
            }
        }
        drop(guards);
        let mut dims = first.dims().to_vec();
        dims[d] = sizes.iter().sum();
        Tensor::from_op(out, dims, CatBackward { outer, inner, sizes }, tensors.to_vec())
    }

    /// Stack equally shaped tensors along a new leading dimension.
    pub fn stack(tensors: &[Tensor]) -> Tensor {
        let parts: Vec<Tensor> = tensors.iter().map(|t| t.unsqueeze(0)).collect();
        Tensor::cat(&parts, 0)
    }

    fn softmax_impl(&self, dim: isize, log: bool) -> Tensor {
        let d = self.shape().normalize(dim);
        if d + 1 != self.ndim() {
            let last = self.ndim() as isize - 1;
            return self.transpose(d as isize, last).softmax_impl(-1, log).transpose(d as isize, last);
        }
        let width = self.shape().last();
        let out = softmax_rows(&self.data(), width, log);
        let op = SoftmaxBackward { out: out.clone(), width, log };
        Tensor::from_op(out, self.shape().clone(), op, vec![self.clone()])
    }

    pub fn softmax(&self, dim: isize) -> Tensor {
        self.softmax_impl(dim, false)
    }

    pub fn log_softmax(&self, dim: isize) -> Tensor {
        self.softmax_impl(dim, true)
    }

    /// Batched matrix product: `[..., m, k] @ [..., k, n]` or `[..., m, k] @ [k, n]`.
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        assert!(self.ndim() >= 2 && other.ndim() >= 2, "matmul needs tensors of rank >= 2");
        let (ad, bd) = (self.dims(), other.dims());
        let (m, k) = (ad[ad.len() - 2], ad[ad.len() - 1]);
        let (k2, n) = (bd[bd.len() - 2], bd[bd.len() - 1]);
        assert_eq!(k, k2, "matmul inner dimensions differ: {} @ {}", self.shape(), other.shape());
        let a_batch = &ad[..ad.len() - 2];
        let b_shared = other.ndim() == 2;
        assert!(b_shared || a_batch == &bd[..bd.len() - 2], "matmul batch dimensions differ");
        let batch: usize = a_batch.iter().product();
        let mut out = vec![0.0; batch * m * n];
        {
            let (a, b) = (self.data(), other.data());
            if b_shared {
                gemm::matmul_nn(&a, &b, &mut out, batch * m, k, n, false);
            } else {
                for i in 0..batch {
                    gemm::matmul_nn(
                        &a[i * m * k..(i + 1) * m * k],
                        &b[i * k * n..(i + 1) * k * n],
                        &mut out[i * m * n..(i + 1) * m * n],
                        m,
                        k,
                        n,
                        false,
                    );
                }
            }
        }
        let mut dims = a_batch.to_vec();
        dims.extend([m, n]);
        let op = MatmulBackward { batch, m, k, n, b_shared };
        Tensor::from_op(out, dims, op, vec![self.clone(), other.clone()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::gradcheck;

    fn param(shape: &[usize], seed: u64) -> Tensor {
        crate::rng::manual_seed(seed);
        Tensor::randn(shape).requires_grad_()
    }

    #[test]
    fn broadcasting_add_mul_grad() {
        let a = param(&[2, 3], 1);
        let b = param(&[3], 2);
        gradcheck(|x| x[0].mul(&x[1]).add(&x[1]).sum(), &[a, b], 1e-2, 1e-2).unwrap();
    }

    #[test]
    fn general_broadcast_div_grad() {
        let a = param(&[2, 3], 3);
        let b = Tensor::uniform([2, 1], 1.0, 2.0).requires_grad_();
        gradcheck(|x| x[0].div(&x[1]).sum(), &[a, b], 1e-2, 1e-2).unwrap();
    }

    #[test]
    fn unary_grads() {
        let x = Tensor::uniform([7], 0.5, 2.0).requires_grad_();
        gradcheck(
            |x| {
                let v = &x[0];
                v.exp().add(&v.log()).add(&v.sqrt()).add(&v.tanh()).add(&v.silu()).add(&v.gelu()).add(&v.sigmoid()).add(&v.powf(1.5)).sum()
            },
            &[x],
            1e-3,
            2e-2,
        )
        .unwrap();
    }

    #[test]
    fn reductions_and_layout_grads() {
        let x = param(&[2, 3, 4], 4);
        gradcheck(|x| x[0].sum_dim(1, false).square().sum(), std::slice::from_ref(&x), 1e-2, 1e-2).unwrap();
        gradcheck(|x| x[0].permute(&[2, 0, 1]).narrow(0, 1, 2).square().sum(), std::slice::from_ref(&x), 1e-2, 1e-2).unwrap();
        gradcheck(|x| x[0].max_dim(-1, false).sum(), std::slice::from_ref(&x), 1e-3, 1e-2).unwrap();
        gradcheck(|x| Tensor::cat(&[x[0].clone(), x[0].square()], 1).sum(), &[x], 1e-2, 1e-2).unwrap();
    }

    #[test]
    fn softmax_grads_any_dim() {
        let x = param(&[2, 3, 4], 5);
        let w = Tensor::randn([2, 3, 4]);
        gradcheck(|x| x[0].softmax(1).mul(&w).sum(), std::slice::from_ref(&x), 1e-2, 1e-2).unwrap();
        gradcheck(|x| x[0].log_softmax(-1).mul(&w).sum(), &[x], 1e-2, 1e-2).unwrap();
    }

    #[test]
    fn matmul_values_and_grads() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]);
        let b = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], [3, 2]);
        assert_eq!(a.matmul(&b).to_vec(), vec![4.0, 5.0, 10.0, 11.0]);
        let a = param(&[2, 3, 4], 6);
        let b = param(&[4, 5], 7);
        let c = param(&[2, 4, 5], 8);
        gradcheck(|x| x[0].matmul(&x[1]).square().sum(), &[a.clone(), b], 1e-2, 2e-2).unwrap();
        gradcheck(|x| x[0].matmul(&x[1]).square().sum(), &[a, c], 1e-2, 2e-2).unwrap();
    }

    #[test]
    fn reshape_shares_storage_and_argmax() {
        let x = Tensor::from_vec(vec![1.0, 5.0, 3.0, 9.0, 2.0, 4.0], [2, 3]);
        assert_eq!(x.argmax(-1), vec![1, 0]);
        assert_eq!(x.argmax(0), vec![1, 0, 1]);
        let y = x.reshape([3, 2]);
        x.data_mut()[0] = 7.0;
        assert_eq!(y.data()[0], 7.0);
        assert_eq!(x.t().dims(), &[3, 2]);
        assert_eq!(x.t().to_vec(), vec![7.0, 9.0, 5.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn no_grad_disables_graph() {
        let x = param(&[3], 9);
        let y = crate::tensor::no_grad(|| x.square());
        assert!(!y.requires_grad());
        let z = x.square();
        assert_eq!(z.grad_fn_name(), Some("UnaryBackward"));
    }
}
