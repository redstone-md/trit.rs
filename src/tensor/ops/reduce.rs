//! Reductions: sums, means, variances and arg-max.

use crate::kernels::par::par_sum_by;
use crate::kernels::vector::{scatter_add, sum_rows_into};
use crate::tensor::{Backward, Ctx, DimSplit, Tensor};

struct SumAllBackward;

impl Backward for SumAllBackward {
    fn name(&self) -> &'static str {
        "SumAllBackward"
    }

    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        vec![Some(vec![grad[0]; ctx.input(0).numel()])]
    }
}

struct SumDimBackward(DimSplit);

impl Backward for SumDimBackward {
    fn name(&self) -> &'static str {
        "SumDimBackward"
    }

    fn backward(&self, _ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let DimSplit { outer: o, size: d, inner: n } = self.0;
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
        vec![Some(scatter_add(grad, &self.indices, ctx.input(0).numel()))]
    }
}

impl Tensor {
    /// Sum of all elements (scalar).
    pub fn sum(&self) -> Tensor {
        let s = par_sum_by(&self.data(), |x| x);
        Tensor::from_op(vec![s], (), SumAllBackward, vec![self.clone()])
    }

    /// Mean of all elements (scalar).
    pub fn mean(&self) -> Tensor {
        self.sum().mul_scalar(1.0 / self.numel().max(1) as f32)
    }

    /// Sum over one dimension.
    pub fn sum_dim(&self, dim: isize, keepdim: bool) -> Tensor {
        let (d, split) = self.shape().dim_split(dim);
        let x = self.data();
        let mut out = vec![0.0; split.outer * split.inner];
        for (dst, src) in out.chunks_mut(split.inner.max(1)).zip(x.chunks(split.block().max(1))) {
            sum_rows_into(src, split.inner, dst);
        }
        drop(x);
        Tensor::from_op(out, self.shape().reduced(d, keepdim), SumDimBackward(split), vec![self.clone()])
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

    /// Flat indices of the best element of every lane along `dim`.
    fn arg_reduce(&self, dim: isize, better: impl Fn(f32, f32) -> bool) -> (Vec<usize>, usize, DimSplit) {
        let (d, sp) = self.shape().dim_split(dim);
        let x = self.data();
        let mut idx = Vec::with_capacity(sp.outer * sp.inner);
        for o in 0..sp.outer {
            for i in 0..sp.inner {
                let mut best = o * sp.block() + i;
                for s in 1..sp.size {
                    let j = o * sp.block() + s * sp.inner + i;
                    if better(x[j], x[best]) {
                        best = j;
                    }
                }
                idx.push(best);
            }
        }
        (idx, d, sp)
    }

    /// Maximum over one dimension (differentiable w.r.t. the selected elements).
    pub fn max_dim(&self, dim: isize, keepdim: bool) -> Tensor {
        let (idx, d, _) = self.arg_reduce(dim, |a, b| a > b);
        let vals = {
            let x = self.data();
            idx.iter().map(|&i| x[i]).collect()
        };
        Tensor::from_op(vals, self.shape().reduced(d, keepdim), GatherBackward { indices: idx }, vec![self.clone()])
    }

    /// Index of the maximum along `dim` (not differentiable).
    pub fn argmax(&self, dim: isize) -> Vec<usize> {
        let (idx, _, sp) = self.arg_reduce(dim, |a, b| a > b);
        idx.into_iter().map(|flat| (flat / sp.inner) % sp.size).collect()
    }
}
