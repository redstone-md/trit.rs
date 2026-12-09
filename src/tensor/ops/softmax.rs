//! Softmax and log-softmax.

use rayon::prelude::*;

use crate::kernels::softmax::{log_softmax_inplace, softmax_inplace};
use crate::kernels::vector::dot;
use crate::tensor::{Backward, Ctx, Tensor};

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
                let gy = dot(g, y);
                for i in 0..w {
                    dx[i] = y[i] * (g[i] - gy);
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
    out.copy_from_slice(x);
    if log {
        log_softmax_inplace(out);
    } else {
        softmax_inplace(out);
    }
}

impl Tensor {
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
}
