//! RMSNorm.

use rayon::prelude::*;

use super::rows_of;
use crate::kernels::vector::add_assign;
use crate::tensor::{Backward, Ctx, Tensor};

struct RmsNormBackward {
    inv_rms: Vec<f32>,
}

impl Backward for RmsNormBackward {
    fn name(&self) -> &'static str {
        "RmsNormBackward"
    }

    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let x = ctx.input(0).data();
        let w = ctx.input(1).data();
        let h = w.len();
        let dx = ctx.grad_for(0, || {
            let mut dx = vec![0.0; x.len()];
            dx.par_chunks_mut(h).enumerate().for_each(|(r, dxr)| {
                let (xr, gr, inv) = (&x[r * h..(r + 1) * h], &grad[r * h..(r + 1) * h], self.inv_rms[r]);
                let dot: f32 = (0..h).map(|i| gr[i] * w[i] * xr[i] * inv).sum::<f32>() / h as f32;
                for i in 0..h {
                    dxr[i] = inv * (gr[i] * w[i] - xr[i] * inv * dot);
                }
            });
            dx
        });
        let dw = ctx.grad_for(1, || {
            x.par_chunks(h)
                .zip(grad.par_chunks(h))
                .zip(self.inv_rms.par_iter())
                .fold(
                    || vec![0.0; h],
                    |mut acc, ((xr, gr), &inv)| {
                        for i in 0..h {
                            acc[i] += gr[i] * xr[i] * inv;
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![0.0; h],
                    |mut a, b| {
                        add_assign(&mut a, &b);
                        a
                    },
                )
        });
        vec![dx, dw]
    }
}

/// `y = x / sqrt(mean(x²) + eps) · w` over the last dimension.
pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f32) -> Tensor {
    let (rows, h) = rows_of(x);
    assert_eq!(weight.numel(), h, "rms_norm: weight size");
    let mut out = crate::kernels::buffers::output(x.numel());
    let mut inv_rms = vec![0.0; rows];
    {
        let (xd, wd) = (x.data(), weight.data());
        crate::kernels::pool::for_each_chunk_pair(&mut out, h, &mut inv_rms, 1, |r, o, inv| {
            let xr = &xd[r * h..(r + 1) * h];
            inv[0] = 1.0 / (xr.iter().map(|v| v * v).sum::<f32>() / h as f32 + eps).sqrt();
            for i in 0..h {
                o[i] = xr[i] * inv[0] * wd[i];
            }
        });
    }
    Tensor::from_op(out, x.shape().clone(), RmsNormBackward { inv_rms }, vec![x.clone(), weight.clone()])
}
