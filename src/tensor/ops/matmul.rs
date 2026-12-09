//! Batched matrix product.

use crate::kernels::gemm;
use crate::tensor::{Backward, Ctx, Tensor};

/// A batch of equally sized matrices stored back to back; `step` is the
/// distance between items (0 when one matrix is shared by the whole batch).
#[derive(Clone, Copy)]
struct Batched<'a> {
    data: &'a [f32],
    len: usize,
    step: usize,
}

impl<'a> Batched<'a> {
    fn new(data: &'a [f32], len: usize) -> Self {
        Self { data, len, step: len }
    }

    fn shared(data: &'a [f32], len: usize) -> Self {
        Self { data, len, step: 0 }
    }

    fn item(&self, i: usize) -> &'a [f32] {
        &self.data[i * self.step..i * self.step + self.len]
    }
}

/// Apply `f(a_i, b_i, c_i)` to every matrix of a batch.
fn for_each_matrix(c: &mut [f32], c_len: usize, a: Batched<'_>, b: Batched<'_>, f: impl Fn(&[f32], &[f32], &mut [f32])) {
    if c_len == 0 {
        return; // empty output matrices: every product is a no-op
    }
    for (i, ci) in c.chunks_mut(c_len).enumerate() {
        f(a.item(i), b.item(i), ci);
    }
}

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
        let b_batch = if self.b_shared { Batched::shared(&b, k * n) } else { Batched::new(&b, k * n) };
        let da = ctx.grad_for(0, || {
            let mut da = vec![0.0; bt * m * k];
            for_each_matrix(&mut da, m * k, Batched::new(grad, m * n), b_batch, |g, bi, out| gemm::matmul_nt(g, bi, out, m, n, k, false));
            da
        });
        let db = ctx.grad_for(1, || {
            if self.b_shared {
                // dB = Σ_i A_iᵀ G_i = (stacked A)ᵀ (stacked G)
                let mut db = vec![0.0; k * n];
                gemm::matmul_tn(&a, grad, &mut db, k, bt * m, n, false);
                db
            } else {
                let mut db = vec![0.0; bt * k * n];
                for_each_matrix(&mut db, k * n, Batched::new(&a, m * k), Batched::new(grad, m * n), |ai, g, out| {
                    gemm::matmul_tn(ai, g, out, k, m, n, false)
                });
                db
            }
        });
        vec![da, db]
    }
}

impl Tensor {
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
                // A shared right operand is one GEMM over all stacked rows.
                gemm::matmul_nn(&a, &b, &mut out, batch * m, k, n, false);
            } else {
                for_each_matrix(&mut out, m * n, Batched::new(&a, m * k), Batched::new(&b, k * n), |ai, bi, ci| {
                    gemm::matmul_nn(ai, bi, ci, m, k, n, false)
                });
            }
        }
        let mut dims = a_batch.to_vec();
        dims.extend([m, n]);
        let op = MatmulBackward { batch, m, k, n, b_shared };
        Tensor::from_op(out, dims, op, vec![self.clone(), other.clone()])
    }
}
