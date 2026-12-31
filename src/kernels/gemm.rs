//! Dense `f32` matrix multiplication kernels (row-major, rayon-parallel).
//!
//! All three layouts needed by forward and backward passes are provided so
//! that no caller has to materialise transposes itself:
//!
//! * [`matmul_nn`]: `C = A · B`
//! * [`matmul_nt`]: `C = A · Bᵀ` (linear layers, `x · Wᵀ`)
//! * [`matmul_tn`]: `C = Aᵀ · B` (weight gradients)

use rayon::prelude::*;

use super::pool;
use super::vector::{axpy, dot};

/// Below this many multiply-adds the kernels stay single-threaded.
const PAR_FLOPS: usize = 1 << 16;
/// Columns per parallel task when the output has few rows.
const COL_BLOCK: usize = 64;
/// Output rows processed together so each `B` row is loaded once per tile.
const ROW_TILE: usize = 4;

/// Out-of-place transpose of a `[rows, cols]` matrix.
pub fn transpose(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    const B: usize = 32;
    let mut out = vec![0.0; rows * cols];
    for r0 in (0..rows).step_by(B) {
        for c0 in (0..cols).step_by(B) {
            for r in r0..(r0 + B).min(rows) {
                for c in c0..(c0 + B).min(cols) {
                    out[c * rows + r] = src[r * cols + c];
                }
            }
        }
    }
    out
}

/// `C[m×n] (+)= A[m×k] · B[k×n]`.
pub fn matmul_nn(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, accumulate: bool) {
    debug_assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    if n == 0 || m == 0 {
        return;
    }
    let row = |i: usize, crow: &mut [f32]| {
        if !accumulate {
            crow.fill(0.0);
        }
        for (p, &av) in a[i * k..(i + 1) * k].iter().enumerate() {
            if av != 0.0 {
                axpy(av, &b[p * n..(p + 1) * n], crow);
            }
        }
    };
    let c = &mut c[..m * n];
    if m * k * n < PAR_FLOPS {
        c.chunks_mut(n).enumerate().for_each(|(i, r)| row(i, r));
    } else {
        c.par_chunks_mut(n).enumerate().for_each(|(i, r)| row(i, r));
    }
}

/// `C[m×n] (+)= A[m×k] · B[n×k]ᵀ`.
pub fn matmul_nt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, accumulate: bool) {
    debug_assert!(a.len() >= m * k && b.len() >= n * k && c.len() >= m * n);
    if n == 0 || m == 0 {
        return;
    }
    let c = &mut c[..m * n];
    let store = |dst: &mut f32, v: f32| {
        if accumulate {
            *dst += v
        } else {
            *dst = v
        }
    };
    let tile = |i0: usize, ctile: &mut [f32]| {
        let rows = ctile.len() / n;
        for j in 0..n {
            let brow = &b[j * k..(j + 1) * k];
            for r in 0..rows {
                let i = i0 + r;
                store(&mut ctile[r * n + j], dot(&a[i * k..(i + 1) * k], brow));
            }
        }
    };
    if m * k * n < PAR_FLOPS {
        tile(0, c);
    } else if m >= ROW_TILE * rayon::current_num_threads() {
        c.par_chunks_mut(ROW_TILE * n).enumerate().for_each(|(t, ct)| tile(t * ROW_TILE, ct));
    } else {
        for (i, crow) in c.chunks_mut(n).enumerate() {
            let arow = &a[i * k..(i + 1) * k];
            pool::for_each_chunk(crow, COL_BLOCK, |jb, blk| {
                for (jj, dst) in blk.iter_mut().enumerate() {
                    let j = jb * COL_BLOCK + jj;
                    store(dst, dot(arow, &b[j * k..(j + 1) * k]));
                }
            });
        }
    }
}

/// `C[m×n] (+)= A[k×m]ᵀ · B[k×n]`.
pub fn matmul_tn(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, accumulate: bool) {
    let at = transpose(&a[..k * m], k, m);
    matmul_nn(&at, b, c, m, k, n, accumulate);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{assert_close, naive_matmul, randn_vec};

    fn close(a: &[f32], b: &[f32]) {
        assert_close(a, b, 1e-3);
    }

    #[test]
    fn layouts_agree_with_naive() {
        for &(m, k, n) in &[(1, 7, 5), (3, 4, 2), (37, 65, 129), (130, 64, 70)] {
            let (a, b) = (randn_vec(m * k, 3), randn_vec(k * n, 4));
            let want = naive_matmul(&a, &b, m, k, n);

            let mut c = vec![0.0; m * n];
            matmul_nn(&a, &b, &mut c, m, k, n, false);
            close(&c, &want);

            let bt = transpose(&b, k, n);
            let mut c = vec![1.0; m * n];
            matmul_nt(&a, &bt, &mut c, m, k, n, false);
            close(&c, &want);

            let at = transpose(&a, m, k);
            let mut c = vec![0.0; m * n];
            matmul_tn(&at, &b, &mut c, m, k, n, false);
            close(&c, &want);

            let mut c = want.clone();
            matmul_nt(&a, &bt, &mut c, m, k, n, true);
            close(&c, &want.iter().map(|v| v * 2.0).collect::<Vec<_>>());
        }
    }
}
