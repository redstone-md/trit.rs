use std::ops::Range;

use super::*;
use crate::dtype::DType;
use crate::kernels::gemm::transpose;
use crate::quant::{HalfMatrix, Q8Matrix};
use crate::testing::{assert_close, naive_matmul, panic_message, randn_vec};

#[test]
fn panels_of_every_source_match_naive() {
    for &(m, k, n) in &[(1, 3, 1), (7, 300, 37), (13, 600, 16), (6, 256, 33)] {
        let a = randn_vec(m * k, 1);
        let w = randn_vec(n * k, 2);
        let want = naive_matmul(&a, &transpose(&w, n, k), m, k, n);
        let mut c = vec![f32::NAN; m * n];
        matmul(&a, m, &Rows::new(&w, n, k), &mut c);
        assert_close(&c, &want, 1e-4);

        // The same product with `B` given column-major (`Bᵀ` stored row-major).
        let wt = transpose(&w, n, k);
        matmul(&a, m, &Columns { data: &wt, rows: n, depth: k, stride: n, offset: 0 }, &mut c);
        assert_close(&c, &want, 1e-4);

        let h = HalfMatrix::from_f32(&w, n, k, DType::BF16).unwrap();
        let want = naive_matmul(&a, &transpose(&h.to_f32(), n, k), m, k, n);
        matmul(&a, m, &h, &mut c);
        assert_close(&c, &want, 1e-4);

        let q = Q8Matrix::quantize(&w, n, k).unwrap();
        let want = naive_matmul(&a, &transpose(&q.to_f32(), n, k), m, k, n);
        matmul(&a, m, &q, &mut c);
        assert_close(&c, &want, 1e-4);
    }
}

#[test]
fn deep_products_accumulate_and_match_panel_walk() {
    for &(m, k, n) in &[(1, 1, 1), (7, 300, 37), (130, 600, 16), (13, 2100, 530), (250, 257, 1100)] {
        let (a, w) = (randn_vec(m * k, 5), randn_vec(n * k, 6));
        let b = Rows::new(&w, n, k);
        let mut want = vec![f32::NAN; m * n];
        matmul(&a, m, &b, &mut want);
        let mut c = vec![0.0; m * n];
        matmul_add(&a, m, &b, &mut c, Kernel::Best);
        assert_eq!(c, want, "{m}×{k}×{n}");
        let start = randn_vec(m * n, 7);
        let sum: Vec<f32> = start.iter().zip(&want).map(|(s, w)| s + w).collect();
        for &kernel in Kernel::ALL {
            let mut c = start.clone();
            matmul_add(&a, m, &b, &mut c, kernel);
            assert_close(&c, &sum, 1e-4);
        }
    }
}

#[test]
fn strided_operands_and_column_ranges() {
    let (m, k, n, lda, ldc) = (9, 40, 20, 50, 30);
    let a = randn_vec(m * lda, 3);
    let w = randn_vec(n * k, 4);
    let mut c = vec![7.0; m * ldc];
    gemm(&a, lda, m, &Rows::new(&w, n, k), 3..19, &mut c, ldc);
    for i in 0..m {
        for j in 0..ldc {
            let want = if (3..19).contains(&j) { (0..k).map(|p| a[i * lda + p] * w[j * k + p]).sum() } else { 7.0 };
            assert!((c[i * ldc + j] - want).abs() < 1e-4 * (1.0 + want.abs()), "({i}, {j})");
        }
    }
}

/// `C[0..m][cols] (=|+=) A · Bᵀ` on `kernel`, walking panel by panel or depth first.
#[allow(clippy::too_many_arguments)]
fn product(
    kernel: Kernel,
    depth_first: bool,
    accumulate: bool,
    a: &[f32],
    lda: usize,
    m: usize,
    b: &dyn PanelSource,
    cols: Range<usize>,
    c: &mut [f32],
    ldc: usize,
) {
    let k = b.depth();
    assert!(cols.end <= b.rows() && covers(a.len(), m, lda, k) && covers(c.len(), m, ldc, cols.end));
    let (walk, out) = (Walk { kernel, depth_first, accumulate }, Out { ptr: c.as_mut_ptr(), stride: ldc });
    // SAFETY: `a` covers every row read and `c` every element written
    // (checked above); `c` is borrowed exclusively.
    unsafe { gemm_into(&Product { a, lda, m, k, b, out: &out }, cols, walk) }
}

/// Row tiles of every height, column ranges that end inside the first or
/// the second panel of a pair or start off a panel boundary, partial depth
/// steps and strided operands: `(m, k, cols, lda, ldc)`.
const RAGGED: [(usize, usize, Range<usize>, usize, usize); 7] = [
    (1, 1, 0..1, 1, 1),
    (9, 40, 3..19, 50, 30),
    (15, 300, 0..48, 300, 48),
    (17, 513, 5..60, 520, 70),
    (8, 256, 16..33, 256, 40),
    (23, 257, 0..16, 260, 16),
    (64, 700, 0..96, 700, 96),
];

#[test]
fn every_kernel_and_walk_writes_exactly_its_columns() {
    for (m, k, cols, lda, ldc) in RAGGED {
        let (a, w) = (randn_vec(m * lda, 8), randn_vec(cols.end * k, 9));
        let b = Rows::new(&w, cols.end, k);
        for &kernel in Kernel::ALL {
            for (depth_first, accumulate) in [(false, false), (true, false), (true, true)] {
                let mut c = vec![7.0; m * ldc];
                product(kernel, depth_first, accumulate, &a, lda, m, &b, cols.clone(), &mut c, ldc);
                for i in 0..m {
                    for j in 0..ldc {
                        let dot: f32 = (0..k).map(|p| a[i * lda + p] * w[j.min(cols.end - 1) * k + p]).sum();
                        let want = if !cols.contains(&j) {
                            7.0
                        } else if accumulate {
                            7.0 + dot
                        } else {
                            dot
                        };
                        let got = c[i * ldc + j];
                        assert!((got - want).abs() < 1e-4 * (1.0 + want.abs()), "{kernel:?} {m}×{k} {cols:?} ({i}, {j}): {got} vs {want}");
                    }
                }
            }
        }
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn avx512_and_avx2_kernels_give_the_same_bits() {
    let deep = [(130, 2100, 0..530, 2100, 530), (250, 257, 0..1100, 257, 1100)];
    for (m, k, cols, lda, ldc) in RAGGED.into_iter().chain(deep) {
        let (a, w) = (randn_vec(m * lda, 10), randn_vec(cols.end * k, 11));
        let b = Rows::new(&w, cols.end, k);
        let start = randn_vec(m * ldc, 12);
        for (depth_first, accumulate) in [(false, false), (true, true)] {
            let [avx2, best] = [Kernel::Avx2, Kernel::Best].map(|kernel| {
                let mut c = start.clone();
                product(kernel, depth_first, accumulate, &a, lda, m, &b, cols.clone(), &mut c, ldc);
                c
            });
            assert!(avx2.iter().zip(&best).all(|(x, y)| x.to_bits() == y.to_bits()), "{m}×{k} {cols:?}");
        }
    }
}

#[test]
fn an_empty_shared_dimension_gives_zeros() {
    let (m, n) = (3, 37);
    let mut c = vec![f32::NAN; m * n];
    matmul(&[], m, &Rows::new(&[], n, 0), &mut c);
    assert!(c.iter().all(|&v| v == 0.0), "A[3×0] · B[37×0]ᵀ: {c:?}");
    // `gemm` zeroes only its columns, on every kernel and walk.
    for &kernel in Kernel::ALL {
        for (depth_first, accumulate) in [(false, false), (true, false)] {
            let mut c = vec![7.0; m * n];
            product(kernel, depth_first, accumulate, &[], 0, m, &Rows::new(&[], n, 0), 2..20, &mut c, n);
            for (i, &v) in c.iter().enumerate() {
                assert_eq!(v, if (2..20).contains(&(i % n)) { 0.0 } else { 7.0 }, "{kernel:?} C[{}][{}]", i / n, i % n);
            }
        }
    }
}

#[test]
fn operand_bounds_that_overflow_are_rejected() {
    // Strides whose `(m - 1) · ld + len` wraps to a small number: the old
    // checks passed and the kernel read before `a` / wrote before `c`.
    let backing = [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
    let w = [1.0f32; 4];
    let mut c = [0.0f32; 2];
    let read = panic_message(|| gemm(&backing[4..], usize::MAX - 3, 2, &Rows::new(&w, 1, 4), 0..1, &mut c, 1));
    assert!(read.is_some_and(|m| m.contains("fewer than 2 rows")), "lda wrap accepted: C = {c:?}");
    let mut out = [0.0f32; 4];
    let (head, c) = out.split_at_mut(2);
    let write = panic_message(|| gemm(&backing[4..], 4, 2, &Rows::new(&w, 1, 4), 0..1, &mut c[..1], usize::MAX));
    assert!(write.is_some_and(|m| m.contains("fewer than 2 rows")), "ldc wrap accepted: {head:?}");

    // `m · k` and `m · n` wrap to 0 = the lengths of the empty `A` and `C`.
    let huge = 1 << (usize::BITS / 2);
    let b = Columns { data: &w, rows: huge, depth: huge, stride: 0, offset: 0 };
    let sized = panic_message(|| matmul(&[], huge, &b, &mut []));
    assert!(sized.is_some_and(|m| m.contains("left operand has wrong size")));
    let rows = panic_message(|| Rows::new(&[], huge, huge));
    assert!(rows.is_some_and(|m| m.contains("matrix buffer has wrong size")));
}
