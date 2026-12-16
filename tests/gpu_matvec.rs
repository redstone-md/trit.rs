//! GPU W2A8 matrix products against the CPU kernels, on any adapter `wgpu`
//! finds — including software Vulkan (lavapipe), so the tests need no GPU
//! hardware. Without an adapter they are skipped with a note on stderr (see
//! [`common::gpu::gpu`]); without the `gpu` feature they do not exist.
//!
//! Products with one activation scale per token and no weight block scales
//! are integer row sums scaled once, so the GPU must match the CPU exactly.
//! Block-scaled products add one `f32` term per 128-column block in another
//! order than the CPU kernels, and must agree within
//! [`common::gpu::TOLERANCE`] of the largest output. Either way, a token's outputs must not depend on its batch.

#![cfg(feature = "gpu")]

mod common;

use common::gpu::{activations, assert_matches, cpu, gpu, inputs, integer, matrix};
use trit::kernels::ternary::QuantizedRows;
use trit::quant::{ActQuant, TernaryLayout};

const MODES: [ActQuant; 2] = [ActQuant::Token, ActQuant::Block];

/// Every token count of a batch the dispatch may send: decode, speculative
/// verification batches, partial and full tiles of 8, and prefill chunks.
const TOKENS: [usize; 11] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 64];

#[test]
fn every_batch_size_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    // Odd widths (padded to whole blocks) and row counts that leave the last
    // workgroup partly empty.
    for (rows, cols) in [(21, 300), (16, 1000)] {
        for block_scales in [false, true] {
            let w = matrix(rows, cols, block_scales, (rows * cols) as u64);
            let m = gpu.upload(&w).expect("uploads");
            for mode in MODES {
                for tokens in TOKENS {
                    let x = activations(tokens, cols, mode, tokens as u64);
                    let what = format!("{tokens}×{cols} → {rows}, {mode:?}, block scales {block_scales}");
                    assert_matches(&gpu.matmul(&m, &x).expect("dispatches"), &cpu(&x, &w), integer(&x, &w), &what);
                }
            }
        }
    }
}

#[test]
fn wide_tall_and_deep_matrices_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    // A 27B-size MLP down projection width, a matrix of whole 4096-column
    // rows, and many rows with few columns.
    for (rows, cols, tokens) in [(5, 17408, 3), (3, 4096, 9), (1100, 130, 17)] {
        for block_scales in [false, true] {
            let w = matrix(rows, cols, block_scales, cols as u64);
            let m = gpu.upload(&w).expect("uploads");
            for mode in MODES {
                let x = activations(tokens, cols, mode, rows as u64);
                let what = format!("{tokens}×{cols} → {rows}, {mode:?}, block scales {block_scales}");
                assert_matches(&gpu.matmul(&m, &x).expect("dispatches"), &cpu(&x, &w), integer(&x, &w), &what);
            }
        }
    }
}

#[test]
fn tokens_of_a_batch_match_single_tokens_exactly() {
    // Speculative verification on the GPU must reproduce GPU decoding of one
    // token at a time bit for bit, whatever the tile a token lands in.
    let Some(gpu) = gpu() else { return };
    let (rows, cols) = (19, 1300);
    for block_scales in [false, true] {
        let w = matrix(rows, cols, block_scales, 5);
        let m = gpu.upload(&w).expect("uploads");
        for mode in MODES {
            for tokens in [6, 17] {
                let xs = inputs(tokens, cols, 9);
                let batch = gpu.matmul(&m, &QuantizedRows::quantize_with(&xs, cols, mode)).expect("dispatches");
                for (t, want) in batch.chunks(rows).enumerate() {
                    let one = QuantizedRows::quantize_with(&xs[t * cols..(t + 1) * cols], cols, mode);
                    let what = format!("token {t} of {tokens}, {mode:?}, block scales {block_scales}");
                    assert!(gpu.matmul(&m, &one).expect("dispatches") == want, "{what}");
                }
            }
        }
    }
}

#[test]
fn grouped_products_match_separate_ones() {
    // The q/k/v projections of a layer share their input; the experts of a
    // MoE layer each have their own. One submission computes them all.
    let Some(gpu) = gpu() else { return };
    let cols = 700;
    let ws: Vec<_> = [(40, false), (8, true), (24, true)].iter().map(|&(rows, scaled)| matrix(rows, cols, scaled, rows as u64)).collect();
    let ms: Vec<_> = ws.iter().map(|w| gpu.upload(w).expect("uploads")).collect();
    let (shared, own) = (activations(5, cols, ActQuant::Block, 1), activations(2, cols, ActQuant::Token, 2));
    let jobs = [(&ms[0], &shared), (&ms[1], &shared), (&ms[2], &own), (&ms[0], &own)];
    let grouped = gpu.matmul_many(&jobs).expect("dispatches");
    for (i, ((m, x), y)) in jobs.iter().zip(&grouped).enumerate() {
        assert!(y == &gpu.matmul(m, x).expect("dispatches"), "product {i}");
    }
    assert_matches(&grouped[3], &cpu(&own, &ws[0]), true, "per-tensor matrix, per-token scales");
}

#[test]
fn layouts_widths_and_empty_batches() {
    let Some(gpu) = gpu() else { return };
    let w = matrix(10, 260, true, 3);
    // The archive layout is converted to `Planar2` on upload.
    let archived = gpu.upload(&w.to_layout(TernaryLayout::OneHot3)).expect("uploads");
    let x = activations(3, 260, ActQuant::Block, 4);
    assert_matches(&gpu.matmul(&archived, &x).expect("dispatches"), &cpu(&x, &w), false, "OneHot3 upload");
    assert_eq!((archived.rows(), archived.cols()), (10, 260));
    assert!(archived.device_bytes() >= (10 * 3 * 32 + 10 * 3 * 4) as u64);
    // Zero tokens give an empty output; a width mismatch is refused.
    assert!(gpu.matmul(&archived, &activations(0, 260, ActQuant::Block, 4)).expect("no work").is_empty());
    assert!(gpu.matmul(&archived, &activations(1, 256, ActQuant::Block, 4)).is_err());
    assert!(gpu.upload(&matrix(0, 260, false, 3)).is_err(), "an empty matrix stays on the CPU");
}

#[test]
fn threads_sharing_one_device_all_get_their_outputs() {
    let Some(gpu) = gpu() else { return };
    let w = matrix(16, 300, true, 11);
    let m = gpu.upload(&w).expect("uploads");
    let x = activations(3, 300, ActQuant::Block, 3);
    let want = gpu.matmul(&m, &x).expect("dispatches");
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                for _ in 0..25 {
                    assert_eq!(gpu.matmul(&m, &x).expect("dispatches"), want);
                }
            });
        }
    });
}
