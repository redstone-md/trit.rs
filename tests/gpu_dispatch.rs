//! The GPU dispatch: which products go to the GPU, the device copies of their
//! matrices, and the routing of the model's projections through it. Skipped
//! without an adapter, like `gpu_matvec` (see [`common::gpu::gpu`]).

#![cfg(feature = "gpu")]

mod common;

use std::sync::Arc;

use common::gpu::{activations, assert_matches, cpu, gpu, inputs, integer, matrix};
use trit::gpu::Dispatcher;
use trit::kernels::ternary::QuantizedRows;
use trit::nn::functional as F;
use trit::quant::ActQuant;
use trit::tensor::Tensor;

#[test]
fn small_matrices_stay_on_the_cpu_for_every_batch_size() {
    let Some(gpu) = gpu() else { return };
    // 16 × 256 = 4096 weights; 40 × 300 holds 40 × 384 with its padding.
    let (small, large) = (Arc::new(matrix(16, 256, true, 1)), Arc::new(matrix(40, 300, false, 2)));
    let dispatcher = Dispatcher::new(gpu, 10_000);
    assert!(!dispatcher.takes(&small) && dispatcher.takes(&large));
    for tokens in [1, 5, 64] {
        let (xs, xl) = (activations(tokens, 256, ActQuant::Block, 3), activations(tokens, 300, ActQuant::Token, 4));
        let out = dispatcher.matmul_many(&[(&xs, &small), (&xl, &large)]);
        assert!(out[0].is_none(), "the small matrix stays on the CPU for {tokens} tokens");
        let y = out[1].as_ref().expect("the large matrix runs on the GPU");
        assert_matches(y, &cpu(&xl, &large), integer(&xl, &large), &format!("{tokens} tokens"));
    }
    assert_eq!(dispatcher.offloaded(), 3);
}

#[test]
fn matrices_are_uploaded_once_and_freed_with_their_owner() {
    let Some(gpu) = gpu() else { return };
    let dispatcher = Dispatcher::new(gpu, 0);
    let x = activations(2, 512, ActQuant::Block, 6);
    let w = Arc::new(matrix(24, 512, true, 5));
    assert!(dispatcher.matmul_many(&[(&x, &w)])[0].is_some());
    let held = dispatcher.resident_bytes();
    assert!(held >= 24 * 512 / 4, "packed weights and scales are resident");
    dispatcher.matmul_many(&[(&x, &w), (&x, &w)]);
    assert_eq!(dispatcher.resident_bytes(), held, "a resident matrix is not uploaded again");
    drop(w);
    let other = Arc::new(matrix(8, 512, true, 7));
    dispatcher.matmul_many(&[(&x, &other)]);
    assert!(dispatcher.resident_bytes() < held, "the copy of a dropped matrix is freed");
}

#[test]
fn model_projections_run_on_the_gpu_for_every_batch_size() {
    // The process-wide dispatcher over the test adapter, for every matrix:
    // single and fused projections then run on the GPU whatever the tokens.
    // No other test of this file touches the global dispatcher.
    let Some(gpu) = gpu() else { return };
    assert!(Dispatcher::install(Dispatcher::new(gpu, 0)), "the global dispatcher is not set up yet");
    let global = Dispatcher::global().expect("installed");
    let cols = 520;
    let (wq, wk) = (Arc::new(matrix(48, cols, false, 8)), Arc::new(matrix(24, cols, true, 9)));
    for tokens in [1, 4, 9] {
        for mode in [ActQuant::Token, ActQuant::Block] {
            let before = global.offloaded();
            let xs = inputs(tokens, cols, 10);
            let x = Tensor::from_vec(xs.clone(), [tokens, cols]);
            let single = F::packed_linear(&x, &wq, mode);
            let fused = F::packed_linear_many(&x, &[&wq, &wk], mode);
            assert_eq!(global.offloaded() - before, 3, "{tokens} tokens, {mode:?}: every product ran on the GPU");
            assert!(*single.data() == *fused[0].data(), "fused and single projections agree");
            let q = QuantizedRows::quantize_with(&xs, cols, mode);
            let what = format!("{tokens} tokens, {mode:?}");
            assert_matches(&single.data(), &cpu(&q, &wq), integer(&q, &wq), &what);
            assert_matches(&fused[1].data(), &cpu(&q, &wk), false, &what);
        }
    }
}
