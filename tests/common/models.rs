//! Tiny models and logit comparisons for the end-to-end suites.

use trit::data::Tokens;
use trit::dtype::DType;
use trit::io::ExportOptions;
use trit::prelude::*;

pub fn tiny_config(vocab: usize) -> TransformerConfig {
    let mut c = TransformerConfig::new(vocab, 32, 2, 4, 2, 64);
    c.intermediate_size = 48;
    c
}

pub fn logits(model: &Transformer, ids: &[u32]) -> Tensor {
    no_grad(|| model.forward(&Tokens::single(ids), None))
}

pub const PROBE: [u32; 7] = [3, 1, 4, 1, 5, 9, 2];

/// Both models produce the same logits on [`PROBE`] within `tol`.
#[track_caller]
pub fn assert_same_logits(a: &Transformer, b: &Transformer, tol: f32) {
    assert!(logits(a, &PROBE).allclose(&logits(b, &PROBE), tol, tol), "logits differ beyond {tol}");
}

/// Export settings that keep dense tensors bit-exact.
pub fn lossless() -> ExportOptions {
    ExportOptions { dense_dtype: DType::F32, ..Default::default() }
}
