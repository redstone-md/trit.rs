//! Tiny models and logit comparisons for the end-to-end suites.

use std::path::Path;

use trit::data::Tokens;
use trit::dtype::DType;
use trit::io::{export_trit, ExportOptions};
use trit::prelude::*;
use trit::testing::qwen_like_tokenizer_json;
use trit::tokenizer::HfBpeTokenizer;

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

/// The Qwen-like byte-level BPE tokenizer of the fine-tuning tests.
pub fn qwen_like_tokenizer() -> AnyTokenizer {
    HfBpeTokenizer::from_tokenizer_json(&qwen_like_tokenizer_json()).unwrap().into()
}

/// The `tiny` preset for [`qwen_like_tokenizer`], with an untied output head.
pub fn tiny_chat_config() -> TransformerConfig {
    let mut cfg = TransformerConfig::preset("tiny", qwen_like_tokenizer().vocab_size()).unwrap();
    cfg.tie_embeddings = false;
    cfg
}

/// Export a random model of `cfg` initialised from `seed`, with
/// [`qwen_like_tokenizer`] embedded, to `path`.
pub fn export_random(path: &Path, cfg: TransformerConfig, seed: u64) {
    manual_seed(seed);
    export_trit(path, &Transformer::new(cfg).unwrap(), Some(&qwen_like_tokenizer()), &ExportOptions::default()).unwrap();
}

/// The 2-D tensor `t` ternary in 128-column groups, each group with its own
/// magnitude (as PrismML Bonsai): values below 0.01 become zero.
pub fn group_ternary(t: &Tensor) -> Tensor {
    let v: Vec<f32> = t
        .to_vec()
        .chunks(t.size(1))
        .flat_map(|row| row.chunks(128).enumerate().map(|(g, c)| (0.01 * (1 + g % 7) as f32, c.to_vec())).collect::<Vec<_>>())
        .flat_map(|(m, chunk)| chunk.into_iter().map(move |x| if x.abs() < 0.01 { 0.0 } else { m * x.signum() }))
        .collect();
    Tensor::from_vec(v, t.shape().clone())
}
