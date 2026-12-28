//! Tiny models and logit comparisons for the end-to-end suites.

use std::collections::BTreeMap;
use std::path::Path;

use trit::data::Tokens;
use trit::dtype::DType;
use trit::io::safetensors::{self, RawTensor};
use trit::io::{export_trit, ExportOptions, HfModel};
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

/// `config.json` of a dense model of the HuggingFace architecture `arch`.
pub fn hf_config(cfg: &TransformerConfig, arch: &str) -> serde_json::Value {
    serde_json::json!({
        "architectures": [arch], "hidden_size": cfg.hidden_size, "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_layers, "num_attention_heads": cfg.num_heads, "num_key_value_heads": cfg.num_kv_heads,
        "head_dim": cfg.head_dim, "vocab_size": cfg.vocab_size, "max_position_embeddings": cfg.max_seq_len,
        "rms_norm_eps": cfg.norm_eps, "rope_theta": cfg.rope_theta, "tie_word_embeddings": cfg.tie_embeddings
    })
}

/// A HuggingFace directory of trit parameters.
pub fn write_hf(dir: &Path, config: &serde_json::Value, params: &[(String, Tensor)], dtype: DType) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join(trit::io::hf::CONFIG_FILE), config.to_string()).unwrap();
    let tensors: Vec<RawTensor> = params.iter().map(|(n, t)| RawTensor::from_tensor(HfModel::hf_name(n), t, dtype).unwrap()).collect();
    safetensors::save(dir.join("model.safetensors"), &tensors, &BTreeMap::new()).unwrap();
}

/// Write a safetensors file of `(name, dtype, shape, bytes)` entries (any dtype, e.g. MLX's `U32` codes).
pub fn write_safetensors(path: &Path, entries: &[(String, &str, Vec<usize>, Vec<u8>)], metadata: serde_json::Value) {
    let mut header = serde_json::Map::from_iter([("__metadata__".to_string(), metadata)]);
    let mut offset = 0;
    for (name, dtype, shape, bytes) in entries {
        header.insert(name.clone(), serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes.len()] }));
        offset += bytes.len();
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header);
    entries.iter().for_each(|e| out.extend(&e.3));
    std::fs::write(path, out).unwrap();
}
