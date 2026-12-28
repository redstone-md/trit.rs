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
    export_random_with(path, cfg, seed, None);
}

/// [`export_random`] with the model's own chat template.
pub fn export_random_with(path: &Path, cfg: TransformerConfig, seed: u64, chat_template: Option<&str>) {
    manual_seed(seed);
    let mut tokenizer = qwen_like_tokenizer();
    if let AnyTokenizer::Hf(t) = tokenizer {
        tokenizer = AnyTokenizer::Hf(t.with_chat_template(chat_template.map(str::to_string)));
    }
    export_trit(path, &Transformer::new(cfg).unwrap(), Some(&tokenizer), &ExportOptions::default()).unwrap();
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

/// The ternary codes 0 to 2 of the matrix `t` and their scale, by BitNet's absmean rule.
pub fn bitnet_codes(t: &Tensor) -> (Vec<u8>, f32) {
    let values = t.to_vec();
    let scale = values.iter().map(|v| v.abs()).sum::<f32>() / values.len() as f32;
    (values.iter().map(|v| ((v / scale).round().clamp(-1.0, 1.0) + 1.0) as u8).collect(), scale)
}

/// `config.json` of a packed 1.58-bit model without sub-norms, as Falcon-E's.
pub fn packed_bitnet_config(cfg: &TransformerConfig) -> serde_json::Value {
    let mut config = hf_config(cfg, "LlamaForCausalLM");
    config["quantization_config"] = serde_json::json!({"quant_method": "bitnet", "modules_to_not_convert": ["lm_head"]});
    config
}

/// A HuggingFace directory of trit parameters whose projections are packed,
/// four rows per byte, with a scale that divides them.
pub fn write_packed_bitnet(dir: &Path, config: &serde_json::Value, params: &[(String, Tensor)]) {
    let floats = |v: &[f32]| DType::F32.encode_f32(v).unwrap();
    let mut entries = Vec::new();
    for (name, t) in params {
        let name = HfModel::hf_name(name);
        if !name.contains("_proj") {
            entries.push((name, "F32", t.dims().to_vec(), floats(&t.to_vec())));
            continue;
        }
        let (codes, scale) = bitnet_codes(t);
        let quarter = codes.len() / 4;
        let packed = (0..quarter).map(|b| (0..4).fold(0, |byte, i| byte | codes[i * quarter + b] << (2 * i))).collect();
        entries.push((format!("{name}_scale"), "F32", vec![1], floats(&[1.0 / scale])));
        entries.push((name, "U8", vec![t.size(0) / 4, t.size(1)], packed));
    }
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join(trit::io::hf::CONFIG_FILE), config.to_string()).unwrap();
    write_safetensors(&dir.join("model.safetensors"), &entries, serde_json::json!({}));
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
