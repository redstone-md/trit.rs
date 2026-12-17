//! LoRA adapters on tiny models: bases, adapted models and their adapter
//! files, fine-tuning data and the outputs to compare.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::models::{export_random, group_ternary, logits, tiny_chat_config, PROBE};
use trit::data::Tokens;
use trit::dtype::DType;
use trit::io::safetensors::{self, RawTensor};
use trit::io::{hf, load_model, save_adapter, HfModel, LoadOptions};
use trit::nn::names::LORA_B;
use trit::prelude::*;
use trit::testing::{qwen_like_tokenizer_json, TempDir};

/// Bit patterns of the values of `t`.
pub fn bits(t: &Tensor) -> Vec<u32> {
    t.to_vec().iter().map(|v| v.to_bits()).collect()
}

/// Logits of [`PROBE`] in one pass and decoded one token at a time through
/// a KV cache (the batch-1 decoding path), as bit patterns.
pub fn outputs(model: &Transformer) -> (Vec<u32>, Vec<u32>) {
    let decoded = no_grad(|| {
        let mut cache = model.new_cache(1, PROBE.len(), DType::F32).unwrap();
        PROBE.iter().flat_map(|&id| bits(&model.forward(&Tokens::single(&[id]), Some(&mut cache)))).collect()
    });
    (bits(&logits(model, &PROBE)), decoded)
}

/// The model at `path`, with the adapter file `adapter` applied.
pub fn load(path: &Path, adapter: Option<&Path>) -> trit::Result<Transformer> {
    Ok(load_model(path, &LoadOptions { adapter: adapter.map(Path::to_path_buf), ..Default::default() })?.model)
}

/// Draw the values of the `B` of every adapter of `model` with standard
/// deviation `std` (fresh adapters, whose `B` is zero, change nothing).
pub fn randomize_b(model: &Transformer, std: f32) {
    for (_, b) in model.named_parameters().into_iter().filter(|(name, _)| name.ends_with(LORA_B)) {
        b.copy_(&Tensor::randn(b.dims().to_vec()).mul_scalar(std)).unwrap();
    }
}

/// The model at `base` with rank-16 adapters on every projection, the
/// values of their `B` drawn with standard deviation `b_std` (0: fresh
/// adapters).
pub fn adapted(base: &Path, b_std: f32) -> Transformer {
    let lora = LoraConfig { rank: 16, alpha: 32.0, targets: Vec::new(), layers: None };
    let model = load_model(base, &LoadOptions { lora: Some(lora), ..Default::default() }).unwrap().model;
    if b_std > 0.0 {
        randomize_b(&model, b_std);
    }
    model
}

/// The adapters of [`adapted`]`(base, b_std)` saved with their factors
/// stored as `dtype` to `dir/a.safetensors`, whose path is returned.
pub fn adapter_file(dir: &TempDir, base: &Path, b_std: f32, dtype: DType) -> PathBuf {
    let path = dir.file("a.safetensors");
    save_adapter(&path, &adapted(base, b_std), dtype).unwrap();
    path
}

/// A tiny random base model (block-scaled int8 activations, as in Bonsai)
/// exported to `dir/name`.
pub fn base(dir: &TempDir, name: &str, seed: u64) -> PathBuf {
    let path = dir.file(name);
    export_random(&path, TransformerConfig { activation_blocks: true, ..tiny_chat_config() }, seed);
    path
}

/// A random model of [`tiny_chat_config`] initialised from `seed`, saved as a
/// HuggingFace (Llama) directory `dir/name` with its weights stored as
/// `dtype` and the tokenizer of the fine-tuning tests. With `grouped`, its
/// projections are [ternary in groups](group_ternary) (as Bonsai).
pub fn hf_base(dir: &TempDir, name: &str, seed: u64, dtype: DType, grouped: bool) -> PathBuf {
    manual_seed(seed);
    let (path, cfg) = (dir.file(name), tiny_chat_config());
    std::fs::create_dir_all(&path).unwrap();
    let config = serde_json::json!({
        "architectures": ["LlamaForCausalLM"], "hidden_size": cfg.hidden_size, "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_layers, "num_attention_heads": cfg.num_heads, "num_key_value_heads": cfg.num_kv_heads,
        "vocab_size": cfg.vocab_size, "max_position_embeddings": cfg.max_seq_len, "rms_norm_eps": cfg.norm_eps,
        "rope_theta": cfg.rope_theta, "tie_word_embeddings": cfg.tie_embeddings
    });
    std::fs::write(path.join(hf::CONFIG_FILE), config.to_string()).unwrap();
    std::fs::write(path.join(hf::TOKENIZER_FILE), qwen_like_tokenizer_json()).unwrap();
    let model = Transformer::new(cfg).unwrap();
    let stored = |name: &str, t: &Tensor| if grouped && name.ends_with("_proj.weight") { group_ternary(t) } else { t.clone() };
    let tensors: Vec<RawTensor> =
        model.named_parameters().iter().map(|(n, t)| RawTensor::from_tensor(HfModel::hf_name(n), &stored(n, t), dtype).unwrap()).collect();
    safetensors::save(path.join("model.safetensors"), &tensors, &BTreeMap::new()).unwrap();
    path
}

/// Fine-tuning examples: every reply is decided by the question it answers.
pub const DATA: &str = r#"{"messages": [{"role": "user", "content": "color?"}, {"role": "assistant", "content": "red"}]}
{"messages": [{"role": "user", "content": "size?"}, {"role": "assistant", "content": "big"}]}
{"prompt": "Q: day?\nA:", "completion": " sun<|im_end|>"}
"#;

/// [`DATA`] written to `dir/train.jsonl`.
pub fn data(dir: &TempDir) -> PathBuf {
    let path = dir.file("train.jsonl");
    std::fs::write(&path, DATA).unwrap();
    path
}

/// Arguments of a `trit finetune` run of `steps` steps on `data` that only
/// saves at its end.
pub fn finetune_args<'a>(model: &'a str, data: &'a str, steps: &'a str) -> Vec<&'a str> {
    vec!["finetune", "-m", model, "--sft", data, "--steps", steps, "--eval-every", "0", "--val-fraction", "0", "--log-every", "1"]
}

/// `path` as a command-line argument.
pub fn arg(path: &Path) -> String {
    path.to_str().unwrap().to_string()
}
