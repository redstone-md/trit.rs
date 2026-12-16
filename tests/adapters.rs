//! LoRA adapter files on tiny random `.trit` models: a base with an adapter
//! computes bit for bit what the adapted model exported as one `.trit` file
//! does, an adapter whose `B` is zero changes nothing, and adapters of other
//! bases are refused.

mod common;

use std::path::{Path, PathBuf};

use common::models::{export_random, logits, tiny_chat_config, PROBE};
use trit::data::Tokens;
use trit::dtype::DType;
use trit::io::{export_trit, load_adapter, load_model, save_adapter, ExportOptions, LoadOptions};
use trit::nn::names::LORA_B;
use trit::prelude::*;
use trit::testing::TempDir;

/// Bit patterns of the values of `t`.
fn bits(t: &Tensor) -> Vec<u32> {
    t.to_vec().iter().map(|v| v.to_bits()).collect()
}

/// Logits of [`PROBE`] in one pass and decoded one token at a time through
/// a KV cache (the batch-1 decoding path), as bit patterns.
fn outputs(model: &Transformer) -> (Vec<u32>, Vec<u32>) {
    let decoded = no_grad(|| {
        let mut cache = model.new_cache(1, PROBE.len(), DType::F32).unwrap();
        PROBE.iter().flat_map(|&id| bits(&model.forward(&Tokens::single(&[id]), Some(&mut cache)))).collect()
    });
    (bits(&logits(model, &PROBE)), decoded)
}

/// The model at `path`, with the adapter file `adapter` applied.
fn load(path: &Path, adapter: Option<&Path>) -> trit::Result<Transformer> {
    Ok(load_model(path, &LoadOptions { adapter: adapter.map(Path::to_path_buf), ..Default::default() })?.model)
}

/// The model at `base` with rank-16 adapters on every projection, their
/// `B` random unless `fresh`.
fn adapted(base: &Path, fresh: bool) -> Transformer {
    let lora = LoraConfig { rank: 16, alpha: 32.0, targets: Vec::new(), layers: None };
    let model = load_model(base, &LoadOptions { lora: Some(lora), ..Default::default() }).unwrap().model;
    for (_, b) in model.named_parameters().into_iter().filter(|(name, _)| name.ends_with(LORA_B) && !fresh) {
        b.copy_(&Tensor::randn(b.dims().to_vec()).mul_scalar(0.05)).unwrap();
    }
    model
}

/// A tiny random base model (block-scaled int8 activations, as in Bonsai)
/// exported to `dir/name`.
fn base(dir: &TempDir, name: &str, seed: u64) -> PathBuf {
    let path = dir.file(name);
    export_random(&path, TransformerConfig { activation_blocks: true, ..tiny_chat_config() }, seed);
    path
}

#[test]
fn base_and_adapter_equal_the_exported_model_bit_for_bit() {
    let dir = TempDir::new("adapter-exported");
    let base = base(&dir, "base.trit", 5);
    let model = adapted(&base, false);
    let (adapter, exported) = (dir.file("a.safetensors"), dir.file("tuned.trit"));
    let bytes = save_adapter(&adapter, &model, ExportOptions::DEFAULT_DENSE_DTYPE).unwrap();
    export_trit(&exported, &model, None, &ExportOptions::default()).unwrap();
    assert!(bytes < std::fs::metadata(&exported).unwrap().len() / 2, "the adapter alone is {bytes} bytes");

    let with_adapter = load(&base, Some(&adapter)).unwrap();
    assert_eq!(with_adapter.config().lora, model.config().lora);
    assert_eq!(outputs(&with_adapter), outputs(&load(&exported, None).unwrap()));
    assert_ne!(outputs(&with_adapter).0, outputs(&load(&base, None).unwrap()).0, "the adapter changes the model");
}

#[test]
fn adapter_with_zero_b_is_the_base_bit_for_bit() {
    let dir = TempDir::new("adapter-fresh");
    let base = base(&dir, "base.trit", 6);
    let adapter = dir.file("fresh.safetensors");
    save_adapter(&adapter, &adapted(&base, true), DType::F32).unwrap();
    let with_adapter = load(&base, Some(&adapter)).unwrap();
    assert!(with_adapter.num_parameters() > load(&base, None).unwrap().num_parameters());
    assert_eq!(outputs(&with_adapter), outputs(&load(&base, None).unwrap()));
}

#[test]
fn adapters_of_other_bases_are_refused() {
    let dir = TempDir::new("adapter-other-base");
    let (base, other) = (base(&dir, "base.trit", 7), base(&dir, "other.trit", 8));
    let wider = dir.file("wider.trit");
    export_random(&wider, TransformerConfig { intermediate_size: 512, ..tiny_chat_config() }, 7);
    let adapter = dir.file("a.safetensors");
    let model = adapted(&base, false);
    save_adapter(&adapter, &model, DType::F16).unwrap();
    assert_eq!(load_adapter(&adapter).unwrap().base_fingerprint(), load(&base, None).unwrap().base_fingerprint());

    let err = load(&other, Some(&adapter)).err().unwrap().to_string();
    assert!(err.contains("was trained on another base model"), "{err}");
    let err = load(&wider, Some(&adapter)).err().unwrap().to_string();
    assert!(err.contains("does not fit the model"), "{err}");
    // An adapter brings its own settings.
    let both = LoadOptions { lora: model.config().lora.clone(), adapter: Some(adapter), ..Default::default() };
    let err = load_model(&base, &both).err().unwrap().to_string();
    assert!(err.contains("not both"), "{err}");
}
