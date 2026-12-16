//! Training runs: LoRA targets that must exist and trained adapters that
//! must not be dropped.

mod common;

use common::models::{assert_same_logits, lossless, tiny_config};
use trit::io::{export_trit, load_model, LoadOptions};
use trit::nn::{LoraConfig, Module};
use trit::prelude::*;
use trit::testing::TempDir;

const VOCAB: usize = 13;

/// A `.trit` base model in `dir`.
fn packed_base(dir: &TempDir, seed: u64) -> std::path::PathBuf {
    manual_seed(seed);
    let path = dir.file("base.trit");
    export_trit(&path, &Transformer::new(tiny_config(VOCAB)).unwrap(), None, &lossless()).unwrap();
    path
}

fn lora_options(rank: usize, targets: &[&str]) -> LoadOptions {
    let lora = LoraConfig { rank, alpha: 8.0, targets: targets.iter().map(|t| t.to_string()).collect() };
    LoadOptions { lora: Some(lora), ..Default::default() }
}

#[test]
fn lora_targets_must_name_projections() {
    let dir = TempDir::new("lora-targets");
    let base = packed_base(&dir, 7);
    let err = load_model(&base, &lora_options(4, &["q_proj", "foo"])).err().expect("unknown target").to_string();
    assert!(err.contains(r#"["foo"]"#) && err.contains("q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj"), "{err}");
    assert!(load_model(&base, &lora_options(4, &["layers.1.mlp.up_proj"])).is_ok());
}

#[test]
fn trained_adapters_are_never_silently_dropped() {
    let dir = TempDir::new("lora-keep");
    let base = packed_base(&dir, 8);
    let tuned = load_model(&base, &lora_options(4, &["q_proj", "v_proj"])).unwrap().model;
    for (name, t) in tuned.named_parameters() {
        if name.ends_with("lora_b") {
            t.data_mut().iter_mut().enumerate().for_each(|(i, v)| *v = 0.01 * (i % 7) as f32);
        }
    }
    let tuned_path = dir.file("tuned.trit");
    export_trit(&tuned_path, &tuned, None, &lossless()).unwrap();

    for other in [lora_options(4, &["o_proj"]), lora_options(8, &["q_proj", "v_proj"])] {
        let err = load_model(&tuned_path, &other).err().expect("adapters would be dropped").to_string();
        assert!(err.contains("would drop") && err.contains("rank 4, alpha 8 on q_proj,v_proj"), "{err}");
    }
    // The same adapters, in any target order, load as trained.
    let again = load_model(&tuned_path, &lora_options(4, &["v_proj", "q_proj"])).unwrap().model;
    assert_same_logits(&again, &tuned, 1e-6);
}
