//! LoRA adapters on conversions of the base they were trained on: a lossless
//! conversion (16-bit values widened to f32, a bf16 HuggingFace directory
//! stored as bf16, a checkpoint exported with its dense values kept) is the
//! same base and takes the adapter, one that changes the weights (rounded
//! to f16 or to 8 bits) refuses it and names the way out, baking the
//! adapter into the model it was trained on.

mod common;

use std::path::Path;

use common::adapters::{adapted, arg, base, hf_base, load, outputs, randomize_b};
use common::cli::{failure, trit, trit_ok};
use common::models::{assert_same_logits, lossless, tiny_chat_config};
use trit::dtype::DType;
use trit::io::{export_trit, load_model, save_adapter, Checkpoint, ExportOptions, LoadOptions};
use trit::prelude::*;
use trit::testing::TempDir;

/// An adapter trained on the model at `base` (loaded as `trit finetune`
/// loads it), saved to `path`.
fn train_adapter(base: &Path, path: &Path) {
    let lora = LoraConfig { rank: 4, alpha: 8.0, targets: Vec::new(), layers: None };
    let model = load_model(base, &LoadOptions { lora: Some(lora), no_vision: true, ..Default::default() }).unwrap().model;
    randomize_b(&model, 0.05);
    save_adapter(path, &model, DType::F16).unwrap();
}

/// `model` exported to `dir/name` with `opts`.
fn export(dir: &TempDir, name: &str, model: &Transformer, opts: &ExportOptions) -> std::path::PathBuf {
    let path = dir.file(name);
    export_trit(&path, model, None, opts).unwrap();
    path
}

#[test]
fn adapters_apply_to_lossless_conversions_of_their_base() {
    let dir = TempDir::new("adapter-lossless");
    let bf16 = ExportOptions { dense_dtype: DType::BF16, ..Default::default() };

    // A `.trit` model with its f16 values stored as f32.
    let (trit_base, adapter) = (base(&dir, "base.trit", 15), dir.file("a.safetensors"));
    train_adapter(&trit_base, &adapter);
    let widened = export(&dir, "f32.trit", &load(&trit_base, None).unwrap(), &lossless());
    assert_same_logits(&load(&widened, Some(&adapter)).unwrap(), &load(&trit_base, Some(&adapter)).unwrap(), 1e-5);

    // A bf16 HuggingFace directory converted with bf16 values computes the same.
    let (hf, hf_adapter) = (hf_base(&dir, "hf", 16, DType::BF16), dir.file("hf.safetensors"));
    train_adapter(&hf, &hf_adapter);
    let converted = export(&dir, "hf.trit", &load(&hf, None).unwrap(), &bf16);
    assert_eq!(outputs(&load(&converted, Some(&hf_adapter)).unwrap()), outputs(&load(&hf, Some(&hf_adapter)).unwrap()));

    // A checkpoint exported with its latent weights packed and its f32 values kept.
    manual_seed(17);
    let (ckpt, ckpt_adapter) = (dir.file("c.safetensors"), dir.file("c-adapter.safetensors"));
    Checkpoint::save(&ckpt, &Transformer::new(tiny_chat_config()).unwrap(), None, 0, None).unwrap();
    train_adapter(&ckpt, &ckpt_adapter);
    let exported = export(&dir, "c.trit", &load(&ckpt, None).unwrap(), &lossless());
    assert_same_logits(&load(&exported, Some(&ckpt_adapter)).unwrap(), &load(&ckpt, Some(&ckpt_adapter)).unwrap(), 1e-3);
    // Its f32 values rounded to f16 make another model.
    let rounded = export(&dir, "c16.trit", &load(&ckpt, None).unwrap(), &ExportOptions::default());
    let err = load(&rounded, Some(&ckpt_adapter)).err().expect("refused").to_string();
    assert!(err.contains("on a conversion of this one that changes its weights"), "{err}");
}

#[test]
fn conversions_that_change_the_weights_refuse_the_adapter_which_bakes_into_its_own_base() {
    let dir = TempDir::new("adapter-lossy");
    let (base, adapter) = (base(&dir, "base.trit", 18), dir.file("a.safetensors"));
    save_adapter(&adapter, &adapted(&base, 0.05), DType::F16).unwrap();
    let [base_arg, adapter_arg, q8, baked] = [base.clone(), adapter, dir.file("q8.trit"), dir.file("baked.trit")].map(|p| arg(&p));

    // An 8-bit head rounds every value of the head.
    trit_ok(1, &["convert", &base_arg, &q8, "--head-dtype", "q8"]);
    let (failed, err) = failure(trit(1, &["generate", "-m", &q8, "--adapter", &adapter_arg, "-p", "x", "-n", "1"]));
    assert!(failed && err.contains("was trained on another base model, or on a conversion of this one"), "{err}");
    assert!(err.contains(&format!("`trit convert <that model> out.trit --adapter {adapter_arg}`")), "{err}");
    let help = String::from_utf8(trit(1, &["generate", "--help"]).stdout).unwrap();
    assert!(help.contains("lossless conversion") && help.contains("trit convert <that model> out.trit --adapter <file>"), "{help}");

    // Baked into the model it was trained on, the adapter goes with any conversion.
    trit_ok(1, &["convert", &base_arg, &baked, "--adapter", &adapter_arg, "--head-dtype", "q8"]);
    let baked = load(Path::new(&baked), None).unwrap();
    assert_eq!(baked.config().lora, adapted(&base, 0.0).config().lora);
    assert_eq!(baked.base_fingerprint(), load(Path::new(&q8), None).unwrap().base_fingerprint());
}
