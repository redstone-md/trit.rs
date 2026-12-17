//! Crafted `.trit`, checkpoint and adapter headers: values that no tensor
//! data bounds (the context length, an embedded tokenizer, a LoRA rank) are
//! reported as errors, never an allocation abort or a panic.

mod common;

use std::path::Path;

use common::adapters::{self, arg, finetune_args};
use common::cli::{failure, trit, trit_ok};
use common::models::tiny_config;
use serde_json::{json, Value};
use trit::dtype::DType;
use trit::io::{export_trit, load_model, save_adapter, Checkpoint, ExportOptions, LoadOptions};
use trit::prelude::*;
use trit::testing::TempDir;

/// Rewrite the JSON header of a length-prefixed file (its u64 length at
/// `len_at`, tensor data from the next multiple of `align` after it).
fn rewrite_header(path: &Path, len_at: usize, align: usize, edit: impl FnOnce(&mut Value)) {
    let bytes = std::fs::read(path).unwrap();
    let start = len_at + 8;
    let end = start + u64::from_le_bytes(bytes[len_at..start].try_into().unwrap()) as usize;
    let mut header: Value = serde_json::from_slice(&bytes[start..end]).unwrap();
    edit(&mut header);
    let json = serde_json::to_vec(&header).unwrap();
    let mut out = bytes[..len_at].to_vec();
    out.extend_from_slice(&(json.len() as u64).to_le_bytes());
    out.extend_from_slice(&json);
    out.resize(out.len().next_multiple_of(align), 0);
    out.extend_from_slice(&bytes[end.next_multiple_of(align)..]);
    std::fs::write(path, out).unwrap();
}

/// A `.trit` file's header (64-byte aligned data).
fn rewrite_trit_header(path: &Path, edit: impl FnOnce(&mut Value)) {
    rewrite_header(path, 8, 64, edit)
}

/// The error `load_model` reports for a crafted file.
fn load_error(path: &Path) -> String {
    load_model(path, &LoadOptions::default()).err().expect("crafted header accepted").to_string()
}

/// A tiny `.trit` and a checkpoint whose configs claim 2^40 positions or
/// layers: the rotary tables would need hundreds of terabytes, and building
/// the first layer scanned every later one (effectively forever), so loading
/// reports the limit instead of aborting on the allocation or hanging.
#[test]
fn huge_context_lengths_and_depths_are_config_errors() {
    let dir = TempDir::new("untrusted-context");
    let model = Transformer::new(tiny_config(16)).unwrap();
    for key in ["max_seq_len", "num_layers"] {
        let trit = dir.file("m.trit");
        export_trit(&trit, &model, None, &ExportOptions::default()).unwrap();
        rewrite_trit_header(&trit, |h| h["config"][key] = (1u64 << 40).into());
        let ckpt = dir.file("c.safetensors");
        Checkpoint::save(&ckpt, &model, None, 0, None).unwrap();
        rewrite_header(&ckpt, 0, 1, |h| {
            let mut config: Value = serde_json::from_str(h["__metadata__"]["config"].as_str().unwrap()).unwrap();
            config[key] = (1u64 << 40).into();
            h["__metadata__"]["config"] = config.to_string().into();
        });
        for path in [&trit, &ckpt] {
            let err = load_error(path);
            assert!(err.contains(&format!("{key} 1099511627776 must be between 1 and")), "{}: {err}", path.display());
        }
    }
}

/// A crate-format BPE tokenizer whose merge uses a token that does not exist
/// is a JSON error, whether it is a `--tokenizer` file or embedded in a
/// `.trit` header.
#[test]
fn bpe_merges_with_unknown_tokens_are_errors() {
    let bad = serde_json::json!({"type": "bpe", "merges": [[99999, 1]], "specials": []});
    let err = AnyTokenizer::from_json(&bad.to_string()).err().expect("bad merge accepted").to_string();
    assert!(err.contains("BPE merge 0 uses unknown token id 99999"), "{err}");
    let dir = TempDir::new("untrusted-bpe");
    let trit = dir.file("m.trit");
    export_trit(&trit, &Transformer::new(tiny_config(16)).unwrap(), None, &ExportOptions::default()).unwrap();
    rewrite_trit_header(&trit, |h| h["tokenizer"] = bad);
    let err = load_error(&trit);
    assert!(err.contains("BPE merge 0 uses unknown token id 99999"), "{err}");
}

/// Change the LoRA settings in the JSON metadata entry `key` of the
/// safetensors file at `path` to a rank of 2^40, and leave out its `q_proj`
/// tensors; with `empty`, its `k_proj` tensors become of that rank too,
/// holding no values.
fn claim_huge_rank(path: &Path, key: &str, lora: impl Fn(&mut Value) -> &mut Value, empty: bool) {
    rewrite_header(path, 0, 1, |h| {
        let mut config: Value = serde_json::from_str(h["__metadata__"][key].as_str().unwrap()).unwrap();
        lora(&mut config)["rank"] = (1u64 << 40).into();
        h["__metadata__"][key] = config.to_string().into();
        let tensors = h.as_object_mut().unwrap();
        tensors.retain(|name, _| !name.contains("q_proj"));
        for (name, entry) in tensors.iter_mut().filter(|(name, _)| empty && name.contains("k_proj")) {
            entry["shape"] = if name.ends_with("lora_a") { json!([1u64 << 40, 0]) } else { json!([0, 1u64 << 40]) };
            entry["data_offsets"] = json!([0, 0]);
        }
    });
}

/// Adapter files whose settings claim a rank of 2^40, which `trit finetune
/// --adapter` sized the adapter tensors it lacked by (aborting on the
/// allocation): the rank is checked against the tensors of the file, and
/// those it lacks are reported, never initialised.
#[test]
fn huge_adapter_ranks_are_refused() {
    let dir = TempDir::new("untrusted-rank");
    let (base, data) = (adapters::base(&dir, "base.trit", 3), adapters::data(&dir));
    let lora = LoraConfig { rank: 2, alpha: 4.0, targets: vec!["q_proj".into(), "k_proj".into()], layers: None };
    let model = load_model(&base, &LoadOptions { lora: Some(lora), ..Default::default() }).unwrap().model;
    let (adapter, huge) = (dir.file("a.safetensors"), dir.file("huge.safetensors"));
    save_adapter(&adapter, &model, DType::F32).unwrap();
    // Without q_proj tensors, and with k_proj ones of rank 2, or of rank
    // 2^40 holding no values.
    for (empty, expected) in [
        (false, "tensor 'layers.0.self_attn.k_proj.lora_a' has shape [2, "),
        (true, "holds no tensor 'layers.0.self_attn.q_proj.lora_a', which its LoRA settings (rank 1099511627776, "),
    ] {
        std::fs::copy(&adapter, &huge).unwrap();
        claim_huge_rank(&huge, "lora_config", |c| c, empty);
        let args = ["--adapter", &arg(&huge), "--adapter-out", &arg(&dir.file("out.safetensors"))];
        let out = trit(1, &[&finetune_args(&arg(&base), &arg(&data), "1")[..], &args].concat());
        assert!(out.status.code().is_some(), "killed by a signal: {out:?}");
        let (failed, err) = failure(out);
        assert!(failed && err.contains(expected), "{err}");
    }
}

/// The same for the checkpoint of a fine-tune, whose settings `trit
/// finetune --resume` sized fresh adapters by before the checkpoint's
/// tensors filled them: the adapters it resumes are read from the
/// checkpoint, checked against its settings and never initialised.
#[test]
fn huge_ranks_of_resumed_fine_tunes_are_refused() {
    let dir = TempDir::new("untrusted-resume-rank");
    let (base, data, run) = (adapters::base(&dir, "base.trit", 4), adapters::data(&dir), dir.file("run"));
    let [base, data, run_arg, huge] = [&base, &data, &run, &dir.file("huge.safetensors")].map(|p| arg(p));
    let targets = ["--targets", "q_proj,k_proj", "--rank", "2"];
    trit_ok(1, &[&finetune_args(&base, &data, "1")[..], &["-o", &run_arg], &targets].concat());
    for (empty, expected) in [
        (false, "tensor 'layers.0.self_attn.k_proj.lora_a' has shape [2, "),
        (true, "holds no tensor 'layers.0.self_attn.q_proj.lora_a', which its LoRA settings (rank 1099511627776, "),
    ] {
        std::fs::copy(run.join("checkpoint.safetensors"), &huge).unwrap();
        claim_huge_rank(Path::new(&huge), "config", |c| &mut c["lora"], empty);
        let resume = ["-o", &arg(&dir.file("resumed")), "--resume", &huge];
        let out = trit(1, &[&finetune_args(&base, &data, "2")[..], &resume].concat());
        assert!(out.status.code().is_some(), "killed by a signal: {out:?}");
        let (failed, err) = failure(out);
        assert!(failed && err.contains(expected), "{err}");
    }
}
