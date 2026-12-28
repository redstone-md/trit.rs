//! Crafted `.trit`, checkpoint and adapter headers: values that no tensor
//! data bounds (the context length, an embedded tokenizer, a LoRA rank or
//! alpha) are reported as errors, never an allocation abort, a panic or a
//! run on NaN gradients.

mod common;

use std::path::Path;

use common::adapters::{self, arg, finetune_args};
use common::cli::{failure, trit, trit_ok};
use common::gguf::{kv_u32, kv_u64, Crafted};
use common::models::tiny_config;
use serde_json::{json, Value};
use trit::data::write_token_file;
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

/// Edit the JSON metadata entry `key` in the `header` of a safetensors file.
fn edit_metadata(header: &mut Value, key: &str, edit: impl FnOnce(&mut Value)) {
    let mut value: Value = serde_json::from_str(header["__metadata__"][key].as_str().unwrap()).unwrap();
    edit(&mut value);
    header["__metadata__"][key] = value.to_string().into();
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
        rewrite_header(&ckpt, 0, 1, |h| edit_metadata(h, "config", |c| c[key] = (1u64 << 40).into()));
        for path in [&trit, &ckpt] {
            let err = load_error(path);
            assert!(err.contains(&format!("{}: {key} 1099511627776 must be between 1 and", path.display())), "{err}");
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
fn claim_huge_rank(path: &Path, key: &str, lora: impl Fn(&mut Value) -> &mut Value, rank: u64, empty: bool) {
    rewrite_header(path, 0, 1, |h| {
        edit_metadata(h, key, |c| lora(c)["rank"] = rank.into());
        let tensors = h.as_object_mut().unwrap();
        tensors.retain(|name, _| !name.contains("q_proj"));
        for (name, entry) in tensors.iter_mut().filter(|(name, _)| empty && name.contains("k_proj")) {
            entry["shape"] = if name.ends_with("lora_a") { json!([rank, 0]) } else { json!([0, rank]) };
            entry["data_offsets"] = json!([0, 0]);
        }
    });
}

/// Ranks claimed, whether the k_proj tensors hold no values, and the error.
fn huge_rank_cases() -> [(u64, bool, &'static str); 3] {
    const MAX: u64 = LoraConfig::MAX_RANK as u64;
    [
        (MAX, false, "tensor 'layers.0.self_attn.k_proj.lora_a' has shape [2, "),
        (MAX, true, "holds no tensor 'layers.0.self_attn.q_proj.lora_a', which its LoRA settings (rank 65536, "),
        (1 << 40, false, "LoRA settings of rank 1099511627776; the rank is at most 65536"),
    ]
}

/// Huge ranks the settings of an adapter file claim: `trit finetune
/// --adapter` sized the adapter tensors it lacked by them (aborting on the
/// allocation of 2^40). A rank above [`LoraConfig::MAX_RANK`] is refused as
/// it is read; a lower one is checked against the tensors of the file, and
/// those it lacks are reported, never initialised.
#[test]
fn huge_adapter_ranks_are_refused() {
    let dir = TempDir::new("untrusted-rank");
    let (base, data) = (adapters::base(&dir, "base.trit", 3), adapters::data(&dir));
    let lora = LoraConfig { rank: 2, alpha: 4.0, targets: vec!["q_proj".into(), "k_proj".into()], layers: None };
    let model = load_model(&base, &LoadOptions { lora: Some(lora), ..Default::default() }).unwrap().model;
    let (adapter, huge) = (dir.file("a.safetensors"), dir.file("huge.safetensors"));
    save_adapter(&adapter, &model, DType::F32).unwrap();
    // Without q_proj tensors, and with k_proj ones of rank 2, or of the
    // rank claimed holding no values.
    for (rank, empty, expected) in huge_rank_cases() {
        std::fs::copy(&adapter, &huge).unwrap();
        claim_huge_rank(&huge, "lora_config", |c| c, rank, empty);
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
    for (rank, empty, expected) in huge_rank_cases() {
        std::fs::copy(run.join("checkpoint.safetensors"), &huge).unwrap();
        claim_huge_rank(Path::new(&huge), "config", |c| &mut c["lora"], rank, empty);
        let resume = ["-o", &arg(&dir.file("resumed")), "--resume", &huge];
        let out = trit(1, &[&finetune_args(&base, &data, "2")[..], &resume].concat());
        assert!(out.status.code().is_some(), "killed by a signal: {out:?}");
        let (failed, err) = failure(out);
        assert!(failed && err.contains(expected), "{err}");
    }
}

/// An alpha of 1e39, which is infinite as an `f32`: training with it made
/// every gradient NaN, and the files saved stored `"alpha": null`, which none
/// read back.
const INFINITE_ALPHA: f64 = 1e39;

/// What refuses LoRA settings with [`INFINITE_ALPHA`].
const ALPHA_ERROR: &str = "LoRA settings with alpha inf; alpha must be a finite number";

/// Rank-2 adapters of `q_proj`.
fn q_lora() -> LoraConfig {
    LoraConfig { rank: 2, alpha: 4.0, targets: vec!["q_proj".into()], layers: None }
}

/// A `.trit`, a checkpoint and a `trit train --config` file whose configs
/// hold LoRA settings with [`INFINITE_ALPHA`] are config errors that name
/// the file: whether a model is loaded from it, trained further, built from
/// it or fine-tuned with other settings (the stored alpha is the error, not
/// a mismatch with the flags, which cannot give it).
#[test]
fn infinite_lora_alphas_in_configs_are_errors() {
    let dir = TempDir::new("untrusted-alpha-config");
    let model = Transformer::new(TransformerConfig { lora: Some(q_lora()), ..tiny_config(16) }).unwrap();
    let (packed, ckpt, config, data) = (dir.file("m.trit"), dir.file("c.safetensors"), dir.file("config.json"), dir.file("t.bin"));
    export_trit(&packed, &model, None, &ExportOptions::default()).unwrap();
    rewrite_trit_header(&packed, |h| h["config"]["lora"]["alpha"] = INFINITE_ALPHA.into());
    Checkpoint::save(&ckpt, &model, None, 0, None).unwrap();
    rewrite_header(&ckpt, 0, 1, |h| edit_metadata(h, "config", |c| c["lora"]["alpha"] = INFINITE_ALPHA.into()));
    let mut json = serde_json::to_value(model.config()).unwrap();
    json["lora"]["alpha"] = INFINITE_ALPHA.into();
    std::fs::write(&config, json.to_string()).unwrap();
    write_token_file(&data, &(0..64).map(|i| i % 16).collect::<Vec<_>>()).unwrap();
    // The error names the file, once.
    let named = |path: &Path, err: &str| {
        let path = path.display().to_string();
        err.contains(&format!("{path}: {ALPHA_ERROR}")) && err.matches(&path).count() == 1
    };
    for path in [&packed, &ckpt] {
        let err = load_error(path);
        assert!(named(path, &err), "{err}");
    }
    let [packed_arg, ckpt_arg, config_arg, data_arg, out] = [&packed, &ckpt, &config, &data, &dir.file("out")].map(|p| arg(p));
    for (path, args) in [
        (&ckpt, ["train", "--resume", &ckpt_arg]),
        (&config, ["train", "--config", &config_arg]),
        (&packed, ["finetune", "-m", &packed_arg]),
    ] {
        let (failed, err) = failure(trit(1, &[&args[..], &["-d", &data_arg, "-o", &out]].concat()));
        assert!(failed && named(path, &err), "{args:?}: {err}");
    }
}

/// The same alpha in the settings of an adapter file (`trit finetune
/// --adapter`) or of a fine-tune checkpoint (`--resume`) is refused before
/// the first step, instead of training on NaN gradients.
#[test]
fn infinite_lora_alphas_of_adapters_and_resumed_fine_tunes_are_refused() {
    let dir = TempDir::new("untrusted-alpha");
    let (base, data, run) = (adapters::base(&dir, "base.trit", 5), adapters::data(&dir), dir.file("run"));
    let [base_arg, data_arg, run_arg] = [&base, &data, &run].map(|p| arg(p));
    trit_ok(1, &[&finetune_args(&base_arg, &data_arg, "1")[..], &["-o", &run_arg, "--targets", "q_proj", "--rank", "2"]].concat());
    let ckpt = run.join("checkpoint.safetensors");
    rewrite_header(&ckpt, 0, 1, |h| edit_metadata(h, "config", |c| c["lora"]["alpha"] = INFINITE_ALPHA.into()));
    let adapter = dir.file("a.safetensors");
    let model = load_model(&base, &LoadOptions { lora: Some(q_lora()), ..Default::default() }).unwrap().model;
    save_adapter(&adapter, &model, DType::F32).unwrap();
    rewrite_header(&adapter, 0, 1, |h| edit_metadata(h, "lora_config", |c| c["alpha"] = INFINITE_ALPHA.into()));
    for (flag, file) in [("--adapter", &adapter), ("--resume", &ckpt)] {
        let args = ["-o", &arg(&dir.file("out")), flag, &arg(file)];
        let out = trit(1, &[&finetune_args(&base_arg, &data_arg, "2")[..], &args].concat());
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let (failed, err) = failure(out);
        assert!(failed && err.contains(&format!("{}: {ALPHA_ERROR}", file.display())), "{flag}: {err}");
        assert!(!stdout.lines().any(|line| line.starts_with("step")), "{flag} trained: {stdout}");
    }
}

/// A GGUF header of an MLA architecture whose block count is 2^40, without
/// the tensor its layers were searched for: every command walked the layers
/// (effectively forever) before the count was checked. And one whose shared
/// expert size overflows.
#[test]
fn huge_gguf_layer_counts_and_products_are_errors() {
    let mla = |arch: &str| {
        let keys = [
            ("embedding_length", 64),
            ("feed_forward_length", 128),
            ("attention.head_count", 4),
            ("context_length", 2048),
            ("vocab_size", 100),
            ("attention.key_length", 192),
            ("attention.kv_lora_rank", 512),
            ("attention.rope_head_dim", 64),
        ];
        Crafted::arch(arch, &keys)
    };
    for arch in ["deepseek2", "glm4moe"] {
        let err = mla(arch).kv(|b| kv_u64(b, &format!("{arch}.block_count"), 1 << 40)).open_error(&format!("blocks-{arch}"), 0);
        assert!(err.contains("num_layers 1099511627776 must be between 1 and"), "{err}");
    }
    let experts = ["expert_count", "expert_used_count", "block_count"].map(|k| format!("deepseek2.{k}"));
    let mut gguf = mla("deepseek2");
    for key in &experts {
        gguf = gguf.kv(|b| kv_u32(b, key, 1));
    }
    for key in ["expert_shared_count", "expert_feed_forward_length"] {
        gguf = gguf.kv(|b| kv_u64(b, &format!("deepseek2.{key}"), 1 << 40));
    }
    let err = gguf.open_error("shared-experts", 0);
    assert!(err.contains("1099511627776 shared experts of width 1099511627776"), "{err}");
}
