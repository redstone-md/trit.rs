//! Weights a model file holds but trit does not compute with: a norm or bias
//! is an error naming it (the outputs would be wrong), anything else a
//! warning, and tensors that are redundant by design are not mentioned.

mod common;

use std::path::Path;

use common::cli::{failure, trit};
use common::gguf::Crafted;
use common::models::{hf_config, tiny_config, write_hf};
use trit::dtype::DType;
use trit::io::{load_model, LoadOptions};
use trit::prelude::*;
use trit::testing::TempDir;

/// The error of loading the model at `path`, or `None`.
fn load_error(path: &Path) -> Option<String> {
    load_model(path, &LoadOptions::default()).err().map(|e| e.to_string())
}

/// `trit convert` of `model` to a file in `dir`.
fn convert(dir: &TempDir, model: &Path) -> std::process::Output {
    trit(1, &["convert", model.to_str().unwrap(), dir.file("out.trit").to_str().unwrap()])
}

/// The messages of a conversion that must succeed.
fn converted(dir: &TempDir, model: &Path) -> String {
    let (failed, log) = failure(convert(dir, model));
    assert!(!failed, "{}: {log}", model.display());
    log
}

/// A tiny Llama-style directory in `dir` with the `extra` tensors, its config
/// edited by `edit`.
fn hf_with(dir: &TempDir, name: &str, extra: &[(&str, usize)], edit: impl FnOnce(&mut serde_json::Value)) -> std::path::PathBuf {
    let cfg = tiny_config(20);
    let mut params = Transformer::new(cfg.clone()).unwrap().named_parameters();
    params.extend(extra.iter().map(|&(n, size)| (n.to_string(), Tensor::ones([size]))));
    let mut config = hf_config(&cfg, "LlamaForCausalLM");
    edit(&mut config);
    let path = dir.file(name);
    write_hf(&path, &config, &params, DType::F32);
    path
}

#[test]
fn unread_norms_and_biases_of_a_huggingface_model_are_errors() {
    let dir = TempDir::new("unread-hf");
    for (i, name) in [
        "layers.0.self_attn.attn_sub_norm.weight",
        "layers.1.mlp.ffn_layernorm.weight",
        "layers.0.self_attn.inner_attn_ln.weight",
        "layers.1.pre_feedforward_layernorm.weight",
        "layers.0.self_attn.o_proj.bias",
        "layers.1.mlp.up_proj.bias",
        "lm_head.bias",
    ]
    .iter()
    .enumerate()
    {
        let e = load_error(&hf_with(&dir, &format!("m{i}"), &[(name, 32)], |_| ())).unwrap_or_else(|| panic!("{name} dropped silently"));
        assert!(e.contains(name) && e.contains("does not use"), "{e}");
    }
}

/// What a file may hold without a word: buffers, a multi-token prediction
/// head, a tied output head. Tensors of another layout only warn.
#[test]
fn redundant_tensors_load_without_a_message() {
    let dir = TempDir::new("unread-ok");
    let extra = [
        ("layers.0.self_attn.rotary_emb.inv_freq", 4),
        ("layers.2.enorm.weight", 32),
        ("layers.2.self_attn.q_proj.bias", 32),
        ("mtp.norm.weight", 32),
        ("mtp_layers.0.input_layernorm.weight", 32),
        ("mtp_emb_norm.0.weight", 32),
    ];
    let quiet = hf_with(&dir, "quiet", &extra, |c| c["num_nextn_predict_layers"] = 1.into());
    let log = converted(&dir, &quiet);
    assert!(!log.contains("does not use"), "{log}");

    let names: Vec<String> = (0..7).map(|i| format!("layers.0.mystery_{i}")).collect();
    let extra: Vec<(&str, usize)> = names.iter().map(|n| (n.as_str(), 3)).collect();
    let warned = converted(&dir, &hf_with(&dir, "warned", &extra, |_| ()));
    assert_eq!(warned.matches("does not use").count(), 1, "{warned}");
    assert!(warned.contains("model.layers.0.mystery_4") && !warned.contains("mystery_5") && warned.contains("2 more"), "{warned}");

    let (failed, err) = failure(convert(&dir, &hf_with(&dir, "bias", &[("layers.0.mlp.down_proj.bias", 32)], |_| ())));
    assert!(failed && err.contains("model.layers.0.mlp.down_proj.bias"), "{err}");
}

#[test]
fn unread_norms_biases_and_rope_factors_of_a_gguf_are_errors() {
    let dir = TempDir::new("unread-gguf");
    let file = |extra: Option<&str>| {
        let mut g = Crafted::llama().tensor("token_embd.weight", &[64, 100], 0, 0).tensor("output_norm.weight", &[64], 0, 0);
        for i in 0..2 {
            for (leaf, dims) in [
                ("attn_norm", &[64][..]),
                ("ffn_norm", &[64]),
                ("attn_q", &[64, 64]),
                ("attn_k", &[64, 32]),
                ("attn_v", &[64, 32]),
                ("attn_output", &[64, 64]),
                ("ffn_gate", &[64, 192]),
                ("ffn_up", &[64, 192]),
                ("ffn_down", &[192, 64]),
            ] {
                g = g.tensor(&format!("blk.{i}.{leaf}.weight"), dims, 0, 0);
            }
        }
        if let Some(name) = extra {
            g = g.tensor(name, &[32], 0, 0);
        }
        let path = dir.file("m.gguf");
        g.write(&path, 192 * 64 * 4);
        path
    };
    assert_eq!(load_error(&file(None)), None);
    assert_eq!(load_error(&file(Some("blk.0.mystery"))), None);
    for name in ["rope_freqs.weight", "blk.0.attn_sub_norm.weight", "blk.1.ffn_up.bias", "blk.1.attn_output.bias", "output_norm.bias"] {
        let e = load_error(&file(Some(name))).unwrap_or_else(|| panic!("{name} dropped silently"));
        assert!(e.contains(name) && e.contains("does not use"), "{e}");
    }
}

/// Every model fixture is read in full.
#[test]
fn fixtures_load_without_a_message() {
    let dir = TempDir::new("unread-fixtures");
    for entry in std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures")).unwrap() {
        let path = entry.unwrap().path();
        if path.join("config.json").exists() {
            let log = converted(&dir, &path);
            assert!(!log.contains("warning") && !log.contains("does not use"), "{}: {log}", path.display());
        }
    }
}
