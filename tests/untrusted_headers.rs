//! Crafted `.trit` and checkpoint headers: values that no tensor data
//! bounds (the context length, an embedded tokenizer) are reported as
//! errors, never an allocation abort or a panic.

mod common;

use std::path::Path;

use common::models::tiny_config;
use serde_json::Value;
use trit::io::{export_trit, load_model, Checkpoint, ExportOptions, LoadOptions};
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
