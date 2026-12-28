//! Errors about input files name them, files that are no model are
//! recognised as such, and tokenizers load from tokenizer files or models.

mod common;

use std::path::Path;

use common::adapters::{arg, hf_base};
use common::cli::{failure, trit};
use common::models::{hf_config, tiny_config, write_hf};
use serde_json::{json, Value};
use trit::data::{SftDataset, TokenDataset};
use trit::dtype::DType;
use trit::io::{export_trit, hf, load_model, load_tokenizer, load_with_tokenizer, Checkpoint, ExportOptions, LoadOptions, ModelFormat};
use trit::prelude::*;
use trit::storage::read_json;
use trit::testing::TempDir;

/// The message of `result`'s error, which must name `path`.
#[track_caller]
fn names<T>(result: Result<T>, path: &std::path::Path) -> String {
    let e = result.err().expect("an error").to_string();
    assert!(e.contains(&path.display().to_string()), "{e}");
    e
}

#[test]
fn missing_and_foreign_files_are_named() {
    let dir = TempDir::new("file-errors");
    let missing = dir.file("missing.trit");
    // The platform's own words for a missing file (they differ on Windows).
    let not_found = std::fs::read(&missing).unwrap_err().to_string();
    assert!(names(load_model(&missing, &LoadOptions::default()), &missing).contains(&not_found));
    assert!(names(TokenDataset::open(&missing, 8), &missing).contains(&not_found));
    assert!(names(read_json::<serde_json::Value>(&missing), &missing).contains(&not_found));
    let sft = names(SftDataset::open(&missing, None), &missing);
    assert!(sft.starts_with("io error: ") && sft.contains(&not_found), "{sft}");

    for (name, bytes) in [("empty.trit", &b""[..]), ("short.gguf", b"GG"), ("text.txt", b"just some text, not a model")] {
        let path = dir.file(name);
        std::fs::write(&path, bytes).unwrap();
        assert_eq!(ModelFormat::sniff(&path).unwrap(), None, "{name}");
        assert!(names(load_model(&path, &LoadOptions::default()), &path).contains("not a model"), "{name}");
    }
    let empty_dir = dir.file("empty-dir");
    std::fs::create_dir_all(&empty_dir).unwrap();
    assert!(names(ModelFormat::detect(&empty_dir), &empty_dir).contains("config.json"));

    // Invalid JSON in a HuggingFace directory names the file.
    let hf = dir.file("hf");
    std::fs::create_dir_all(&hf).unwrap();
    std::fs::write(hf.join("config.json"), "{bad").unwrap();
    names(load_model(&hf, &LoadOptions::default()), &hf.join("config.json"));
    let tokenizer = dir.file("tokenizer.json");
    std::fs::write(&tokenizer, "not json").unwrap();
    names(AnyTokenizer::load(&tokenizer), &tokenizer);

    // Writing into a missing directory names the file.
    let out = dir.file("no-such-dir/m.trit");
    let model = Transformer::new(tiny_config(20)).unwrap();
    names(export_trit(&out, &model, None, &ExportOptions::default()), &out);
}

#[test]
fn context_is_added_once() {
    let path = std::path::Path::new("model.trit");
    let e = TritError::config("the draft tokenizer differs").at(path);
    assert!(matches!(e, TritError::Config(_)));
    assert_eq!(e.to_string(), "configuration error: model.trit: the draft tokenizer differs");
    let e = TritError::io_at(path, std::io::Error::from(std::io::ErrorKind::NotFound));
    assert!(matches!(&e, TritError::Io(io) if io.kind() == std::io::ErrorKind::NotFound), "{e}");
    assert!(e.to_string().starts_with("io error: model.trit: "), "{e}");
}

#[test]
fn tokenizers_load_from_tokenizer_files_and_models() {
    let dir = TempDir::new("load-tokenizer");
    let tok: AnyTokenizer = CharTokenizer::from_text("abcdefgh").into();
    let model = Transformer::new(tiny_config(20)).unwrap();
    let (json, packed, ckpt) = (dir.file("tok.json"), dir.file("m.trit"), dir.file("m.safetensors"));
    tok.save(&json).unwrap();
    export_trit(&packed, &model, Some(&tok), &ExportOptions::default()).unwrap();
    Checkpoint::save(&ckpt, &model, None, 0, Some(&tok)).unwrap();
    assert_eq!(ModelFormat::sniff(&json).unwrap(), None);
    assert_eq!(ModelFormat::sniff(&ckpt).unwrap(), Some(ModelFormat::Checkpoint));
    for path in [&json, &packed, &ckpt] {
        assert_eq!(load_tokenizer(path).unwrap().encode("hag"), tok.encode("hag"), "{}", path.display());
    }
    let bare = dir.file("bare.trit");
    export_trit(&bare, &model, None, &ExportOptions::default()).unwrap();
    assert!(names(load_tokenizer(&bare), &bare).contains("embeds no tokenizer"));
    // A model with the tokenizer stored with it, or one given in its place,
    // which must fit the vocabulary.
    let opts = LoadOptions::default();
    let with = |model: &Path, tokenizer: Option<&Path>| load_with_tokenizer(model, tokenizer, &opts).map(|(_, t)| t);
    assert_eq!(with(&packed, None).unwrap().unwrap().encode("hag"), tok.encode("hag"));
    assert_eq!(with(&bare, Some(&json)).unwrap().unwrap().encode("hag"), tok.encode("hag"));
    assert!(with(&bare, None).unwrap().is_none());
    let large = dir.file("large.json");
    AnyTokenizer::from(CharTokenizer::from_text("abcdefghijklmnopqrstuvwxyz")).save(&large).unwrap();
    let err = with(&packed, Some(&large)).err().unwrap().to_string();
    assert!(err.contains("tokenizer has 28 tokens but the model vocabulary is 20"), "{err}");
}

#[test]
fn zero_length_sequences_are_refused() {
    let dir = TempDir::new("seq-len-zero");
    let path = dir.file("t.bin");
    trit::data::write_token_file(&path, &[1, 2, 3]).unwrap();
    assert!(TokenDataset::open(&path, 0).is_err());
    assert_eq!(TokenDataset::open(&path, 1).unwrap().num_tokens(), 3);
}

/// Settings of a HuggingFace config.json that trit refuses, as invalid or
/// unsupported, or keys it lacks are errors that name that file once, so
/// that a draft model's is told from the model's.
#[test]
fn hugging_face_config_errors_name_the_file_once() {
    let dir = TempDir::new("hf-config-errors");
    let model = hf_base(&dir, "model", 1, DType::F32, false);
    for (name, key, value, expected) in [
        ("heads", "num_key_value_heads", json!(3), "num_heads (4) must be a positive multiple of num_kv_heads (3)"),
        ("bias", "mlp_bias", json!(true), "models with MLP biases are not supported"),
        ("rope", "rope_scaling", json!({"rope_type": "longrope"}), "RoPE scaling 'longrope' is not supported"),
        ("vocab", "vocab_size", Value::Null, "missing 'vocab_size'"),
    ] {
        let draft = hf_base(&dir, name, 1, DType::F32, false);
        let config = draft.join(hf::CONFIG_FILE);
        let mut json: Value = serde_json::from_str(&std::fs::read_to_string(&config).unwrap()).unwrap();
        json[key] = value;
        std::fs::write(&config, json.to_string()).unwrap();
        let (failed, err) = failure(trit(1, &["generate", "-m", &arg(&model), "--draft", &arg(&draft), "-p", "hi", "-n", "1"]));
        let file = config.display().to_string();
        assert!(failed && err.contains(&format!("{file}: {expected}")) && err.matches(&file).count() == 1, "{name}: {err}");
    }
}

/// A NaN or infinite weight stops the conversion of a HuggingFace directory
/// and the export of a latent model, and the error names its tensor.
#[test]
fn non_finite_weights_are_not_packed() {
    let cfg = TransformerConfig { sub_norms: true, ..tiny_config(20) };
    let name = "layers.0.self_attn.o_proj.weight";
    for bad in [f32::NAN, f32::INFINITY] {
        let mut params = Transformer::new(cfg.clone()).unwrap().named_parameters();
        let (_, t) = params.iter_mut().find(|(n, _)| n == name).unwrap();
        let mut values = t.to_vec();
        values[7] = bad;
        *t = Tensor::from_vec(values, t.shape().clone());

        let dir = TempDir::new("non-finite");
        let hf = dir.file("hf");
        write_hf(&hf, &hf_config(&cfg, "BitNetForCausalLM"), &params, DType::F32);
        let refused = |e: TritError| {
            let e = e.to_string();
            assert!(e.contains(name) && e.contains("weights must be finite"), "{e}");
        };
        refused(load_model(&hf, &LoadOptions::default()).err().expect("an error"));
        let latent = load_model(&hf, &LoadOptions { latent: true, ..Default::default() }).unwrap().model;
        refused(export_trit(dir.file("m.trit"), &latent, None, &ExportOptions::default()).expect_err("an error"));
    }
}
