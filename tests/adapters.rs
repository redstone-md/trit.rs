//! LoRA adapter files on tiny random `.trit` models: a base with an adapter
//! computes bit for bit what the adapted model exported as one `.trit` file
//! does, an adapter whose `B` is zero changes nothing, adapters of other
//! bases are refused and those trained without a vision tower apply with
//! it, and switched off they leave the base. `trit finetune --adapter-out`
//! writes the adapter alone, `--adapter` applies it in the inference
//! commands and trains it further, also after `--resume`.

mod common;

use std::path::{Path, PathBuf};

use common::adapters::{adapted, adapter_file, arg, base, data, finetune_args, load, outputs, randomize_b};
use common::cli::{failure, logged, trit, trit_ok, trit_ok_with_input, Served};
use common::models::{export_random, qwen_like_tokenizer, tiny_chat_config};
use common::server::post;
use serde_json::json;
use trit::dtype::DType;
use trit::io::{export_trit, load_adapter, load_model, save_adapter, ExportOptions, LoadOptions};
use trit::prelude::*;
use trit::testing::{tiny_vision_config, TempDir};

#[test]
fn base_and_adapter_equal_the_exported_model_bit_for_bit() {
    let dir = TempDir::new("adapter-exported");
    let base = base(&dir, "base.trit", 5);
    let model = adapted(&base, 0.05);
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
    let adapter = adapter_file(&dir, &base, 0.0, DType::F32);
    let with_adapter = load(&base, Some(&adapter)).unwrap();
    assert!(with_adapter.num_parameters() > load(&base, None).unwrap().num_parameters());
    assert_eq!(outputs(&with_adapter), outputs(&load(&base, None).unwrap()));
}

/// Switched off, the adapters of a file applied to a Bonsai-like base
/// (packed weights, block-scaled int8 activations, f16 factors) leave the
/// base's own outputs and cache key; switched on again, the adapted ones.
#[test]
fn adapters_switched_off_are_the_base_bit_for_bit() {
    let dir = TempDir::new("adapter-switch");
    let base = base(&dir, "base.trit", 17);
    let adapter = adapter_file(&dir, &base, 0.05, DType::F16);
    let mut model = load(&base, Some(&adapter)).unwrap();
    let plain = load(&base, None).unwrap();
    let (adapted, fingerprint) = (outputs(&model), model.fingerprint());
    assert_ne!(adapted.0, outputs(&plain).0, "the adapter changes the model");
    let off = model.with_adapters_off(|m| (outputs(m), m.fingerprint()));
    assert_eq!(off, (outputs(&plain), plain.fingerprint()));
    assert_eq!((outputs(&model), model.fingerprint()), (adapted, fingerprint));
}

#[test]
fn adapters_of_other_bases_are_refused() {
    let dir = TempDir::new("adapter-other-base");
    let (base, other) = (base(&dir, "base.trit", 7), base(&dir, "other.trit", 8));
    let wider = dir.file("wider.trit");
    export_random(&wider, TransformerConfig { intermediate_size: 512, ..tiny_chat_config() }, 7);
    let adapter = adapter_file(&dir, &base, 0.05, DType::F16);
    let stored = load_adapter(&adapter).unwrap();
    assert_eq!(stored.base_fingerprint(), load(&base, None).unwrap().base_fingerprint());

    let err = load(&other, Some(&adapter)).err().unwrap().to_string();
    assert!(err.contains("was trained on another base model"), "{err}");
    let err = load(&wider, Some(&adapter)).err().unwrap().to_string();
    assert!(err.contains("does not fit the model"), "{err}");
    // An adapter brings its own settings.
    let both = LoadOptions { lora: Some(stored.config().clone()), adapter: Some(adapter), ..Default::default() };
    let err = load_model(&base, &both).err().unwrap().to_string();
    assert!(err.contains("not both"), "{err}");
    let err = load_model(&base, &LoadOptions { train_adapter: true, ..Default::default() }).err().unwrap().to_string();
    assert!(err.contains("no adapter to train"), "{err}");
}

#[test]
fn finetune_writes_the_adapter_alone_and_the_commands_apply_it() {
    let dir = TempDir::new("adapter-cli");
    let (base, other) = (base(&dir, "base.trit", 9), base(&dir, "other.trit", 10));
    let data = data(&dir);
    let (model_dir, adapter) = (dir.file("tuned"), dir.file("lora/a.safetensors"));
    let path = |p: &Path| p.to_str().unwrap().to_string();
    let (base_arg, data_arg, adapter_arg) = (path(&base), path(&data), path(&adapter));
    let finetune = ["finetune", "-m", &base_arg, "--sft", &data_arg, "--targets", "all", "--rank", "4", "--lr", "1e-2"];
    let schedule = ["--steps", "3", "--eval-every", "0", "--save-every", "2", "--val-fraction", "0"];
    let run = |out: &[&str]| trit_ok(1, &[&finetune[..], &schedule, out].concat());

    // Seeded on one thread, the two runs train the same adapter; the one
    // with --adapter-out saves it alone, after step 2 and at the end.
    run(&["-o", &path(&model_dir)]);
    let stdout = run(&["--adapter-out", &adapter_arg]);
    assert_eq!(stdout.matches("saved adapter").count(), 2, "{stdout}");
    assert!(!stdout.contains("exported"), "{stdout}");
    let tuned = model_dir.join("model.trit");
    assert_eq!(outputs(&load(&base, Some(&adapter)).unwrap()), outputs(&load(&tuned, None).unwrap()));

    // generate, perplexity and bench take --adapter.
    let generate = |model: &Path, extra: &[&str]| {
        let args = ["generate", "-m", &path(model), "-p", "color?", "-n", "8", "--temp", "0"];
        trit_ok(1, &[&args[..], extra].concat())
    };
    assert_eq!(generate(&base, &["--adapter", &adapter_arg]), generate(&tuned, &[]));
    let perplexity = |model: &Path, extra: &[&str]| {
        let out = trit_ok(1, &[&["perplexity", "-m", &path(model), "--text", &data_arg, "--seq-len", "16"][..], extra].concat());
        out.split(" | ").take(3).collect::<Vec<_>>().join(" | ")
    };
    assert_eq!(perplexity(&base, &["--adapter", &adapter_arg]), perplexity(&tuned, &[]));
    let bench = ["bench", "-m", &base_arg, "--adapter", &adapter_arg, "--no-kernels", "--prompt-tokens", "4", "--gen-tokens", "2"];
    let greedy = trit_ok(1, &bench);
    assert!(greedy.contains("LoRA rank 4, alpha 16 on all projections") && greedy.lines().any(|l| l == "  sampling: greedy"), "{greedy}");
    // --sampled times the sampler of `trit improve` too, here with samples decoded together.
    let sampled = trit_ok(1, &[&bench[..], &["--samples", "2", "--sampled"]].concat());
    assert!(sampled.lines().any(|l| l == "  sampling: temperature 0.7, top-p 0.95, min-p 0.05, seed 0"), "{sampled}");
    assert!(sampled.lines().any(|l| l.contains("decode:") && l.ends_with("in 2 samples")), "{sampled}");
    // (chat and serve: see `chat_and_serve_apply_adapters`)

    // Applied to another base, the adapter is refused.
    let (failed, err) = failure(trit(1, &["generate", "-m", &path(&other), "--adapter", &adapter_arg, "-p", "x", "-n", "1"]));
    assert!(failed && err.contains("was trained on another base model"), "{err}");

    // Fine-tuning with --adapter trains it further, in its own settings.
    let further = dir.file("further.safetensors");
    let stdout = trit_ok(
        1,
        &[&finetune[..3], &["--adapter", &adapter_arg, "--sft", &data_arg, "--adapter-out", &path(&further)], &schedule].concat(),
    );
    assert!(stdout.contains("LoRA rank 4, alpha 16 on all projections"), "{stdout}");
    let (first, next) = (load_adapter(&adapter).unwrap(), load_adapter(&further).unwrap());
    assert_eq!((first.config(), first.base_fingerprint()), (next.config(), next.base_fingerprint()));
    assert_ne!(outputs(&load(&base, Some(&further)).unwrap()), outputs(&load(&base, Some(&adapter)).unwrap()));
    let (failed, err) = failure(trit(1, &[&finetune[..], &["--adapter", &adapter_arg]].concat()));
    assert!(failed && err.contains("cannot be used with"), "{err}");
}

#[test]
fn adapters_trained_without_the_vision_tower_apply_to_the_whole_model() {
    let dir = TempDir::new("adapter-vision");
    let vlm = dir.file("vlm.trit");
    export_random(&vlm, tiny_vision_config(false), 14);
    // `trit finetune` leaves the vision tower out.
    let text_only = |opts: LoadOptions| load_model(&vlm, &LoadOptions { no_vision: true, ..opts }).unwrap().model;
    let lora = LoraConfig { rank: 4, alpha: 8.0, targets: Vec::new(), layers: None };
    let trained = text_only(LoadOptions { lora: Some(lora), ..Default::default() });
    randomize_b(&trained, 0.05);
    let adapter = dir.file("a.safetensors");
    save_adapter(&adapter, &trained, DType::F16).unwrap();

    let whole = load(&vlm, Some(&adapter)).unwrap();
    assert!(whole.vision().is_some() && trained.vision().is_none());
    assert_eq!(outputs(&whole), outputs(&text_only(LoadOptions { adapter: Some(adapter), ..Default::default() })));
    assert_ne!(outputs(&whole).0, outputs(&load(&vlm, None).unwrap()).0, "the adapter changes the model");
}

#[test]
fn chat_and_serve_apply_adapters() {
    let dir = TempDir::new("adapter-chat-serve");
    let base = base(&dir, "base.trit", 13);
    // B large enough for the greedy replies to differ from those of the base.
    let model = adapted(&base, 1.0);
    let (adapter, tuned) = (dir.file("a.safetensors"), dir.file("tuned.trit"));
    save_adapter(&adapter, &model, ExportOptions::DEFAULT_DENSE_DTYPE).unwrap();
    export_trit(&tuned, &model, Some(&qwen_like_tokenizer()), &ExportOptions::default()).unwrap();
    let [base_arg, adapter_arg, tuned_arg] = [&base, &adapter, &tuned].map(|p| p.to_str().unwrap().to_string());
    let with_adapter = [&base_arg[..], "--adapter", &adapter_arg];

    let chat = |model: &[&str]| trit_ok_with_input(1, &[&["chat", "-n", "8", "--temp", "0", "-m"][..], model].concat(), "color?\nsize?\n");
    assert_eq!(chat(&with_adapter), chat(&[&tuned_arg]));
    assert_ne!(chat(&[&base_arg]), chat(&[&tuned_arg]));
    let reply = |model: &[&str]| {
        let server = Served::start(1, &[&["-m"][..], model].concat());
        let request = json!({"messages": [{"role": "user", "content": "color?"}], "max_tokens": 8, "temperature": 0});
        let body = post(server.addr, "/v1/chat/completions", &request).json();
        body["choices"][0]["message"]["content"].as_str().unwrap_or_else(|| panic!("no reply: {body}")).to_string()
    };
    assert_eq!(reply(&with_adapter), reply(&[&tuned_arg]));
    assert_ne!(reply(&[&base_arg]), reply(&[&tuned_arg]));
}

/// `base` exported to `dir/tuned.trit` with adapters of rank 8 on
/// q/k/v/o_proj, and an adapter of rank 16 on every projection of it in
/// `dir/a.safetensors`.
fn tuned_and_adapter(dir: &TempDir, base: &Path) -> (PathBuf, PathBuf) {
    let stored = load_model(base, &LoadOptions { lora: Some(LoraConfig::default()), ..Default::default() }).unwrap().model;
    let tuned = dir.file("tuned.trit");
    export_trit(&tuned, &stored, Some(&qwen_like_tokenizer()), &ExportOptions::default()).unwrap();
    (tuned, adapter_file(dir, base, 0.05, DType::F16))
}

#[test]
fn finetune_trains_an_adapter_further_on_a_base_that_stores_others() {
    let dir = TempDir::new("adapter-warm-start");
    let base = base(&dir, "base.trit", 11);
    let data = data(&dir);
    let (tuned, adapter) = tuned_and_adapter(&dir, &base);
    let further = dir.file("further.safetensors");

    // Without a learning rate, training it further saves it unchanged: it
    // starts from the adapter's tensors, not from those of the base.
    let [tuned_arg, data_arg, adapter_arg, further_arg] = [&tuned, &data, &adapter, &further].map(|p| p.to_str().unwrap().to_string());
    let args = ["--adapter", &adapter_arg, "--adapter-out", &further_arg, "--lr", "0", "--min-lr", "0"];
    let stdout = trit_ok(1, &[&finetune_args(&tuned_arg, &data_arg, "2")[..], &args].concat());
    assert!(stdout.contains("LoRA rank 16, alpha 32 on all projections"), "{stdout}");
    let (first, next) = (load_adapter(&adapter).unwrap(), load_adapter(&further).unwrap());
    assert_eq!((first.config(), first.base_fingerprint()), (next.config(), next.base_fingerprint()));
    assert_eq!(outputs(&load(&tuned, Some(&further)).unwrap()), outputs(&load(&base, Some(&adapter)).unwrap()));
}

#[test]
fn finetune_resumes_an_adapter_on_a_base_that_stores_others() {
    let dir = TempDir::new("adapter-resume");
    let (base, other) = (base(&dir, "base.trit", 15), base(&dir, "other.trit", 16));
    let (tuned, adapter) = tuned_and_adapter(&dir, &base);
    let run = dir.file("run");
    let [tuned_arg, other_arg, data_arg, adapter_arg, run_arg] = [&tuned, &other, &data(&dir), &adapter, &run].map(|p| arg(p));
    let checkpoint = arg(&run.join("checkpoint.safetensors"));
    let (saves, resume) = (["-o", &run_arg, "--save-every", "1"], ["--resume", &checkpoint]);

    // Two steps of the adapter, which replaces those the base stores, then
    // two more from the checkpoint of its adapters, on the same base.
    trit_ok(1, &[&finetune_args(&tuned_arg, &data_arg, "2")[..], &saves, &["--adapter", &adapter_arg]].concat());
    let stdout = trit_ok(1, &[&finetune_args(&tuned_arg, &data_arg, "4")[..], &saves, &resume].concat());
    assert!(stdout.contains(&format!("resuming {checkpoint} at step 2")), "{stdout}");
    assert!(stdout.contains("LoRA rank 16, alpha 32 on all projections"), "{stdout}");
    assert_eq!(logged(&stdout, "step", "loss").len(), 2, "{stdout}");
    // Not on another one.
    let (failed, err) = failure(trit(1, &[&finetune_args(&other_arg, &data_arg, "4")[..], &saves, &resume].concat()));
    assert!(failed && err.contains("was fine-tuned on another base model"), "{err}");
}

#[test]
fn finetune_refuses_an_adapter_out_it_cannot_write_before_training() {
    let dir = TempDir::new("adapter-out-unwritable");
    let base = base(&dir, "base.trit", 12);
    let data = data(&dir);
    let taken = dir.file("taken");
    std::fs::create_dir_all(&taken).unwrap();
    let [base_arg, data_arg, taken_arg] = [&base, &data, &taken].map(|p| p.to_str().unwrap().to_string());
    let out = trit(1, &[&finetune_args(&base_arg, &data_arg, "2")[..], &["--adapter-out", &taken_arg]].concat());
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let (failed, err) = failure(out);
    assert!(failed && err.contains("is a directory"), "{err}");
    assert!(logged(&stdout, "step", "loss").is_empty(), "trained before failing: {stdout}");
}
