//! LoRA adapter files on tiny random `.trit` models: a base with an adapter
//! computes bit for bit what the adapted model exported as one `.trit` file
//! does, an adapter whose `B` is zero changes nothing, adapters of other
//! bases are refused and those trained without a vision tower apply with
//! it. `trit finetune --adapter-out` writes the adapter alone, `--adapter`
//! applies it in the inference commands and trains it further.

mod common;

use std::path::{Path, PathBuf};

use common::cli::{failure, logged, trit, trit_ok, trit_ok_with_input, Served};
use common::models::{export_random, logits, qwen_like_tokenizer, tiny_chat_config, PROBE};
use common::server::post;
use serde_json::json;
use trit::data::Tokens;
use trit::dtype::DType;
use trit::io::{export_trit, load_adapter, load_model, save_adapter, ExportOptions, LoadOptions};
use trit::nn::names::LORA_B;
use trit::prelude::*;
use trit::testing::{tiny_vision_config, TempDir};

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

/// Draw the values of the `B` of every adapter of `model` with standard
/// deviation `std` (fresh adapters, whose `B` is zero, change nothing).
fn randomize_b(model: &Transformer, std: f32) {
    for (_, b) in model.named_parameters().into_iter().filter(|(name, _)| name.ends_with(LORA_B)) {
        b.copy_(&Tensor::randn(b.dims().to_vec()).mul_scalar(std)).unwrap();
    }
}

/// The model at `base` with rank-16 adapters on every projection, the
/// values of their `B` drawn with standard deviation `b_std` (0: fresh
/// adapters).
fn adapted(base: &Path, b_std: f32) -> Transformer {
    let lora = LoraConfig { rank: 16, alpha: 32.0, targets: Vec::new(), layers: None };
    let model = load_model(base, &LoadOptions { lora: Some(lora), ..Default::default() }).unwrap().model;
    if b_std > 0.0 {
        randomize_b(&model, b_std);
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
    let adapter = dir.file("fresh.safetensors");
    save_adapter(&adapter, &adapted(&base, 0.0), DType::F32).unwrap();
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
    let model = adapted(&base, 0.05);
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
    let err = load_model(&base, &LoadOptions { train_adapter: true, ..Default::default() }).err().unwrap().to_string();
    assert!(err.contains("no adapter to train"), "{err}");
}

/// Every reply is decided by the question it answers.
const DATA: &str = r#"{"messages": [{"role": "user", "content": "color?"}, {"role": "assistant", "content": "red"}]}
{"messages": [{"role": "user", "content": "size?"}, {"role": "assistant", "content": "big"}]}
{"prompt": "Q: day?\nA:", "completion": " sun<|im_end|>"}
"#;

#[test]
fn finetune_writes_the_adapter_alone_and_the_commands_apply_it() {
    let dir = TempDir::new("adapter-cli");
    let (base, other) = (base(&dir, "base.trit", 9), base(&dir, "other.trit", 10));
    let data = dir.file("train.jsonl");
    std::fs::write(&data, DATA).unwrap();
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
    assert!(trit_ok(1, &bench).contains("LoRA rank 4, alpha 16 on all projections"));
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

/// Arguments of a `trit finetune` run of `steps` steps on `data` that only
/// saves at its end.
fn finetune_args<'a>(model: &'a str, data: &'a str, steps: &'a str) -> Vec<&'a str> {
    vec!["finetune", "-m", model, "--sft", data, "--steps", steps, "--eval-every", "0", "--val-fraction", "0", "--log-every", "1"]
}

#[test]
fn finetune_trains_an_adapter_further_on_a_base_that_stores_others() {
    let dir = TempDir::new("adapter-warm-start");
    let base = base(&dir, "base.trit", 11);
    let data = dir.file("train.jsonl");
    std::fs::write(&data, DATA).unwrap();
    // The base exported with adapters of rank 8 on q/k/v/o_proj, and an
    // adapter of rank 16 on every projection of it.
    let stored = load_model(&base, &LoadOptions { lora: Some(LoraConfig::default()), ..Default::default() }).unwrap().model;
    let tuned = dir.file("tuned.trit");
    export_trit(&tuned, &stored, Some(&qwen_like_tokenizer()), &ExportOptions::default()).unwrap();
    let (adapter, further) = (dir.file("a.safetensors"), dir.file("further.safetensors"));
    save_adapter(&adapter, &adapted(&base, 0.05), DType::F16).unwrap();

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
fn finetune_refuses_an_adapter_out_it_cannot_write_before_training() {
    let dir = TempDir::new("adapter-out-unwritable");
    let base = base(&dir, "base.trit", 12);
    let data = dir.file("train.jsonl");
    std::fs::write(&data, DATA).unwrap();
    let taken = dir.file("taken");
    std::fs::create_dir_all(&taken).unwrap();
    let [base_arg, data_arg, taken_arg] = [&base, &data, &taken].map(|p| p.to_str().unwrap().to_string());
    let out = trit(1, &[&finetune_args(&base_arg, &data_arg, "2")[..], &["--adapter-out", &taken_arg]].concat());
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let (failed, err) = failure(out);
    assert!(failed && err.contains("is a directory"), "{err}");
    assert!(logged(&stdout, "step", "loss").is_empty(), "trained before failing: {stdout}");
}
