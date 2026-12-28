//! Cross-module scenarios: export/import round trips of `.trit` files and
//! checkpoints, corruption detection, LoRA on packed weights, generation
//! from an exported model, the logs of a seeded `trit train` run and the
//! JSON report of `trit bench`.
//!
//! HuggingFace and sidecar imports are in `end_to_end_import`, model
//! architectures in `end_to_end_architectures`.

mod common;

use common::cli::{logged, trit_ok};
use common::models::{assert_same_logits, lossless, tiny_config};
use trit::data::{write_token_file, Batch, DataLoader, TokenDataset};
use trit::dtype::DType;
use trit::io::{export_trit, load_model, Checkpoint, ExportOptions, LoadOptions, ModelFormat, TritFile};
use trit::nn::{LoraConfig, Module};
use trit::optim::{AdamW, AdamWConfig, ConstantLr, Optimizer};
use trit::prelude::*;
use trit::quant::TernaryLayout;
use trit::testing::TempDir;
use trit::train::{evaluate, TrainerConfig};

/// One optimiser step on `batch`.
fn sgd_step(model: &Transformer, opt: &mut dyn Optimizer, batch: &Batch) {
    opt.zero_grad();
    model.loss(batch).backward();
    opt.step();
}

#[test]
fn trit_export_reproduces_latent_model() {
    let dir = TempDir::new("export");
    manual_seed(1);
    let mut cfg = tiny_config(40);
    cfg.tie_embeddings = false;
    let model = Transformer::new(cfg).unwrap();
    let tok: AnyTokenizer = CharTokenizer::from_text("abcdefghijklmnopqrstuvwxyz .,").into();
    let path = dir.file("m.trit");
    let opts = lossless();
    let summary = export_trit(&path, &model, Some(&tok), &opts).unwrap();
    assert_eq!(summary.ternary_tensors, 14);

    let loaded = load_model(&path, &LoadOptions::default()).unwrap();
    assert_eq!(loaded.format, ModelFormat::Trit);
    assert_eq!(loaded.model.named_buffers().len(), 14);
    assert_eq!(loaded.tokenizer.unwrap().encode("abc"), tok.encode("abc"));
    assert_same_logits(&loaded.model, &model, 1e-3);

    // Packed models re-export losslessly.
    let again = dir.file("again.trit");
    export_trit(&again, &loaded.model, None, &opts).unwrap();
    let reloaded = TritFile::open(&again).unwrap().to_model().unwrap();
    assert_same_logits(&reloaded, &loaded.model, 1e-6);
}

#[test]
fn corrupted_trit_file_is_rejected() {
    let dir = TempDir::new("corrupt");
    manual_seed(2);
    let model = Transformer::new(tiny_config(20)).unwrap();
    for layout in [TernaryLayout::Planar2, TernaryLayout::OneHot3] {
        let path = dir.file("m.trit");
        export_trit(&path, &model, None, &ExportOptions { ternary_layout: layout, ..Default::default() }).unwrap();
        let file = TritFile::open(&path).unwrap();
        let name = file.tensors().iter().find(|(_, r)| r.dtype == layout.dtype()).map(|(n, _)| n.clone()).unwrap();
        let range = file.data_range(&name).unwrap();
        drop(file);

        let mut bytes = std::fs::read(&path).unwrap();
        bytes[range.start + 3] ^= 0b0000_0100;
        std::fs::write(&path, &bytes).unwrap();
        let err = TritFile::open(&path).err().expect("corruption must be detected").to_string();
        assert!(err.contains(&name) && err.contains("checksum mismatch"), "{layout:?}: {err}");
    }
}

#[test]
fn trit_versions_are_checked() {
    let dir = TempDir::new("versions");
    manual_seed(3);
    let path = dir.file("m.trit");
    let opts = ExportOptions { ternary_layout: TernaryLayout::OneHot3, ..Default::default() };
    export_trit(&path, &Transformer::new(tiny_config(20)).unwrap(), None, &opts).unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    for (version, ok) in [(trit::io::MIN_VERSION, true), (trit::io::VERSION + 1, false)] {
        bytes[4..8].copy_from_slice(&version.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(TritFile::open(&path).is_ok(), ok, "version {version}");
    }
}

#[test]
fn export_refuses_dense_dtypes_that_are_not_floats() {
    let dir = TempDir::new("dense-dtype");
    let model = Transformer::new(tiny_config(20)).unwrap();
    let path = dir.file("m.trit");
    for dtype in [DType::Q8, DType::Ternary2, DType::Ternary3] {
        // An error, not a panic, and nothing written.
        let err = export_trit(&path, &model, None, &ExportOptions { dense_dtype: dtype, ..Default::default() }).unwrap_err();
        assert!(matches!(err, TritError::Config(_)) && err.to_string().contains("f16, bf16 or f32"), "{dtype}: {err}");
        assert!(!path.exists(), "{dtype}");
    }
}

#[test]
fn archival_and_compute_layouts_load_identically() {
    let dir = TempDir::new("layouts");
    manual_seed(7);
    let model = Transformer::new(tiny_config(30)).unwrap();
    let load = |layout: TernaryLayout| {
        let path = dir.file(&format!("{layout:?}.trit"));
        export_trit(&path, &model, None, &ExportOptions { ternary_layout: layout, ..lossless() }).unwrap();
        load_model(&path, &LoadOptions::default()).unwrap().model
    };
    let archival = load(TernaryLayout::OneHot3);
    let compute = load(TernaryLayout::Planar2);
    assert_same_logits(&archival, &compute, 1e-6);
    assert_same_logits(&compute, &model, 1e-3);
    // Loaded weights always use the compute layout.
    assert!(archival.named_buffers().iter().all(|(_, b)| match b {
        trit::nn::Buffer::Packed(p) => p.layout() == TernaryLayout::COMPUTE,
        _ => true,
    }));
}

#[test]
fn checkpoint_roundtrip_and_resume() {
    let dir = TempDir::new("ckpt");
    manual_seed(3);
    let model = Transformer::new(tiny_config(16)).unwrap();
    let data: Vec<u32> = (0..600).map(|i| (i * 7 % 13) as u32).collect();
    let mut loader = DataLoader::new(TokenDataset::from_tokens(data, 16), 4);
    let mut opt = AdamW::from_params(model.named_parameters(), AdamWConfig::default());
    for _ in 0..3 {
        sgd_step(&model, &mut opt, &loader.next_batch::<Batch>().unwrap());
    }
    let path = dir.file("c.safetensors");
    Checkpoint::save(&path, &model, Some(&opt), opt.steps(), None).unwrap();

    let ckpt = Checkpoint::open(&path).unwrap();
    assert_eq!(ckpt.step(), 3);
    let loaded = load_model(&path, &LoadOptions { trainable: true, ..Default::default() }).unwrap();
    assert_same_logits(&loaded.model, &model, 0.0);
    let mut resumed = AdamW::from_params(loaded.model.named_parameters(), AdamWConfig::default());
    resumed.load_state_dict(&ckpt.optimizer_state().unwrap().unwrap()).unwrap();
    assert_eq!(resumed.steps(), 3);

    // One more identical step on both copies keeps them identical.
    let b = loader.next_batch::<Batch>().unwrap();
    sgd_step(&model, &mut opt, &b);
    sgd_step(&loaded.model, &mut resumed, &b);
    assert_same_logits(&loaded.model, &model, 1e-6);
}

/// An 8-bit embedding table and output head stay close to the 16-bit ones and
/// survive a round trip through `.trit`.
#[test]
fn q8_head_export() {
    let dir = TempDir::new("q8");
    manual_seed(31);
    let mut cfg = tiny_config(40);
    cfg.tie_embeddings = false;
    let model = Transformer::new(cfg).unwrap();
    let f16 = dir.file("f16.trit");
    export_trit(&f16, &model, None, &ExportOptions::default()).unwrap();
    let q8 = dir.file("q8.trit");
    export_trit(&q8, &model, None, &ExportOptions { head_dtype: Some(DType::Q8), ..Default::default() }).unwrap();
    let (a, b) = (load_model(&f16, &LoadOptions::default()).unwrap().model, load_model(&q8, &LoadOptions::default()).unwrap().model);
    let kinds: Vec<&str> = b
        .named_buffers()
        .iter()
        .filter_map(|(n, b)| matches!(b, trit::nn::Buffer::Q8(_)).then_some(n.as_str()))
        .collect::<Vec<_>>()
        .into_iter()
        .map(|_| "q8")
        .collect();
    assert_eq!(kinds.len(), 2, "embedding and lm_head are 8-bit");
    assert_same_logits(&a, &b, 0.05);
    // Re-exporting keeps the 8-bit tensors as they are.
    let again = dir.file("again.trit");
    export_trit(&again, &b, None, &ExportOptions::default()).unwrap();
    assert_same_logits(&load_model(&again, &LoadOptions::default()).unwrap().model, &b, 0.0);
}

/// A random two-layer model exported as `base.trit` in `dir`, with a tied
/// embedding of the scale a pretrained model would have (one of std 0.02
/// bounds tied logits to ±0.6).
fn packed_base(dir: &TempDir, seed: u64) -> std::path::PathBuf {
    manual_seed(seed);
    let base = Transformer::new(tiny_config(12)).unwrap();
    let emb = base.state_dict()["embed_tokens.weight"].clone();
    emb.data_mut().iter_mut().for_each(|v| *v *= 25.0);
    let base_path = dir.file("base.trit");
    export_trit(&base_path, &base, None, &lossless()).unwrap();
    base_path
}

/// Training data of a repeating pattern, in batches of 8 windows of 16 tokens.
fn pattern_loader() -> DataLoader<TokenDataset> {
    let data: Vec<u32> = (0..800).map(|i| [2, 7, 7, 3][i % 4]).collect();
    DataLoader::new(TokenDataset::from_tokens(data, 16).with_stride(3), 8).shuffle(1)
}

#[test]
fn lora_finetuning_on_packed_base() {
    let dir = TempDir::new("lora");
    let base_path = packed_base(&dir, 5);

    let lora = LoraConfig { rank: 4, alpha: 8.0, targets: vec![], layers: None };
    let model = load_model(&base_path, &LoadOptions { lora: Some(lora), ..Default::default() }).unwrap().model;
    model.freeze_except(&LoraConfig::is_adapter_param);
    let trainable: Vec<String> = model.trainable_parameters().into_iter().map(|(n, _)| n).collect();
    assert_eq!(trainable.len(), 2 * 7 * 2);
    assert!(trainable.iter().all(|n| LoraConfig::is_adapter_param(n)));
    // Zero-initialised B: the adapted model starts exactly at the base.
    let packed_base = load_model(&base_path, &LoadOptions::default()).unwrap().model;
    assert_same_logits(&model, &packed_base, 1e-6);

    let mut train = pattern_loader();
    let before = evaluate(&model, &mut train, 4, 0).loss;
    let opt = AdamW::from_params(model.trainable_parameters(), AdamWConfig { lr: 1e-2, weight_decay: 0.0, ..Default::default() });
    let mut trainer = Trainer::new(
        &model,
        Box::new(opt),
        Box::new(ConstantLr(2e-2)),
        TrainerConfig { max_steps: 150, log_every: 0, ..Default::default() },
    );
    trainer.fit(&mut train, None, |_| {}).unwrap();
    let after = evaluate(&model, &mut train, 4, 0).loss;
    assert!(after < 0.6 * before, "LoRA did not learn: {before} -> {after}");

    let tuned_path = dir.file("tuned.trit");
    export_trit(&tuned_path, &model, None, &lossless()).unwrap();
    let tuned = load_model(&tuned_path, &LoadOptions::default()).unwrap().model;
    assert!(tuned.config().lora.is_some());
    assert_same_logits(&tuned, &model, 1e-5);
}

#[test]
fn lora_on_upper_layers_of_packed_base() {
    let dir = TempDir::new("lora-layers");
    let base_path = packed_base(&dir, 6);
    let lora = LoraConfig { rank: 4, alpha: 8.0, targets: vec![], layers: Some("1..".parse().unwrap()) };
    let model = load_model(&base_path, &LoadOptions { lora: Some(lora.clone()), ..Default::default() }).unwrap().model;
    model.freeze_except(&LoraConfig::is_adapter_param);
    let trainable: Vec<String> = model.trainable_parameters().into_iter().map(|(n, _)| n).collect();
    assert_eq!(trainable.len(), 7 * 2);
    assert!(trainable.iter().all(|n| n.starts_with("layers.1.") && LoraConfig::is_adapter_param(n)), "{trainable:?}");

    let mut train = pattern_loader();
    let before = evaluate(&model, &mut train, 4, 0).loss;
    let opt = AdamW::from_params(model.trainable_parameters(), AdamWConfig { lr: 1e-2, weight_decay: 0.0, ..Default::default() });
    let tc = TrainerConfig { max_steps: 40, log_every: 0, ..Default::default() };
    Trainer::new(&model, Box::new(opt), Box::new(ConstantLr(2e-2)), tc).fit(&mut train, None, |_| {}).unwrap();
    let after = evaluate(&model, &mut train, 4, 0).loss;
    assert!(after < before, "LoRA on the upper layer did not learn: {before} -> {after}");

    // The range is part of the exported config.
    let tuned_path = dir.file("tuned.trit");
    export_trit(&tuned_path, &model, None, &lossless()).unwrap();
    let tuned = load_model(&tuned_path, &LoadOptions::default()).unwrap().model;
    assert_eq!(tuned.config().lora.as_ref(), Some(&lora));
    assert_same_logits(&tuned, &model, 1e-5);
    let wrong = LoraConfig { layers: Some("2..".parse().unwrap()), ..lora };
    assert!(load_model(&base_path, &LoadOptions { lora: Some(wrong), ..Default::default() }).is_err(), "a range past the last layer");
}

#[test]
fn generator_streams_from_exported_model() {
    let dir = TempDir::new("gen");
    manual_seed(6);
    let tok = BpeTokenizer::train(["hello world hello trit world"], 270, 1);
    let model = Transformer::new(tiny_config(tok.vocab_size())).unwrap();
    let path = dir.file("g.trit");
    export_trit(&path, &model, Some(&tok.clone().into()), &ExportOptions::default()).unwrap();
    let loaded = load_model(&path, &LoadOptions::default()).unwrap();
    let tok = loaded.tokenizer.unwrap();
    let mut gen = Generator::new(&loaded.model, 64).unwrap();
    let cfg = GenerationConfig {
        max_new_tokens: 10,
        sampling: SamplingConfig { seed: Some(1), ..Default::default() },
        eos_id: None,
        stop_tokens: vec![],
        checkpoint_before: None,
        logprobs: None,
    };
    let mut seen = 0;
    let out = gen
        .generate(&tok.encode("hello"), &cfg, |_| {
            seen += 1;
            true
        })
        .unwrap();
    assert_eq!(out.tokens.len(), 10);
    assert_eq!(seen, 10);
    assert!(out.stats.decode_tokens_per_sec() > 0.0);
}

/// Step losses and gradient norms, then evaluation losses, that `trit -t 1
/// train` logs for the run of `trit_train_logs_its_seeded_curve`, recorded
/// before it learnt to train on fine-tuning examples.
const TRAIN_CLI_STEPS: [(f32, f32); 6] =
    [(4.0577, 2.739), (3.7284, 2.522), (3.3549, 2.171), (3.2038, 2.555), (3.0227, 3.780), (2.8322, 3.851)];
const TRAIN_CLI_EVALS: [f32; 2] = [3.2543, 2.8159];

#[test]
fn trit_train_logs_its_seeded_curve() {
    let dir = TempDir::new("train-cli");
    let (data, out) = (dir.file("tokens.bin"), dir.file("run"));
    write_token_file(&data, &(0..4000u32).map(|i| (i * 7 + i / 5 + i / 31) % 50).collect::<Vec<_>>()).unwrap();
    let (data, out) = (data.to_str().unwrap(), out.to_str().unwrap());
    let schedule = ["--steps", "6", "--warmup", "2", "-b", "4", "--grad-accum", "2", "--seq-len", "32", "--log-every", "1"];
    let evals = ["--eval-every", "3", "--eval-batches", "2", "--save-every", "0"];
    let stdout = trit_ok(1, &[&["train", "--data", data, "--preset", "tiny", "-o", out][..], &schedule, &evals].concat());
    assert!(stdout.contains("data: 118 train / 6 val sequences of 32 tokens, batch 4×2 (accum)"), "{stdout}");
    // The run carries a difference of one unit in the last place, such as
    // between macOS's math library and glibc, to the later steps: moving the
    // peak learning rate by 1 to 32 units in the last place moves the logged
    // losses by up to 1.1e-3 of their values and the gradient norms by up to
    // 3.5e-2, so they are compared to 3e-3 and 7e-2 of the recorded values.
    let close =
        |got: &[f32], want: &[f32], tol: f32| got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() <= tol * b.abs());
    let (losses, norms): (Vec<f32>, Vec<f32>) = TRAIN_CLI_STEPS.into_iter().unzip();
    assert!(close(&logged(&stdout, "step", "loss"), &losses, 3e-3), "{stdout}");
    assert!(close(&logged(&stdout, "step", "grad"), &norms, 7e-2), "{stdout}");
    assert!(close(&logged(&stdout, "eval", "loss"), &TRAIN_CLI_EVALS, 3e-3), "{stdout}");
}

/// `trit bench --repeat 3 --json` prints one JSON object on standard
/// output: the spread of the speeds of three generations.
#[test]
fn bench_json_reports_the_spread_of_repeated_runs() {
    let args = ["bench", "--no-kernels", "--preset", "tiny", "--prompt-tokens", "8", "--gen-tokens", "4", "--repeat", "3", "--json"];
    let stdout = trit_ok(1, &args);
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("{e}: {stdout}"));
    assert_eq!(
        (report["runs"].as_u64(), report["prompt_tokens"].as_u64(), report["generated_tokens"].as_u64()),
        (Some(3), Some(8), Some(4))
    );
    for speed in ["prefill_tokens_per_sec", "decode_tokens_per_sec"] {
        let get = |k: &str| report[speed][k].as_f64().unwrap_or_else(|| panic!("{speed}.{k}: {stdout}"));
        assert!(0.0 < get("min") && get("min") <= get("median") && get("median") <= get("max"), "{stdout}");
    }
}
