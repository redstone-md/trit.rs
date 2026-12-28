//! Training runs: LoRA targets that must exist and trained adapters that
//! must not be dropped, checkpoints that continue a run at its step, data
//! position and dropout masks up to its total steps, and adapter-only
//! checkpoints of fine-tunes on packed bases.

mod common;

use std::path::Path;

use common::cli::{failure, trit};
use common::models::{assert_same_logits, lossless, tiny_config};
use trit::data::{write_token_file, DataLoader, TokenDataset};
use trit::io::{export_trit, load_model, Checkpoint, LoadOptions};
use trit::nn::{LoraConfig, Module};
use trit::optim::{AdamW, AdamWConfig, ConstantLr, Optimizer};
use trit::prelude::*;
use trit::testing::TempDir;
use trit::train::{TrainEvent, Trainer, TrainerConfig};

const VOCAB: usize = 13;

/// 56 shuffled windows in batches of 4: 14 batches per epoch.
fn loader() -> DataLoader<TokenDataset> {
    let tokens: Vec<u32> = (0..900).map(|i| ((i * 7 + i / 5) % VOCAB) as u32).collect();
    DataLoader::new(TokenDataset::from_tokens(tokens, 16), 4).shuffle(9)
}

fn adamw(params: Vec<(String, Tensor)>) -> AdamW {
    AdamW::for_model(params, AdamWConfig { lr: 3e-3, weight_decay: 0.0, ..Default::default() })
}

/// Train until step `max_steps`, saving a checkpoint at step `save.0`;
/// returns the loss of every step.
fn run(
    model: &Transformer,
    optimizer: AdamW,
    train: &mut DataLoader<TokenDataset>,
    max_steps: u64,
    save: Option<(u64, &Path)>,
) -> Vec<(u64, f32)> {
    run_seeded(model, optimizer, train, max_steps, save, None)
}

/// [`run`] with the [`TrainerConfig::seed`] `seed`.
fn run_seeded(
    model: &Transformer,
    optimizer: AdamW,
    train: &mut DataLoader<TokenDataset>,
    max_steps: u64,
    save: Option<(u64, &Path)>,
    seed: Option<u64>,
) -> Vec<(u64, f32)> {
    let cfg = TrainerConfig { max_steps, log_every: 1, save_every: save.map_or(0, |(at, _)| at), seed, ..Default::default() };
    let mut trainer = Trainer::new(model, Box::new(optimizer), Box::new(ConstantLr(3e-3)), cfg);
    let mut losses = Vec::new();
    trainer
        .fit(train, None, |e| match e {
            TrainEvent::Log(s) => losses.push((s.step, s.loss)),
            TrainEvent::Save { step, optimizer, data, .. } => {
                if let Some((_, path)) = save.filter(|(at, _)| *at == step) {
                    Checkpoint::save_training(path, model, Some(optimizer), step, Some(&data), None).unwrap();
                }
            }
            TrainEvent::Eval(_) => {}
        })
        .unwrap();
    losses
}

#[test]
fn resumed_run_continues_where_it_stopped() {
    let dir = TempDir::new("resume");
    let path = dir.file("c.safetensors");
    manual_seed(4);
    let model = Transformer::new(tiny_config(VOCAB)).unwrap();
    // The checkpoint at step 16 is two batches into the second epoch.
    let full = run(&model, adamw(model.named_parameters()), &mut loader(), 24, Some((16, &path)));

    let ckpt = Checkpoint::open(&path).unwrap();
    let state = ckpt.training_state().unwrap();
    let data = state.data.expect("data position saved");
    assert_eq!((state.step, data.epoch, data.cursor), (16, 1, 8));
    let resumed = load_model(&path, &LoadOptions { trainable: true, ..Default::default() }).unwrap().model;
    let mut opt = adamw(resumed.named_parameters());
    assert!(state.restore_optimizer(&mut opt).unwrap());
    let mut train = loader();
    train.seek(&data).unwrap();
    let rest = run(&resumed, opt, &mut train, 24, None);

    // The same batches, weights and moments give the same losses.
    assert_eq!(rest.len(), 8);
    for ((step, loss), (step_full, loss_full)) in rest.iter().zip(&full[16..]) {
        assert_eq!(step, step_full);
        assert!((loss - loss_full).abs() < 1e-4, "step {step}: {loss} vs {loss_full}");
    }
}

/// With dropout, the masks of a step derive from the seed and the step: two
/// steps resumed after two are the last two of four, bit for bit.
#[test]
fn resumed_run_with_dropout_draws_the_same_masks() {
    let dir = TempDir::new("resume-dropout");
    let path = dir.file("c.safetensors");
    manual_seed(3);
    let mut cfg = tiny_config(VOCAB);
    cfg.dropout = 0.3;
    let model = Transformer::new(cfg).unwrap();
    let full = run_seeded(&model, adamw(model.named_parameters()), &mut loader(), 4, Some((2, &path)), Some(11));

    // Whatever the generator drew in between.
    manual_seed(99);
    let state = Checkpoint::open(&path).unwrap().training_state().unwrap();
    let resumed = load_model(&path, &LoadOptions { trainable: true, ..Default::default() }).unwrap().model;
    let mut opt = adamw(resumed.named_parameters());
    assert!(state.restore_optimizer(&mut opt).unwrap());
    let mut train = loader();
    train.seek(&state.data.unwrap()).unwrap();
    let rest = run_seeded(&resumed, opt, &mut train, 4, None, Some(11));
    assert_eq!(rest, full[2..]);
    let weights = |m: &Transformer| m.named_parameters().into_iter().map(|(_, t)| t.to_vec()).collect::<Vec<_>>();
    assert_eq!(weights(&resumed), weights(&model));
}

/// `trit train --resume` with `--steps` below, at and one above the step of
/// its checkpoint: `--steps` is the total of the run.
#[test]
fn resumed_cli_run_trains_up_to_its_total_steps() {
    let dir = TempDir::new("resume-cli");
    let data = dir.file("tokens.bin");
    write_token_file(&data, &(0..3000u32).map(|i| (i * 7 + i / 5) % 40).collect::<Vec<_>>()).unwrap();
    let (data, out) = (data.display().to_string(), dir.file("run").display().to_string());
    let checkpoint = dir.file("run/checkpoint.safetensors").display().to_string();
    let train = |steps: &str, resume: bool| {
        let mut args = vec!["train", "-d", &data, "-o", &out, "--steps", steps, "-b", "2", "--seq-len", "16", "--log-every", "1"];
        args.extend(if resume { ["--resume", checkpoint.as_str()] } else { ["--preset", "tiny"] });
        trit(1, &args)
    };
    assert!(train("3", false).status.success());
    let (failed, err) = failure(train("2", true));
    assert!(failed && err.contains("at step 3, beyond --steps 2") && err.contains("total"), "{err}");

    std::fs::remove_file(dir.file("run/model.trit")).unwrap();
    let out = train("3", true);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && stdout.contains("nothing to train") && !stdout.contains("step      4"), "{stdout}");
    assert!(dir.file("run/model.trit").exists(), "the model is exported again");

    let stdout = String::from_utf8_lossy(&train("4", true).stdout).into_owned();
    assert!(stdout.contains("step      4") && !stdout.contains("step      3"), "{stdout}");
}

#[test]
fn checkpoint_without_optimizer_state_keeps_its_step() {
    let dir = TempDir::new("resume-step");
    let path = dir.file("c.safetensors");
    manual_seed(5);
    let model = Transformer::new(tiny_config(VOCAB)).unwrap();
    Checkpoint::save(&path, &model, None, 7, None).unwrap();

    let state = Checkpoint::open(&path).unwrap().training_state().unwrap();
    assert_eq!((state.step, state.optimizer.is_none(), state.data), (7, true, None));
    let mut opt = adamw(model.named_parameters());
    assert!(!state.restore_optimizer(&mut opt).unwrap());
    assert_eq!(opt.steps(), 7);
    let steps: Vec<u64> = run(&model, opt, &mut loader(), 9, None).into_iter().map(|(s, _)| s).collect();
    assert_eq!(steps, vec![8, 9]);
}

/// A `.trit` base model in `dir`.
fn packed_base(dir: &TempDir, seed: u64) -> std::path::PathBuf {
    manual_seed(seed);
    let path = dir.file("base.trit");
    export_trit(&path, &Transformer::new(tiny_config(VOCAB)).unwrap(), None, &lossless()).unwrap();
    path
}

fn lora_options(rank: usize, targets: &[&str]) -> LoadOptions {
    let lora = LoraConfig { rank, alpha: 8.0, targets: targets.iter().map(|t| t.to_string()).collect(), layers: None };
    LoadOptions { lora: Some(lora), ..Default::default() }
}

#[test]
fn fine_tune_of_packed_base_checkpoints_its_adapters() {
    let dir = TempDir::new("lora-ckpt");
    let base = packed_base(&dir, 6);
    let opts = lora_options(2, &["q_proj", "v_proj"]);
    let model = load_model(&base, &opts).unwrap().model;
    model.freeze_except(&LoraConfig::is_adapter_param);
    let path = dir.file("adapters.safetensors");
    run(&model, adamw(model.trainable_parameters()), &mut loader(), 4, Some((4, &path)));

    let ckpt = Checkpoint::open(&path).unwrap();
    assert!(ckpt.is_partial());
    let state = ckpt.model_state().unwrap();
    assert_eq!(state.len(), 2 * 2 * 2, "two layers, two projections, A and B");
    assert!(state.keys().all(|n| LoraConfig::is_adapter_param(n)));
    let training = ckpt.training_state().unwrap();
    assert_eq!((training.step, training.optimizer.is_some(), training.data.is_some()), (4, true, true));
    let err = load_model(&path, &LoadOptions::default()).err().expect("adapters alone are no model").to_string();
    assert!(err.contains("LoRA adapters"), "{err}");

    // On the same base, the saved adapters reproduce the fine-tuned model.
    let resumed = load_model(&base, &opts).unwrap().model;
    resumed.load_state_dict(&state, false).unwrap();
    assert_same_logits(&resumed, &model, 1e-6);

    // Of a packed model, only the LoRA adapters it trains are checkpointed:
    // nothing else (e.g. `convert` of a GGUF file to a checkpoint) is saved.
    let trainable = LoadOptions { trainable: true, ..Default::default() };
    let unfrozen = LoadOptions { trainable: true, ..lora_options(2, &["q_proj", "v_proj"]) };
    for opts in [LoadOptions::default(), trainable, unfrozen] {
        let model = load_model(&base, &opts).unwrap().model;
        let err = Checkpoint::save(dir.file("refused.safetensors"), &model, None, 0, None).unwrap_err().to_string();
        assert!(err.contains("packed weights; save it with `export_trit`"), "{err}");
    }
    assert!(!dir.file("refused.safetensors").exists());
}

#[test]
fn lora_targets_must_name_projections() {
    let dir = TempDir::new("lora-targets");
    let base = packed_base(&dir, 7);
    let err = load_model(&base, &lora_options(4, &["q_proj", "foo"])).err().expect("unknown target").to_string();
    assert!(err.contains(r#"["foo"]"#) && err.contains("q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj"), "{err}");
    assert!(load_model(&base, &lora_options(4, &["layers.1.mlp.up_proj"])).is_ok());
}

/// Give the `B` of every adapter of `model` non-zero values (fresh adapters,
/// whose `B` is zero, change nothing).
fn set_lora_b(model: &Transformer) {
    for (name, t) in model.named_parameters() {
        if name.ends_with("lora_b") {
            t.data_mut().iter_mut().enumerate().for_each(|(i, v)| *v = 0.01 * (i % 7) as f32);
        }
    }
}

#[test]
fn trained_adapters_are_never_silently_dropped() {
    let dir = TempDir::new("lora-keep");
    let base = packed_base(&dir, 8);
    let tuned = load_model(&base, &lora_options(4, &["q_proj", "v_proj"])).unwrap().model;
    set_lora_b(&tuned);
    let tuned_path = dir.file("tuned.trit");
    export_trit(&tuned_path, &tuned, None, &lossless()).unwrap();

    for other in [lora_options(4, &["o_proj"]), lora_options(8, &["q_proj", "v_proj"])] {
        let err = load_model(&tuned_path, &other).err().expect("adapters would be dropped").to_string();
        assert!(err.contains("would drop") && err.contains("rank 4, alpha 8 on q_proj,v_proj"), "{err}");
    }
    // Only the layer range differs: the message names both ranges.
    let mut upper = lora_options(4, &["q_proj", "v_proj"]);
    upper.lora.as_mut().unwrap().layers = Some("1..".parse().unwrap());
    let err = load_model(&tuned_path, &upper).err().expect("adapters would be dropped").to_string();
    assert!(err.contains("(rank 4, alpha 8 on q_proj,v_proj) that adapters with rank 4, alpha 8 on q_proj,v_proj of layers 1.."), "{err}");
    // The same adapters, in any target order, load as trained.
    let again = load_model(&tuned_path, &lora_options(4, &["v_proj", "q_proj"])).unwrap().model;
    assert_same_logits(&again, &tuned, 1e-6);
    // A fine-tune to resume brings its own adapters, which replace them
    // whatever their settings.
    let other = load_model(&base, &lora_options(8, &["o_proj"])).unwrap().model;
    set_lora_b(&other);
    let checkpoint = dir.file("other.safetensors");
    Checkpoint::save(&checkpoint, &other, None, 3, None).unwrap();
    let resumed = load_model(&tuned_path, &LoadOptions { resume: Some(checkpoint), ..Default::default() }).unwrap().model;
    assert_eq!(resumed.config().lora, other.config().lora);
    let adapters = resumed.parameter_names().into_iter().filter(|n| LoraConfig::is_adapter_param(n)).count();
    assert_eq!(adapters, 2 * 2, "A and B of o_proj in two layers, as tensors to train");
    assert_same_logits(&resumed, &other, 1e-6);
}
