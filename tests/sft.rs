//! `trit finetune --sft`: LoRA fine-tuning of a tiny random `.trit` model
//! with a Qwen-like tokenizer on chat, text and token-id examples. The loss
//! the command reports is the mean over the replies alone, and training
//! lowers it.

use std::path::Path;
use std::process::{Command, Output};

use trit::data::{DataLoader, SftDataset, SftEncoder};
use trit::inference::{ChatTemplate, Thinking};
use trit::io::{export_trit, load_model, ExportOptions, LoadOptions};
use trit::prelude::*;
use trit::testing::{qwen_like_tokenizer_json, TempDir};
use trit::tokenizer::HfBpeTokenizer;
use trit::train::evaluate;

fn tokenizer() -> AnyTokenizer {
    HfBpeTokenizer::from_tokenizer_json(&qwen_like_tokenizer_json()).unwrap().into()
}

/// Run `trit -t 2 <args>`.
fn trit(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_trit")).args(["-t", "2"]).args(args).output().unwrap()
}

/// Run `trit -t 2 <args>`, which must succeed; its standard output.
fn trit_ok(args: &[&str]) -> String {
    let out = trit(args);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    stdout
}

/// Export a random tiny model with the tokenizer embedded to `path`.
fn export_tiny(path: &Path, seed: u64) {
    let tok = tokenizer();
    manual_seed(seed);
    let mut cfg = TransformerConfig::preset("tiny", tok.vocab_size()).unwrap();
    cfg.tie_embeddings = false;
    export_trit(path, &Transformer::new(cfg).unwrap(), Some(&tok), &ExportOptions::default()).unwrap();
}

/// Every reply is decided by the question it answers.
const DATA: &str = r#"{"messages": [{"role": "user", "content": "color?"}, {"role": "assistant", "content": "red"}]}
{"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "size?"}, {"role": "assistant", "content": "big"}]}

{"messages": [{"role": "user", "content": "shape?"}, {"role": "assistant", "content": "cube"}]}
{"prompt": "Q: day?\nA:", "completion": " sun<|im_end|>"}
{"prompt_ids": [257, 110, 258], "completion_ids": [49, 50, 258]}
"#;

/// Mean loss of `model` over the replies of the first `n` examples of `data`.
fn reply_loss(model: &Transformer, data: &Path, n: usize) -> f32 {
    let tok = tokenizer();
    let encoder = SftEncoder::new(&tok, ChatTemplate::ChatMl { think: Thinking::Unsupported });
    let examples = SftDataset::open(data, Some(&encoder)).unwrap();
    evaluate(model, &mut DataLoader::new(examples, 1), n, 0).loss
}

/// Losses of the `step` log lines of a training run.
fn step_losses(stdout: &str) -> Vec<f32> {
    let loss = |line: &str| line.split('|').nth(1).unwrap().trim().strip_prefix("loss ").unwrap().parse().unwrap();
    stdout.lines().filter(|l| l.starts_with("step")).map(loss).collect()
}

#[test]
fn finetune_learns_the_replies_of_sft_examples() {
    let dir = TempDir::new("sft-cli");
    let base = dir.file("tiny.trit");
    export_tiny(&base, 42);
    let data = dir.file("train.jsonl");
    std::fs::write(&data, DATA).unwrap();
    let base_model = load_model(&base, &LoadOptions::default()).unwrap().model;
    let (base_arg, data_arg) = (base.to_str().unwrap(), data.to_str().unwrap());
    let run = |out: &str, schedule: &[&str]| {
        let out = dir.file(out);
        let args = ["finetune", "-m", base_arg, "--sft", data_arg, "-o", out.to_str().unwrap(), "--eval-every", "0", "--save-every", "0"];
        (trit_ok(&[&args[..], schedule].concat()), out)
    };

    // One step over all five examples reports the base model's loss on
    // their replies, the prompts left out.
    let (stdout, _) = run("probe", &["--steps", "1", "-b", "1", "--grad-accum", "5", "--val-fraction", "0", "--log-every", "1"]);
    assert!(stdout.contains("data: 5 train / 0 val examples of up to "), "{stdout}");
    let (first, base_loss) = (step_losses(&stdout), reply_loss(&base_model, &data, 5));
    assert!(first.len() == 1 && (first[0] - base_loss).abs() < 1e-3, "{first:?} vs {base_loss}");

    // Padded batches of two; the last example is held out, the others learnt.
    let targets = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,lm_head";
    let schedule = ["--steps", "40", "--lr", "1e-2", "--min-lr", "1e-3", "--warmup", "3", "-b", "2", "--log-every", "10"];
    let (stdout, out) = run("tuned", &[&schedule[..], &["--val-fraction", "0.2", "--targets", targets]].concat());
    assert!(stdout.contains("data: 4 train / 1 val examples"), "{stdout}");
    assert_eq!(stdout.lines().filter(|l| l.starts_with("eval")).count(), 1, "{stdout}");
    let tuned = load_model(out.join("model.trit"), &LoadOptions::default()).unwrap().model;
    assert!(tuned.config().lora.is_some());
    let (before, after) = (reply_loss(&base_model, &data, 4), reply_loss(&tuned, &data, 4));
    assert!(after < 0.6 * before, "{before} -> {after}\n{stdout}");
}

#[test]
fn finetune_rejects_bad_data_sources() {
    let dir = TempDir::new("sft-cli-errors");
    let base = dir.file("tiny.trit");
    export_tiny(&base, 1);
    let data = dir.file("bad.jsonl");
    std::fs::write(&data, "{\"prompt_ids\": [1], \"completion_ids\": [999]}\n").unwrap();
    let (base, data) = (base.to_str().unwrap(), data.to_str().unwrap());

    let stderr = |o: Output| (o.status.success(), String::from_utf8_lossy(&o.stderr).into_owned());
    let (ok, err) = stderr(trit(&["finetune", "-m", base, "--sft", data, "--steps", "1"]));
    assert!(!ok && err.contains("data contains token 999 but the vocabulary has"), "{err}");
    let (ok, err) = stderr(trit(&["finetune", "-m", base, "--sft", data, "-d", data]));
    assert!(!ok && err.contains("cannot be used with"), "{err}");
    let (ok, err) = stderr(trit(&["finetune", "-m", base]));
    assert!(!ok && err.contains("--sft"), "{err}");
}
