use super::super::parse::non_negative;
use super::*;
use clap::Parser;
use trit::io::{export_trit, ExportOptions};
use trit::optim::{CosineWithWarmup, LrScheduler};
use trit::testing::TempDir;
use trit::Result;

#[derive(Parser)]
struct Finetune {
    #[command(flatten)]
    args: FinetuneArgs,
}

#[derive(Parser)]
struct Train {
    #[command(flatten)]
    args: TrainArgs,
}

#[test]
fn new_models_take_only_valid_context_lengths_and_dropouts() {
    let parse = |flag: &str| Train::try_parse_from(["train", "-d", "t.bin", flag]);
    let max = TransformerConfig::MAX_SEQ_LEN;
    assert!(parse(&format!("--ctx={max}")).is_ok() && parse("--dropout=0.5").is_ok());
    for bad in [format!("--ctx={}", max + 1), "--ctx=0".into(), "--dropout=1".into(), "--dropout=nan".into()] {
        assert_eq!(parse(&bad).err().expect(&bad).kind(), clap::error::ErrorKind::ValueValidation, "{bad}");
    }
}

#[test]
fn rates_must_be_finite_and_not_negative() {
    assert_eq!(non_negative("2e-3"), Ok(2e-3));
    assert_eq!(non_negative("0"), Ok(0.0));
    for bad in ["nan", "inf", "-1e-3", "1e39", "fast"] {
        assert!(non_negative(bad).is_err(), "{bad}");
    }
}

#[test]
fn lora_alpha_must_be_finite() {
    let parse = |alpha: &str| Finetune::try_parse_from(["finetune", "-m", "base.trit", "-d", "data.bin", &format!("--alpha={alpha}")]);
    assert_eq!(parse("-8").unwrap().args.alpha, -8.0);
    for bad in ["nan", "inf", "-inf", "1e39"] {
        assert_eq!(parse(bad).err().expect(bad).kind(), clap::error::ErrorKind::ValueValidation, "{bad}");
    }
}

#[test]
fn resumed_fine_tune_takes_its_adapters_from_the_checkpoint() {
    let parse = |extra: &[&str]| Finetune::try_parse_from([&["finetune", "-m", "base.trit", "-d", "data.bin"], extra].concat());
    assert!(parse(&["--resume", "c.safetensors"]).is_ok());
    assert!(parse(&["--rank", "4", "--targets", "q_proj"]).is_ok());
    let settings = [["--rank", "4"], ["--alpha", "8"], ["--targets", "q_proj"], ["--targets", "all"], ["--lora-layers", "1.."]];
    // The checkpoint holds the adapters to train: no --adapter either.
    for flag in settings.into_iter().chain([["--adapter", "a.safetensors"]]) {
        let err = parse(&[&["--resume", "c.safetensors"], &flag[..]].concat()).err().expect("conflict");
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict, "{flag:?}");
    }
    // The data is given again: a checkpoint keeps only its position in it.
    let err = Finetune::try_parse_from(["finetune", "-m", "base.trit", "--resume", "c.safetensors"]).err().expect("no data");
    assert_eq!(err.kind(), clap::error::ErrorKind::MissingRequiredArgument);
}

#[test]
fn chat_template_flags_of_finetune_need_sft_data() {
    let parse = |args: &str| Finetune::try_parse_from(["finetune", "-m", "m.trit"].into_iter().chain(args.split_whitespace()));
    for flag in ["--no-think", "--template plain", "--user-prefix Q:", "--assistant-prefix A:"] {
        let err = parse(&format!("-d t.bin {flag}")).err().expect(flag);
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict, "{flag}");
        assert!(parse(&format!("--sft d.jsonl {flag}")).is_ok(), "{flag}");
    }
}

/// A resumed run continues the model of its checkpoint: the flags that
/// describe a new model conflict with --resume (defaults do not count).
#[test]
fn model_flags_conflict_with_resume() {
    let resume = ["train", "-d", "t.bin", "--resume", "c.safetensors"];
    assert!(Train::try_parse_from(resume).is_ok());
    let flags: [&[&str]; 7] = [
        &["--preset", "small"],
        &["--config", "c.json"],
        &["--dense"],
        &["--no-act-quant"],
        &["--dropout", "0.1"],
        &["--ctx", "64"],
        &["--tokenizer", "t.json"],
    ];
    for flag in flags {
        let err = Train::try_parse_from([&resume[..], flag].concat()).err().expect("conflict");
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict, "{flag:?}");
        assert!(Train::try_parse_from([&resume[..2], &["t.bin"], flag].concat()).is_ok(), "{flag:?}");
    }
}

/// The schedule of the flags given.
fn schedule(flags: &[&str]) -> Result<CosineWithWarmup> {
    Train::try_parse_from([&["train", "-d", "t.bin"][..], flags].concat()).unwrap().args.optim.schedule()
}

/// With the default --min-lr and --warmup, every run reaches its peak
/// learning rate and decays from it without ever rising again.
#[test]
fn default_schedules_peak_and_never_rise() {
    for lr in ["1e-5", "1e-4", "2e-3", "0.1"] {
        for steps in [1u64, 2, 3, 4, 10, 30, 100, 401, 5000] {
            let s = schedule(&["--lr", lr, "--steps", &steps.to_string()]).unwrap();
            let peak: f32 = lr.parse().unwrap();
            assert!(s.warmup_steps <= steps / 4 && s.min_lr <= peak, "{lr} {steps}: {s:?}");
            let rates: Vec<f32> = (0..steps).map(|step| s.lr(step)).collect();
            assert!((rates[s.warmup_steps as usize] - peak).abs() <= 1e-6 * peak, "{lr} {steps}: {rates:?}");
            assert!(rates[s.warmup_steps as usize..].windows(2).all(|w| w[1] <= w[0]), "{lr} {steps}: {rates:?}");
        }
    }
    assert_eq!(schedule(&["--steps", "1000"]).unwrap().warmup_steps, 100);
    // Explicit values are kept; a final rate above the peak is refused.
    let s = schedule(&["--lr", "1e-3", "--min-lr", "1e-3", "--warmup", "50", "--steps", "40"]).unwrap();
    assert_eq!((s.min_lr, s.warmup_steps), (1e-3, 50));
    let err = schedule(&["--lr", "1e-4", "--min-lr", "2e-4"]).unwrap_err().to_string();
    assert!(err.contains("--min-lr 0.0002 is above --lr 0.0001"), "{err}");
}

/// Adapters of a huge `--rank` are refused before they are allocated, on a
/// model that is small itself.
#[test]
fn adapters_too_large_for_the_memory_are_never_allocated() {
    let dir = TempDir::new("cli-huge-rank");
    let mut cfg = TransformerConfig::new(16, 8, 1, 2, 1, 32);
    cfg.intermediate_size = 1 << 18;
    let base = dir.file("base.trit").display().to_string();
    export_trit(&base, &Transformer::new(cfg).unwrap(), None, &ExportOptions::default()).unwrap();
    let run = |rank: usize| {
        let rank = rank.to_string();
        // No data to read: the memory is checked first.
        let args = ["finetune", "-m", &base, "-d", "missing.bin", "--targets", "gate_proj,up_proj,down_proj", "--rank", &rank];
        finetune(Finetune::try_parse_from(args).unwrap().args).unwrap_err().to_string()
    };
    // 3 * 2^18 * 2^16 weights, their gradients and two moments: 768 GiB and more.
    let err = run(LoraConfig::MAX_RANK);
    assert!(err.contains("not enough memory for training adapters of rank 65536: need 7"), "{err}");
    assert!(run(LoraConfig::MAX_RANK + 1).contains("the rank is at most 65536"));
    for rank in [1, UNCHECKED_RANK + 1] {
        assert!(run(rank).contains("missing.bin"), "rank {rank}");
    }
}
