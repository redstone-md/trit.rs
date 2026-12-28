use super::super::parse::non_negative;
use super::*;
use clap::Parser;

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
