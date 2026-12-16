//! Argument parsing and the checks commands run before loading a model.

use clap::Parser;

use super::model::ConvertArgs;
use super::{Cli, Command};
use trit::dtype::DType;
use trit::io::{export_trit, Checkpoint, ExportOptions};
use trit::models::{Transformer, TransformerConfig};
use trit::quant::TernaryLayout;
use trit::testing::TempDir;

/// `trit` with `args`.
fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
    Cli::try_parse_from(std::iter::once("trit").chain(args.iter().copied()))
}

/// The message of the error `args` are refused with.
#[track_caller]
fn refusal(args: &[&str]) -> String {
    match parse(args) {
        Ok(_) => panic!("{args:?} was accepted"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn convert_refuses_storage_types_it_cannot_write() {
    let convert = |flags: &[&'static str]| [&["convert", "in.gguf", "out.trit"][..], flags].concat();
    for dtype in ["q8", "int8", "ternary2"] {
        let e = refusal(&convert(&["--dense-dtype", dtype]));
        assert!(e.contains("--dense-dtype") && e.contains("f16, bf16 or f32"), "{e}");
    }
    for flag in ["--head-dtype", "--vision-dtype"] {
        let e = refusal(&convert(&[flag, "f16"]));
        assert!(e.contains(flag) && e.contains("only q8"), "{e}");
    }
    let e = refusal(&convert(&["--ternary-dtype", "f16"]));
    assert!(e.contains("--ternary-dtype") && e.contains("ternary2 or ternary3"), "{e}");

    let flags = ["--dense-dtype", "bf16", "--ternary-dtype", "ternary3", "--head-dtype", "q8_0", "--vision-dtype", "q8"];
    let Command::Convert(a) = parse(&convert(&flags)).unwrap().command else { panic!("not convert") };
    assert_eq!(
        (a.dense_dtype, a.ternary_dtype, a.head_dtype, a.vision_dtype),
        (DType::BF16, TernaryLayout::OneHot3, Some(DType::Q8), Some(DType::Q8))
    );
    let Command::Convert(a) = parse(&convert(&[])).unwrap().command else { panic!("not convert") };
    assert_eq!((a.dense_dtype, a.ternary_dtype), (DType::F16, TernaryLayout::COMPUTE));
}

/// A tiny random model.
fn tiny_model() -> Transformer {
    let mut cfg = TransformerConfig::new(20, 32, 2, 4, 2, 64);
    cfg.intermediate_size = 48;
    Transformer::new(cfg).unwrap()
}

/// The `trit convert` arguments of `args`.
fn convert_args(args: &[impl AsRef<str>]) -> ConvertArgs {
    let args: Vec<&str> = std::iter::once("convert").chain(args.iter().map(AsRef::as_ref)).collect();
    match parse(&args).unwrap().command {
        Command::Convert(a) => a,
        _ => unreachable!(),
    }
}

#[test]
fn convert_refuses_impossible_targets_before_loading() {
    let dir = TempDir::new("cli-convert-targets");
    let path = |name: &str| dir.file(name).display().to_string();
    let model = tiny_model();
    let (packed, ckpt) = (path("m.trit"), path("m.safetensors"));
    export_trit(&packed, &model, None, &ExportOptions::default()).unwrap();
    Checkpoint::save(&ckpt, &model, None, 0, None).unwrap();

    for (args, refusal) in [
        (vec![ckpt.clone(), path("out.gguf")], "no GGUF export"),
        (vec![ckpt.clone(), path("out")], "`.trit` model or a `.safetensors` checkpoint"),
        (vec![ckpt.clone(), path("missing/out.trit")], "does not exist"),
        (vec![packed.clone(), path("back.safetensors")], "cannot be turned back into latent weights"),
        (vec![ckpt.clone(), path("c.safetensors"), "--mtp".into(), path("head.safetensors")], "--mtp"),
    ] {
        let e = convert_args(&args).to_trit().unwrap_err().to_string();
        assert!(e.contains(refusal), "{args:?}: {e}");
    }
    assert!(!dir.file("out.gguf").exists());
    assert!(convert_args(&[&ckpt, &path("x.trit")]).to_trit().unwrap());
    assert!(convert_args(&[&packed, &path("x.trit")]).to_trit().unwrap());
    assert!(!convert_args(&[&ckpt, &path("x.safetensors")]).to_trit().unwrap());
}
