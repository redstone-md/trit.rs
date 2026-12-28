//! Argument parsing and the checks commands run before loading a model.

use clap::Parser;

use super::common::{chat_context, read_corpus};
use super::model::ConvertArgs;
use super::{Cli, Command};
use trit::dtype::DType;
use trit::inference::ChatTemplate;
use trit::io::{export_trit, Checkpoint, ExportOptions, TritFile};
use trit::models::{Transformer, TransformerConfig};
use trit::quant::TernaryLayout;
use trit::testing::TempDir;
use trit::tokenizer::{AnyTokenizer, CharTokenizer};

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
    // Its magic number is enough: the refusal comes before any parsing.
    let gguf = path("m.gguf");
    std::fs::write(&gguf, b"GGUF\x03\0\0\0\0\0\0\0").unwrap();

    for (args, refusal) in [
        (vec![ckpt.clone(), path("out.gguf")], "no GGUF export"),
        (vec![ckpt.clone(), path("out")], "`.trit` model or a `.safetensors` checkpoint"),
        (vec![ckpt.clone(), path("missing/out.trit")], "does not exist"),
        (vec![packed.clone(), path("back.safetensors")], "cannot be turned back into latent weights"),
        (vec![gguf, path("g.safetensors"), "--adapter".into(), path("a.safetensors")], "GGUF model load packed"),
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

/// A conversion never writes over a file it reads, however the path is
/// spelt: the output is refused before anything is written.
#[test]
fn convert_refuses_to_write_over_its_inputs() {
    let dir = TempDir::new("cli-convert-inputs");
    let path = |name: &str| dir.file(name).display().to_string();
    let model = tiny_model();
    let (packed, ckpt) = (path("m.trit"), path("m.safetensors"));
    export_trit(&packed, &model, None, &ExportOptions::default()).unwrap();
    Checkpoint::save(&ckpt, &model, None, 0, None).unwrap();
    std::fs::create_dir_all(dir.file("hf/sub")).unwrap();
    std::fs::copy(&ckpt, dir.file("hf/model.safetensors")).unwrap();
    std::fs::write(dir.file("hf/config.json"), "{}").unwrap();
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut cases = vec![
        vec![packed.clone(), packed.clone()],
        vec![packed.clone(), path("./m.trit")],
        vec![packed.clone(), path("hf/sub/../../m.trit")],
        vec![ckpt.clone(), ckpt.clone()],
        vec![path("hf"), path("hf/model.safetensors")],
        vec![ckpt.clone(), packed.clone(), "--tokenizer".into(), packed.clone()],
        vec![ckpt.clone(), packed.clone(), "--adapter".into(), packed.clone()],
        vec![ckpt.clone(), packed.clone(), "--mtp".into(), packed.clone()],
    ];
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&packed, dir.file("link.trit")).unwrap();
        cases.push(vec![packed.clone(), path("link.trit")]);
        cases.push(vec![path("link.trit"), packed.clone()]);
        // As in the HuggingFace cache: a directory of links to files elsewhere.
        std::fs::create_dir_all(dir.file("snapshot")).unwrap();
        std::fs::write(dir.file("snapshot/config.json"), "{}").unwrap();
        std::os::unix::fs::symlink("../m.safetensors", dir.file("snapshot/model.safetensors")).unwrap();
        cases.push(vec![path("snapshot"), path("snapshot/model.safetensors")]);
        cases.push(vec![path("snapshot"), ckpt.clone()]);
        cases.push(vec![packed.clone(), path("snapshot/model.safetensors"), "--tokenizer".into(), path("snapshot")]);
    }
    let before = [&packed, &ckpt].map(|p| std::fs::read(p).unwrap());
    for args in cases {
        let e = convert_args(&args).to_trit().unwrap_err().to_string();
        assert!(e.contains("which the conversion reads"), "{args:?}: {e}");
    }
    assert_eq!([&packed, &ckpt].map(|p| std::fs::read(p).unwrap()), before);
    // A new file in an input directory is none of the files it holds, and
    // the import never reads a `.trit` there: it can be exported again.
    assert!(!convert_args(&[path("hf"), path("hf/new.safetensors")]).to_trit().unwrap());
    std::fs::copy(&packed, dir.file("hf/model.trit")).unwrap();
    assert!(convert_args(&[path("hf"), path("hf/model.trit")]).to_trit().unwrap());
}

/// A `.trit` converted again keeps the source it was converted from.
#[test]
fn converting_a_trit_file_keeps_its_source() {
    let dir = TempDir::new("cli-convert-source");
    let path = |name: &str| dir.file(name).display().to_string();
    let mut opts = ExportOptions::default();
    opts.metadata.insert("source".into(), "models/original".into());
    export_trit(path("a.trit"), &tiny_model(), None, &opts).unwrap();
    Checkpoint::save(path("c.safetensors"), &tiny_model(), None, 0, None).unwrap();
    let source = |input: &str, output: &str| {
        super::model::convert(convert_args(&[path(input), path(output)])).unwrap();
        TritFile::open(path(output)).unwrap().metadata().get("source").cloned()
    };
    assert_eq!(source("a.trit", "b.trit").as_deref(), Some("models/original"));
    assert_eq!(source("c.safetensors", "d.trit"), Some(path("c.safetensors")));
}

/// A tiny `.trit` model in `dir` embedding a character tokenizer of `chars`.
fn tiny_trit(dir: &TempDir, name: &str, chars: &str) -> String {
    let path = dir.file(name).display().to_string();
    let tok: AnyTokenizer = CharTokenizer::from_text(chars).into();
    export_trit(&path, &tiny_model(), Some(&tok), &ExportOptions::default()).unwrap();
    path
}

/// The arguments of the subcommand `args` parse to.
fn command(args: &[&str]) -> Command {
    parse(args).unwrap_or_else(|e| panic!("{args:?}: {e}")).command
}

#[test]
fn inputs_are_checked_before_the_model_loads() {
    let dir = TempDir::new("cli-early-checks");
    let path = |name: &str| dir.file(name).display().to_string();
    let (model, missing) = (path("missing-model.trit"), path("missing-draft.trit"));
    // The model is missing too: the first file reported is the one checked first.
    let Command::Generate(a) = command(&["generate", "-m", &model, "-f", &path("missing.txt"), "--draft", &missing]) else {
        unreachable!()
    };
    let e = super::run::generate(a).unwrap_err().to_string();
    // The platform's own words for a missing file (they differ on Windows).
    let not_found = std::fs::read(path("missing.txt")).unwrap_err().to_string();
    assert!(e.contains("missing.txt") && e.contains(&not_found), "{e}");
    let Command::Generate(a) = command(&["generate", "-m", &model, "--draft", &missing]) else { unreachable!() };
    let e = a.speculation.load_with(&a.model).err().unwrap().to_string();
    assert!(e.contains("missing-draft.trit"), "{e}");
    let Command::Generate(a) = command(&["generate", "-m", &model, "--tokenizer", &path("missing.json")]) else { unreachable!() };
    let e = a.model.load_for_inference().err().unwrap().to_string();
    assert!(e.contains("missing.json"), "{e}");

    // A draft with another tokenizer is named once, without a repeated error kind.
    let (target, draft) = (tiny_trit(&dir, "target.trit", "abcdef"), tiny_trit(&dir, "draft.trit", "uvwxyz"));
    let Command::Generate(a) = command(&["generate", "-m", &target, "--draft", &draft]) else { unreachable!() };
    let e = a.speculation.load_with(&a.model).err().unwrap().to_string();
    assert_eq!(e.matches("configuration error").count(), 1, "{e}");
    assert!(e.contains("draft.trit: the draft tokenizer"), "{e}");
}

#[test]
fn serve_names_what_fails_at_startup() {
    let dir = TempDir::new("cli-serve-startup");
    let model = dir.file("missing.trit").display().to_string();
    let busy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = busy.local_addr().unwrap().port().to_string();
    let Command::Serve(a) = command(&["serve", "-m", &model, "--port", &port]) else { unreachable!() };
    let e = super::serve::serve(a).unwrap_err().to_string();
    assert!(e.contains(&format!("cannot listen on 127.0.0.1:{port}")), "{e}");
    drop(busy);
    // The check before the model load does not hold the port: until the server
    // can answer, connections are refused rather than left waiting. So the
    // port binds again once the check returns. Another test can take a freed
    // port first, so a few fresh ones are tried.
    let released = (0..8).any(|_| {
        let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        super::serve::check_address("127.0.0.1", free).is_ok() && std::net::TcpListener::bind(("127.0.0.1", free)).is_ok()
    });
    assert!(released, "the check holds the port it checks");

    let warm = dir.file("warm.json").display().to_string();
    let Command::Serve(a) = command(&["serve", "-m", &model, "--port", "0", "--cache-warm", &warm]) else { unreachable!() };
    let e = super::serve::serve(a).unwrap_err().to_string();
    assert!(e.contains("warm.json"), "{e}");
}

#[test]
fn chat_context_must_hold_an_empty_turn() {
    let tok: AnyTokenizer = CharTokenizer::from_text("User: Assistant:\nabc").into();
    let template = ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() };
    let model = tiny_model();
    let e = chat_context(Some(4), &model, &template, &tok, "").unwrap_err().to_string();
    assert!(e.contains("--ctx"), "{e}");
    assert_eq!(chat_context(Some(40), &model, &template, &tok, "").unwrap(), 40);
    // At most the model's context (64 tokens).
    assert_eq!(chat_context(None, &model, &template, &tok, "").unwrap(), 64);
    assert_eq!(chat_context(Some(1000), &model, &template, &tok, "").unwrap(), 64);
}

#[test]
fn tokenize_reads_a_models_tokenizer_and_every_named_file() {
    let dir = TempDir::new("cli-tokenize");
    let path = |name: &str| dir.file(name).display().to_string();
    let model = tiny_trit(&dir, "m.trit", "abc");
    std::fs::write(path("notes.log"), "abc").unwrap();
    let out = path("tokens.bin");
    let Command::Tokenize(a) = command(&["tokenize", "-i", &path("notes.log"), "-o", &out, "--tokenizer", &model]) else { unreachable!() };
    super::tokens::tokenize(a).unwrap();
    // Three characters and the end-of-text token.
    assert_eq!(std::fs::metadata(&out).unwrap().len(), 4 * 4);
}

#[test]
fn corpus_files_named_are_read_whatever_their_extension() {
    let dir = TempDir::new("cli-corpus");
    for (name, text) in [("a.txt", "a"), ("b.rs", "b"), ("index", "c"), (".git/d.txt", "d"), ("sub/e.MD", "e"), ("f.log", "f")] {
        let path = dir.file(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    let corpus = read_corpus(&[dir.path().to_path_buf(), dir.file("f.log"), dir.file("b.rs")]).unwrap();
    let texts: Vec<&str> = corpus.iter().map(|(_, t)| t.as_str()).collect();
    assert_eq!(texts, ["a", "b", "f", "e"], "{corpus:?}");

    std::fs::write(dir.file("bad.txt"), [0xff, 0xfe]).unwrap();
    let e = read_corpus(&[dir.file("bad.txt")]).unwrap_err().to_string();
    assert!(e.contains("bad.txt"), "{e}");
    let e = read_corpus(&[dir.file("missing.txt")]).unwrap_err().to_string();
    assert!(e.contains("missing.txt") && e.contains("does not exist"), "{e}");
}

#[test]
fn help_lists_gguf_inputs() {
    use clap::CommandFactory;
    let mut cli = Cli::command();
    assert!(cli.render_help().to_string().contains("GGUF"));
    for sub in ["generate", "chat", "serve", "perplexity", "finetune", "convert", "info", "bench"] {
        let help = cli.find_subcommand_mut(sub).unwrap().render_help().to_string();
        assert!(help.contains("GGUF"), "{sub}: {help}");
    }
}

#[test]
fn help_names_every_task_family() {
    use clap::CommandFactory;
    let mut cli = Cli::command();
    for path in [&["eval-tasks"][..], &["improve", "init"]] {
        let command = path.iter().fold(&mut cli, |c, sub| c.find_subcommand_mut(sub).unwrap());
        let help = command.render_help().to_string();
        for family in trit::improve::families::names() {
            assert!(help.contains(&format!("`{family}`")), "{path:?}: {family}: {help}");
        }
    }
}

#[test]
fn meaningless_numbers_are_refused() {
    let train = ["train", "-d", "data.bin"];
    for (args, flag) in [
        (vec!["-b", "0"], "--batch-size"),
        (vec!["--seq-len", "0"], "--seq-len"),
        (vec!["--grad-accum", "0"], "--grad-accum"),
        (vec!["--eval-batches", "0"], "--eval-batches"),
        (vec!["--ctx", "0"], "--ctx"),
        (vec!["--val-fraction", "2"], "--val-fraction"),
        (vec!["--val-fraction", "NaN"], "--val-fraction"),
        (vec!["--lr", "NaN"], "--lr"),
        (vec!["--min-lr=-1"], "--min-lr"),
    ] {
        let e = refusal(&[&train[..], &args[..]].concat());
        assert!(e.contains(flag), "{args:?}: {e}");
    }
    let ppl = ["perplexity", "-m", "m.trit", "-d", "data.bin"];
    for flag in ["--seq-len", "--batch-size", "--max-batches"] {
        let e = refusal(&[&ppl[..], &[flag, "0"][..]].concat());
        assert!(e.contains(flag) && e.contains("at least 1"), "{e}");
    }
    for sub in ["generate", "chat", "serve"] {
        let e = refusal(&[sub, "-m", "m.trit", "-c", "0"]);
        assert!(e.contains("--ctx") && e.contains("at least 1"), "{e}");
    }
    assert!(parse(&train).is_ok());
    assert!(parse(&[&train[..], &["--val-fraction", "0", "--lr", "0.01", "--ctx", "64"][..]].concat()).is_ok());
}

/// Numbers so large that they would only exhaust memory are refused when
/// the flags are read: each bound is accepted, one more is not.
#[test]
fn numbers_beyond_their_bounds_are_refused() {
    let max_seq = TransformerConfig::MAX_SEQ_LEN.to_string();
    let tokenizer = ["tokenizer", "-i", "a.txt", "-o", "t.json", "--vocab-size"];
    let train = ["train", "-d", "data.bin", "--grad-accum"];
    let bench = ["bench", "--prompt-tokens"];
    for (args, max, flag) in
        [(&tokenizer[..], "16777216", "--vocab-size"), (&train, "4096", "--grad-accum"), (&bench, &max_seq, "--prompt-tokens")]
    {
        assert!(parse(&[args, &[max]].concat()).is_ok(), "{flag} {max}");
        let above = (max.parse::<u64>().unwrap() + 1).to_string();
        for bad in [above.as_str(), "0", "18446744073709551615"] {
            let e = refusal(&[args, &[bad]].concat());
            assert!(e.contains(flag) && e.contains(&format!("at most {max}")), "{flag} {bad}: {e}");
        }
    }
    let e = refusal(&["bench", "--dim", "0"]);
    assert!(e.contains("--dim") && e.contains("at least 1"), "{e}");
    let Command::Bench(a) = command(&["bench", "--dim", "200000", "--no-kernels"]) else { unreachable!() };
    assert!(a.no_kernels);
    let Command::Bench(a) = command(&["bench", "--dim", "4000000000"]) else { unreachable!() };
    let e = super::bench::bench(a).unwrap_err().to_string();
    assert!(e.contains("kernel benchmarks of --dim 4000000000"), "{e}");
}

#[test]
fn threads_are_bounded() {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    for n in ["0", "100000"] {
        let e = refusal(&["-t", n, "info", "m.trit"]);
        assert!(e.contains("--threads"), "{e}");
    }
    assert!(parse(&["-t", "1", "info", "m.trit"]).is_ok());
    assert!(parse(&["info", "m.trit", "-t", &(4 * cores).to_string()]).is_ok());
}
