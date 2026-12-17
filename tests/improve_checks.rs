//! What `trit improve` checks and refuses, on runs of a random tiny model
//! (none of them needs a round to gain anything, unlike `improve.rs`):
//! settings and files changed by hand since the base model was evaluated,
//! bases it cannot improve, and what `trit improve` says about a run.

mod common;

use common::cli::{failure, trit, trit_ok};
use common::models::{export_random, qwen_like_tokenizer};
use trit::improve::ledger::files;
use trit::improve::{ImproveConfig, RunActivity, RunDir, SelfTrainer, SetSizes};
use trit::inference::ChatTemplate;
use trit::io::{export_trit, load_model, ExportOptions, LoadOptions};
use trit::prelude::*;
use trit::testing::{qwen_like_tokenizer_json, TempDir};

/// A random model of one layer for [`qwen_like_tokenizer`] in `dir/base.trit`.
fn workspace(name: &str) -> TempDir {
    let dir = TempDir::new(name);
    let mut cfg = TransformerConfig::new(qwen_like_tokenizer().vocab_size(), 32, 1, 4, 2, 256);
    cfg.intermediate_size = 48;
    export_random(&dir.file("base.trit"), cfg, 1);
    dir
}

/// Settings of a small run of the model in `dir` on 2-digit strings, with
/// `extra` ones: it may train however little the base gets right.
fn config(dir: &TempDir, extra: &[&str]) -> ImproveConfig {
    let mut cfg = ImproveConfig::new(dir.file("base.trit"), vec!["repeat:2".into()]);
    cfg.sets = SetSizes { gate: 4, test: 4, confirm: 4 };
    let base = ["go.enforce=false", "sampling.tasks=4", "samples=2", "max_new_tokens=4"];
    let settings: Vec<String> = base.iter().chain(extra).map(|s| s.to_string()).collect();
    cfg.apply(&settings, true).unwrap();
    cfg
}

/// Start a run of `cfg` in `dir/run`.
fn init(dir: &TempDir, cfg: ImproveConfig) -> SelfTrainer {
    SelfTrainer::init(dir.file("run"), cfg, |_| {}).unwrap()
}

#[test]
fn fixed_settings_changed_by_hand_are_refused() {
    let dir = workspace("improve-hand-edits");
    let trainer = init(&dir, config(&dir, &[]));
    let (path, cfg) = (trainer.dir().file(files::CONFIG), trainer.config().clone());
    let opened = || SelfTrainer::open(trainer.dir().root()).unwrap();
    let refused = |edited: ImproveConfig, what: &str| {
        edited.save(&path).unwrap();
        let err = opened().base_eval().unwrap_err().to_string();
        assert!(err.contains("config.json") && err.contains(what) && err.contains("base_eval.json"), "{err}");
    };
    let mut budget = cfg.clone();
    budget.sampling.max_new_tokens = 9;
    refused(budget, "sampling.max_new_tokens is 9, not 4");
    let sets = ImproveConfig { sets: SetSizes { test: 5, ..cfg.sets.clone() }, ..cfg.clone() };
    refused(sets, r#"sets is {"confirm":4,"gate":4,"test":5}"#);
    // Paths written by hand, relative to the run, name the same files.
    ImproveConfig { model: "../base.trit".into(), ..cfg }.save(&path).unwrap();
    opened().base_eval().unwrap();
}

/// A run whose task family generates or verifies otherwise than when it
/// was initialised (its version in base_eval.json differs) is refused,
/// naming the family; a file written before versions reads as version 0.
#[test]
fn a_task_family_changed_since_init_is_refused() {
    let dir = workspace("improve-family-version");
    let trainer = init(&dir, config(&dir, &[]));
    let path = trainer.dir().file(files::BASE_EVAL);
    let mut base: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert!(base.get("family_versions").is_none(), "versions 0 are not written: {base}");
    let opened = || SelfTrainer::open(trainer.dir().root()).unwrap();
    base["family_versions"] = serde_json::json!({"repeat": 1});
    std::fs::write(&path, base.to_string()).unwrap();
    let err = opened().base_eval().unwrap_err().to_string();
    assert!(err.contains("task family repeat is at version 0, not 1") && err.contains("base_eval.json"), "{err}");
    base.as_object_mut().unwrap().remove("family_versions");
    std::fs::write(&path, base.to_string()).unwrap();
    opened().base_eval().unwrap();
}

/// A tokenizer file replaced in place changes the prompts the base model
/// was evaluated on (here from the plain template to ChatML).
#[test]
fn a_tokenizer_changed_in_place_is_refused() {
    let dir = workspace("improve-tokenizer");
    let tok = dir.file("tok.json");
    let mut plain: serde_json::Value = serde_json::from_str(&qwen_like_tokenizer_json()).unwrap();
    plain["added_tokens"] = serde_json::json!([]);
    std::fs::write(&tok, plain.to_string()).unwrap();
    let trainer = init(&dir, ImproveConfig { tokenizer: Some(tok.clone()), ..config(&dir, &[]) });
    assert!(matches!(trainer.policies().template(), ChatTemplate::Plain { .. }));
    std::fs::write(&tok, qwen_like_tokenizer_json()).unwrap();
    let reopened = SelfTrainer::open(trainer.dir().root()).unwrap();
    assert!(matches!(reopened.policies().template(), ChatTemplate::ChatMl { .. }));
    let err = reopened.base_eval().unwrap_err().to_string();
    assert!(err.contains("tokenizer") && err.contains("tok.json") && err.contains("base_eval.json"), "{err}");
}

/// The adapter of every round would replace the adapters a model stores
/// (a fine-tune), so the base evaluated would not be the model trained on.
#[test]
fn a_base_that_stores_adapters_is_refused() {
    let dir = workspace("improve-stored-adapters");
    let lora = LoraConfig { rank: 2, alpha: 4.0, targets: Vec::new(), layers: None };
    let tuned = load_model(dir.file("base.trit"), &LoadOptions { lora: Some(lora), ..Default::default() }).unwrap().model;
    export_trit(dir.file("tuned.trit"), &tuned, Some(&qwen_like_tokenizer()), &ExportOptions::default()).unwrap();
    let cfg = ImproveConfig { model: dir.file("tuned.trit"), ..config(&dir, &[]) };
    let err = SelfTrainer::init(dir.file("run"), cfg, |_| {}).err().unwrap().to_string();
    assert!(err.contains("tuned.trit") && err.contains("stores LoRA adapters"), "{err}");
}

/// The table `init` prints shows the pass@k of the verdict under it: pass@4
/// with more samples per task.
#[test]
fn init_shows_the_pass_at_k_go_reads() {
    let dir = workspace("improve-init-table");
    let (model, run) = (dir.file("base.trit"), dir.file("run"));
    let init = ["improve", "init", "-m", model.to_str().unwrap(), "--family", "repeat:2", "-o", run.to_str().unwrap()];
    let sets = ["--gate-n", "4", "--test-n", "4", "--confirm-n", "4", "--set", "samples=6,max_new_tokens=4"];
    let out = trit_ok(1, &[&init[..], &sets].concat());
    let header = out.lines().find(|l| l.starts_with("level")).unwrap_or_default();
    assert!(header.contains("pass@4") && !header.contains("pass@6"), "{out}");
    assert!(out.contains("6 samples per task") && out.contains("repeat: "), "{out}");
}

/// While a run is initialised (its config.json comes last) or evaluated,
/// status says so, not that a round is in progress.
#[test]
fn status_tells_what_holds_a_run() {
    let dir = workspace("improve-status");
    let run = RunDir::new(dir.file("run"));
    std::fs::create_dir_all(run.root()).unwrap();
    let status = || trit_ok(1, &["improve", "status", run.root().to_str().unwrap()]);
    let lock = run.lock(RunActivity::Init).unwrap();
    let out = status();
    assert!(out.contains("being initialised by ") && out.contains("which evaluates the base model"), "{out}");
    drop(lock);
    init(&dir, config(&dir, &[]));
    let lock = run.lock(RunActivity::Eval).unwrap();
    let out = status();
    assert!(out.contains(&format!("Being evaluated by process {}.", std::process::id())) && !out.contains("In progress"), "{out}");
    drop(lock);
    assert!(!status().contains("Being evaluated"));
}

/// `eval` of a directory that holds no run names its missing config.json,
/// not a round to name.
#[test]
fn eval_of_a_directory_without_a_run_names_its_config() {
    let dir = TempDir::new("improve-no-run");
    let missing = dir.file("no-run");
    for adapter in ["best", "2"] {
        let (failed, err) = failure(trit(1, &["improve", "eval", missing.to_str().unwrap(), "--adapter", adapter]));
        assert!(failed && err.contains("config.json") && !err.contains("round"), "{err}");
    }
}
