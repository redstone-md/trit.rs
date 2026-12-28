//! What `trit improve` checks and refuses, on runs of a random tiny model
//! (none of them needs a round to gain anything, unlike `improve.rs`):
//! settings and files changed by hand since the base model was evaluated,
//! anchor prompts, bases it cannot improve, and what `trit improve` says
//! about a run.

mod common;

use common::cli::{failure, trit, trit_ok};
use common::improve::as_before_anchors;
use common::models::{export_random, qwen_like_tokenizer};
use trit::improve::ledger::files;
use trit::improve::{
    derive_seed, name_hash, AnchorConfig, AnchorReply, AnchorRole, AnchorSet, Anchors, GateConfig, ImproveConfig, Purpose, RunActivity,
    RunDir, SelfTrainer, SetSizes, Split, TaskSets,
};
use trit::inference::ChatTemplate;
use trit::io::{export_trit, load_model, ExportOptions, LoadOptions};
use trit::prelude::*;
use trit::testing::{qwen_like_tokenizer_json, TempDir};

/// Anchor prompts of the runs that do not take the built-in ones.
const ANCHOR_PROMPTS: [&str; 8] = [
    "Say hello.",
    "Name a colour.",
    "Name a fruit.",
    "Say goodbye.",
    "Name an animal.",
    "Count to three in words.",
    "Name a day.",
    "Say thanks.",
];

/// A random model of one layer for [`qwen_like_tokenizer`] in
/// `dir/base.trit`, and [`ANCHOR_PROMPTS`] in `dir/anchors.txt`.
fn workspace(name: &str) -> TempDir {
    let dir = TempDir::new(name);
    let mut cfg = TransformerConfig::new(qwen_like_tokenizer().vocab_size(), 32, 1, 4, 2, 256);
    cfg.intermediate_size = 48;
    export_random(&dir.file("base.trit"), cfg, 1);
    std::fs::write(dir.file("anchors.txt"), ANCHOR_PROMPTS.join("\n")).unwrap();
    dir
}

/// Settings of a small run of the model in `dir` on 2-digit strings, with
/// `extra` ones: it may train however little the base gets right.
fn config(dir: &TempDir, extra: &[&str]) -> ImproveConfig {
    let mut cfg = ImproveConfig::new(dir.file("base.trit"), vec!["repeat:2".into()]);
    cfg.sets = SetSizes { gate: 4, test: 4, confirm: 4 };
    let base = ["go.enforce=false", "sampling.tasks=4", "samples=2", "max_new_tokens=4", "anchors.reply_tokens=4"];
    let settings: Vec<String> = base.iter().chain(extra).map(|s| s.to_string()).collect();
    cfg.apply(&settings, true).unwrap();
    cfg
}

/// [`config`] with the anchors of `dir/anchors.txt` alone, half held out.
fn with_anchors(dir: &TempDir, extra: &[&str]) -> ImproveConfig {
    let mut cfg = config(dir, &[&["anchors.builtin=false", "anchors.guard_share=0.5"][..], extra].concat());
    cfg.anchors.path = Some(dir.file("anchors.txt"));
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

/// Targets that name no projection of the model are refused before the base
/// model is evaluated, and before a round samples anything.
#[test]
fn adapter_targets_are_checked_against_the_model() {
    let dir = workspace("improve-targets");
    let err = SelfTrainer::init(dir.file("run"), config(&dir, &["train.targets=q_proj,foo"]), |_| {}).err().expect("no foo").to_string();
    assert!(err.contains(r#"LoRA target(s) ["foo"] match no projection"#) && err.contains("gate_proj"), "{err}");
    let mut trainer = init(&dir, config(&dir, &[]));
    let saved = std::fs::read(trainer.dir().file(files::CONFIG)).unwrap();
    trainer.configure(&["train.targets=bar".into()]).unwrap();
    let err = trainer.run(false).unwrap_err().to_string();
    assert!(err.contains(r#"["bar"]"#), "{err}");
    assert!(!trainer.dir().round(1).path().exists());
    assert_eq!(std::fs::read(trainer.dir().file(files::CONFIG)).unwrap(), saved);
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

/// `init` samples the base model's replies to the anchor prompts once;
/// `anchors.jsonl` is then the run's anchor set, pinned by base_eval.json
/// whatever becomes of the file they were read from.
#[test]
fn anchor_replies_are_measured_once_and_pinned() {
    let dir = workspace("improve-anchor-replies");
    let trainer = init(&dir, with_anchors(&dir, &[]));
    let (cfg, base) = (trainer.config().clone(), trainer.base_eval().unwrap());
    let anchors = trainer.anchors(&base).unwrap().unwrap();
    let replies = anchors.replies();
    assert_eq!(replies.len(), 8);
    assert_eq!(replies.iter().filter(|r| r.role == AnchorRole::Guard).count(), 4);
    for r in replies {
        assert!(r.reply_ids.len() <= 4 && ANCHOR_PROMPTS.contains(&r.prompt.as_str()), "{r:?}");
        assert_eq!((r.id, r.seed), (name_hash(&r.prompt), derive_seed(Purpose::Anchors.seed(cfg.seed), &[r.id])));
    }
    let set = AnchorSet::of(&cfg.anchors).unwrap();
    let model = trainer.policies().load(None).unwrap();
    assert_eq!(Anchors::measure(&set, trainer.policies(), &model, 4, cfg.seed, |_, _, _| {}).unwrap(), anchors, "sampled again");
    let measured = base.anchors.clone().unwrap();
    assert_eq!((measured.guard, measured.distil, measured.fingerprint), (4, 4, anchors.fingerprint()));
    // The prompts' file is read by init alone.
    std::fs::remove_file(dir.file("anchors.txt")).unwrap();
    trainer.base_eval().unwrap();
    std::fs::write(dir.file("anchors.txt"), "Say something else.\n").unwrap();
    trainer.base_eval().unwrap();
    // A reply changed, or the file removed, is refused.
    let path = trainer.dir().file(files::ANCHORS);
    let original = std::fs::read(&path).unwrap();
    let mut lines: Vec<AnchorReply> = trit::improve::ledger::read_lines(&path).unwrap();
    let changed = lines.iter_mut().find(|r| !r.reply_ids.is_empty()).unwrap();
    changed.reply_ids[0] ^= 1;
    trit::improve::ledger::write_lines(&path, &lines).unwrap();
    let err = trainer.base_eval().unwrap_err().to_string();
    assert!(err.contains("anchors.jsonl: not the anchor replies") && err.contains("base_eval.json"), "{err}");
    std::fs::remove_file(&path).unwrap();
    let err = trainer.base_eval().unwrap_err().to_string();
    assert!(err.contains("anchors.jsonl") && !err.contains("fingerprint"), "{err}");
    std::fs::write(&path, original).unwrap();
    trainer.base_eval().unwrap();
    // The settings that sampled them are fixed.
    let mut edited = cfg.clone();
    edited.anchors.reply_tokens = 9;
    edited.save(trainer.dir().file(files::CONFIG)).unwrap();
    let err = SelfTrainer::open(trainer.dir().root()).unwrap().base_eval().unwrap_err().to_string();
    assert!(err.contains("config.json: anchors is {") && err.contains(r#""reply_tokens":9"#) && err.contains("base_eval.json"), "{err}");
    cfg.save(trainer.dir().file(files::CONFIG)).unwrap();
    let run = trainer.dir().root().to_str().unwrap();
    let (failed, err) = failure(trit(1, &["improve", "run", run, "--set", "anchors.reply_tokens=9"]));
    assert!(failed && err.contains("'anchors.reply_tokens' is fixed"), "{err}");
}

/// Anchor prompts that cannot be read, are too many, are evaluation tasks
/// or do not fit the context are refused at init, before anything is
/// generated (before the run directory exists, but for the context).
#[test]
fn bad_anchor_files_are_refused_at_init() {
    let dir = workspace("improve-bad-anchors");
    let run = RunDir::new(dir.file("run"));
    let refused = |text: Option<String>, extra: &[&str]| {
        match text {
            Some(text) => std::fs::write(dir.file("anchors.txt"), text).unwrap(),
            None => std::fs::remove_file(dir.file("anchors.txt")).unwrap(),
        }
        SelfTrainer::init(run.root(), with_anchors(&dir, extra), |_| {}).err().unwrap().to_string()
    };
    let err = refused(Some(format!("{}\nSay hello.\n", "a".repeat(250))), &["anchors.reply_tokens=8"]);
    assert!(err.contains("anchors.txt line 1 takes 2") && err.contains("more than the model's context of 256"), "{err}");
    run.check_empty().unwrap();
    std::fs::remove_dir_all(run.root()).unwrap();
    let err = refused(Some((0..1025).map(|i| format!("Say the word number {i}.\n")).collect()), &[]);
    assert!(err.contains("anchors.txt: 1025 anchor prompts; at most 1024"), "{err}");
    let cfg = config(&dir, &[]);
    let gate = TaskSets::new(&cfg.specs().unwrap(), cfg.seed, &cfg.sets).split(Split::Gate).unwrap()[0].question().to_string();
    let err = refused(Some(format!("Say hello.\n{gate}\n")), &[]);
    assert!(err.contains("anchors.txt line 2 is a prompt of the run's gate set (repeat:2)"), "{err}");
    let err = refused(None, &[]);
    assert!(err.contains("anchors.txt"), "{err}");
    assert!(!run.root().exists(), "a refused anchor file left a run directory");
}

/// Without `--anchors`, init answers the built-in anchor prompts, and says
/// when too many replies were cut; `--anchors none` turns them off.
#[test]
fn builtin_anchors_are_used_unless_turned_off() {
    let dir = workspace("improve-builtin-anchors");
    let model = dir.file("base.trit");
    let init = |run: &str, extra: &[&str]| {
        let args = ["improve", "init", "-m", model.to_str().unwrap(), "--family", "repeat:2", "-o", run, "--gate-n", "4"];
        let settings = ["--test-n", "4", "--confirm-n", "4", "--set", "samples=2,max_new_tokens=4,reply_tokens=4"];
        trit_ok(1, &[&args[..], &settings, extra].concat())
    };
    let run = dir.file("builtin");
    let out = init(run.to_str().unwrap(), &[]);
    let base: serde_json::Value = serde_json::from_slice(&std::fs::read(run.join(files::BASE_EVAL)).unwrap()).unwrap();
    assert_eq!((base["anchors"]["guard"].as_u64(), base["anchors"]["distil"].as_u64()), (Some(64), Some(96)));
    assert_eq!(std::fs::read_to_string(run.join(files::ANCHORS)).unwrap().lines().count(), 160);
    // A random model's replies run to the end of their 4 tokens.
    assert!(out.contains("Anchors: 64 held out") && out.contains("anchor replies were cut at 4 tokens (anchors.reply_tokens)"), "{out}");
    let status = trit_ok(1, &["improve", "status", run.to_str().unwrap()]);
    assert!(status.contains("Anchors: 64 held out"), "{status}");
    let none = dir.file("none");
    let out = init(none.to_str().unwrap(), &["--anchors", "none"]);
    assert!(out.contains("Anchors: none") && !out.contains("cut at 4 tokens"), "{out}");
    assert!(!none.join(files::ANCHORS).exists());
    let base: serde_json::Value = serde_json::from_slice(&std::fs::read(none.join(files::BASE_EVAL)).unwrap()).unwrap();
    assert!(base.get("anchors").is_none(), "{base}");
    let status = trit_ok(1, &["improve", "status", none.to_str().unwrap()]);
    assert!(status.contains("Anchors: none"), "{status}");
}

/// A run initialised before anchors existed (no `anchors` section or guard
/// settings on them in its config.json, nor among the settings
/// base_eval.json stores) opens as a run without them.
#[test]
fn a_run_initialised_before_anchors_opens_without_them() {
    let dir = workspace("improve-before-anchors");
    let trainer = init(&dir, config(&dir, &["anchors.builtin=false"]));
    assert!(!trainer.dir().file(files::ANCHORS).exists());
    as_before_anchors(trainer.dir().root());
    let opened = SelfTrainer::open(trainer.dir().root()).unwrap();
    let base = opened.base_eval().unwrap();
    assert!(opened.anchors(&base).unwrap().is_none() && base.anchors.is_none());
    assert_eq!(opened.config().anchors, AnchorConfig::none());
    assert_eq!(opened.config().gate, GateConfig::default());
    let run = trainer.dir().root().to_str().unwrap();
    let (failed, err) = failure(trit(1, &["improve", "run", run, "--set", "anchors.builtin=true"]));
    assert!(failed && err.contains("'anchors.builtin' is fixed"), "{err}");
}

/// A round without a right sample trains nothing: neither replayed
/// examples nor anchor replies are drawn without examples of its own.
#[test]
fn a_round_without_a_rewarded_sample_trains_nothing() {
    let dir = workspace("improve-nothing-right");
    // Replies long enough for some distil anchors' to end.
    let settings = ["anchors.reply_tokens=96", "replay.distil=0.5", "schedule.rounds=1"];
    let mut trainer = init(&dir, with_anchors(&dir, &settings));
    let anchors = trainer.anchors(&trainer.base_eval().unwrap()).unwrap().unwrap();
    assert!(!anchors.records(1, 1, 0).is_empty(), "no complete reply to distil");
    let summary = trainer.run(false).unwrap();
    assert_eq!(summary.rounds.len(), 1, "{}", summary.stopped);
    let round = &summary.rounds[0];
    assert_eq!(round.reasons, ["no rewarded sample to train on"]);
    assert!(!round.accepted && round.examples == 0 && round.distilled == 0 && round.train.is_none() && round.gate.is_none(), "{round:?}");
    let rd = trainer.dir().round(1);
    assert_eq!(std::fs::read_to_string(rd.file(files::TRAIN)).unwrap(), "");
    assert!(!rd.file(files::ADAPTER).exists());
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
    let sets = ["--gate-n", "4", "--test-n", "4", "--confirm-n", "4", "--set", "samples=6,max_new_tokens=4,reply_tokens=4"];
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
