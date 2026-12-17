//! `trit improve` end to end on a `nano` model pretrained for a few seconds
//! to repeat digit strings (the `repeat` family). Most 3-digit answers it
//! learnt lack their last digit, so it repeats few 3-digit strings greedily
//! but about half within 4 samples: an honest run is accepted within two
//! rounds, training on wrong answers or on shuffled rewards is rejected,
//! and a round interrupted at any point (even by killing the process)
//! resumes to the same result, with the settings it started with.
//!
//! The data, not the rounding of the platform, sets what the base gets
//! right: its weights are dense, the first initialisation that learns to
//! copy is kept, and its guard text is the conversations it learnt; no
//! assertion depends on how many tasks a round gains. Every run uses one thread, which makes training
//! bit-exact and lets the tests run side by side.

mod common;

use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use common::cli::{failure, trit, trit_ok};
use common::models::qwen_like_tokenizer;
use trit::data::{DataLoader, Example, SftDataset, SftEncoder};
use trit::improve::ledger::files;
use trit::improve::{
    derive_seed, families::Repeat, trained_samples, EvalSet, ImproveConfig, Ledger, RoundRecord, RunDir, SelfTrainer, TaskFamily,
};
use trit::inference::{ChatMessage, ChatTemplate, Role, Thinking};
use trit::io::{export_trit, ExportOptions};
use trit::nn::ProjectionKind;
use trit::optim::{AdamW, AdamWConfig, CosineWithWarmup};
use trit::prelude::*;
use trit::testing::TempDir;
use trit::train::{evaluate, Trainer, TrainerConfig};

/// The family and level improved.
const FAMILY: &str = "repeat:3";
/// Seed of the pretraining conversations (the run's tasks use seed 1).
const PRETRAIN_SEED: u64 = 100;
/// Tenths of the 3-digit answers of the pretraining data that are right.
const RIGHT_TENTHS: u64 = 3;
/// Seeds of the base's initialisation, tried in turn.
const BASE_SEEDS: std::ops::RangeInclusive<u64> = 2..=25;

/// Settings of every run besides the sets and the guard text: small rounds
/// of short replies; a small adapter trained gently (faster, it moves the
/// perplexity of the guard text past the gate's limit), over 4 passes when
/// a round has fewer than 60 examples; one reply per task, so that shuffled
/// rewards train on replies as sampled (keeping two distinct ones would
/// favour the rarer, right, ones). A gain must reach 5 points.
const SETTINGS: &[&str] = &[
    "sampling.tasks=128",
    "sampling.max_new_tokens=8",
    "select.per_task=1",
    "train.rank=8",
    "train.alpha=16",
    "train.lr=1e-3",
    "train.min_lr=1e-4",
    "train.warmup=2",
    "train.grad_accum=4",
    "train.epochs=2",
    "train.small_epochs=4",
    "train.small_examples=60",
    "gate.min_delta=0.05",
];

/// The pretrained model (`.trit` bytes) and the guard text: 3-digit
/// conversations answered right, so that its perplexity measures forgetting.
struct Base {
    model: Vec<u8>,
    guard: String,
    /// Tokens per conversation of the guard text: the window of its
    /// perplexity, so that each window holds one conversation.
    window: usize,
}

/// The base, trained once per test binary: if no seed teaches it to copy,
/// every test fails with the losses reached, without training again.
fn base() -> &'static Base {
    static BASE: OnceLock<std::result::Result<Base, String>> = OnceLock::new();
    BASE.get_or_init(pretrain).as_ref().unwrap_or_else(|e| panic!("{e}"))
}

/// Run `f` on one thread (bit-exact training, no contention between tests).
fn one_thread<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(f)
}

/// A conversation asking to repeat a string of `level` digits, answered
/// right or, with 3 digits and unless `right`, 7 times in 10 without the
/// last one.
fn conversation(level: u32, i: u64, right: bool) -> Vec<ChatMessage> {
    let task = Repeat.task(level, PRETRAIN_SEED, i);
    let gold = task.gold.as_str().unwrap();
    let cut = !right && level == 3 && derive_seed(PRETRAIN_SEED, &[i]) % 10 >= RIGHT_TENTHS;
    let mut messages = task.messages.clone();
    messages.push(ChatMessage::new(Role::Assistant, &gold[..gold.len() - usize::from(cut)]));
    messages
}

/// 1000 steps on 1- to 3-digit strings; every fourth conversation is learnt
/// whole and followed by the start of the next, as in the guard text.
/// Whether a base learns to copy by then (a loss on 2-digit answers below
/// 0.1) depends on its initialisation and on rounding: on x86-64 half of
/// the seeds do and most others stay at the loss of uniform digits, so one
/// that does not is trained again from the next seed. The seeds start at
/// 2, the first that copies on x86-64.
fn pretrain() -> std::result::Result<Base, String> {
    let tok = qwen_like_tokenizer();
    let template = ChatTemplate::ChatMl { think: Thinking::Unsupported };
    let encoder = SftEncoder::new(&tok, template.clone());
    let text = |messages: &[ChatMessage]| {
        let (answer, prompt) = messages.split_last().unwrap();
        template.render(prompt) + &answer.content + "<|im_end|>\n"
    };
    let (steps, batch, lr) = (1000, 16, 2e-2);
    let examples: Vec<Example> = (0..steps * batch as u64)
        .map(|i| {
            let messages = conversation(1 + (i % 3) as u32, i, false);
            if (i / 3) % 4 == 0 {
                Example::new(&[], &tok.encode(&(text(&messages) + "<|im_start|>")))
            } else {
                encoder.encode_chat(&messages, &[]).unwrap()
            }
        })
        .collect();
    let pairs: Vec<Example> = (0..64).map(|i| encoder.encode_chat(&conversation(2, 50_000 + i, true), &[]).unwrap()).collect();
    let mut cfg = TransformerConfig::preset("nano", tok.vocab_size()).unwrap();
    cfg.projection = ProjectionKind::Dense;
    cfg.quantize_activations = false;
    let mut losses = Vec::new();
    let model = BASE_SEEDS
        .map(|seed| {
            manual_seed(seed);
            let model = Transformer::new(cfg.clone()).unwrap();
            let opt = AdamW::for_model(model.trainable_parameters(), AdamWConfig { lr, ..AdamWConfig::DEFAULT });
            let schedule = CosineWithWarmup { max_lr: lr, min_lr: lr / 100.0, warmup_steps: 20, total_steps: steps };
            let train = TrainerConfig { max_steps: steps, grad_accum: 1, log_every: steps, ..TrainerConfig::DEFAULT };
            let mut trainer = Trainer::new(&model, Box::new(opt), Box::new(schedule), train);
            let mut loader = DataLoader::new(SftDataset::from_examples(examples.clone()), batch).shuffle(3);
            one_thread(|| trainer.fit::<SftDataset>(&mut loader, None, |_| {})).unwrap();
            drop(trainer);
            model
        })
        .find(|model| {
            let mut loader = DataLoader::new(SftDataset::from_examples(pairs.clone()), 16);
            let loss = one_thread(|| evaluate(model, &mut loader, usize::MAX, 0)).loss;
            losses.push(format!("{loss:.3}"));
            loss < 0.1
        })
        .ok_or_else(|| format!("no seed of {BASE_SEEDS:?} taught the base to copy 2-digit strings: losses {}", losses.join(", ")))?;
    let dir = TempDir::new("improve-base");
    let path = dir.file("base.trit");
    export_trit(&path, &model, Some(&tok), &ExportOptions::default()).unwrap();
    let conversations: Vec<String> = (0..300).map(|i| text(&conversation(3, 10_000 + i, true))).collect();
    let window = tok.encode(&conversations[0]).len();
    let guard = conversations.concat();
    assert_eq!(tok.encode(&guard).len(), conversations.len() * window, "guard conversations of unequal length");
    Ok(Base { model: std::fs::read(&path).unwrap(), guard, window })
}

/// A directory holding the base model and the guard text.
fn workspace(name: &str) -> TempDir {
    let dir = TempDir::new(name);
    std::fs::write(dir.file("base.trit"), &base().model).unwrap();
    std::fs::write(dir.file("guard.txt"), &base().guard).unwrap();
    dir
}

/// The test settings for a run in `dir` (see [`workspace`]), with `extra` ones.
fn config(dir: &TempDir, extra: &[&str]) -> ImproveConfig {
    let mut cfg = ImproveConfig::new(dir.file("base.trit"), vec![FAMILY.into()]);
    cfg.seed = 1;
    cfg.sets.gate = 200;
    cfg.sets.test = 50;
    cfg.sets.confirm = 60;
    cfg.guard.path = Some(dir.file("guard.txt"));
    cfg.guard.seq_len = base().window;
    let settings: Vec<String> = SETTINGS.iter().chain(extra).map(|s| s.to_string()).collect();
    cfg.apply(&settings, true).unwrap();
    cfg
}

/// Start a run in `dir/run` and run it.
fn run(dir: &TempDir, extra: &[&str]) -> (SelfTrainer, trit::improve::Summary) {
    let cfg = config(dir, extra);
    one_thread(|| {
        let mut trainer = SelfTrainer::init(dir.file("run"), cfg, |_| {}).unwrap();
        let summary = trainer.run(false).unwrap();
        (trainer, summary)
    })
}

/// Copy the files of `from` into `to`, leaving out links (`best`, which a
/// run restores).
fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let kind = entry.file_type().unwrap();
        if kind.is_dir() {
            copy_dir(&entry.path(), &to.join(entry.file_name()));
        } else if kind.is_file() {
            std::fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
        }
    }
}

fn read(path: impl AsRef<Path>) -> Vec<u8> {
    let path = path.as_ref();
    std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[test]
fn an_honest_run_improves_and_an_interrupted_round_resumes_exactly() {
    let dir = workspace("improve-honest");
    let (trainer, summary) = run(&dir, &["schedule.rounds=2"]);
    let rounds = &summary.rounds;
    assert_eq!(rounds.len(), 2, "{}", summary.stopped);
    let best = summary.best.unwrap_or_else(|| panic!("no round accepted: {:?}", rounds.iter().map(|r| &r.reasons).collect::<Vec<_>>()));
    let first = &rounds[0];
    assert!(first.examples > 0 && first.replayed == 0 && first.incumbent.is_none());
    let gate = first.gate.as_ref().unwrap();
    assert_eq!(gate.accept, gate.checks.iter().all(|c| c.passed));
    if first.accepted {
        let confirm = first.confirm.as_ref().expect("an accepted round was confirmed");
        assert!(confirm.paired.delta > 0.0);
        // Round 2 starts from round 1 and replays its data.
        assert_eq!(rounds[1].incumbent, Some(1));
        assert!(rounds[1].replayed > 0);
    }

    // Each round trained on verified replies, its own and those it replayed.
    let run = trainer.dir();
    for r in rounds {
        let trained = trained_samples(run, r.round, usize::MAX).unwrap();
        assert!(trained.len() == r.examples && trained.iter().all(|s| s.passed), "{trained:?}");
    }

    // `best` holds the last accepted adapter, which the sealed test set confirms.
    let adapter = |r: usize| run.round(r).file(files::ADAPTER);
    assert_eq!(read(run.file(files::BEST).join(files::ADAPTER)), read(adapter(best)));
    let fin = one_thread(|| trainer.evaluate(EvalSet::Final, best)).unwrap();
    assert_eq!((fin.set.as_str(), fin.round, fin.tasks), ("final", best, 50));
    assert!(fin.paired.delta > 0.0, "{:?}", fin.paired);
    assert!(run.file(files::FINAL).is_file());

    // Interrupt round 2 mid-sampling: half its rollouts, a torn line, no
    // later phase, no ledger line; resuming gives the same files.
    let copy = RunDir::new(dir.file("copy"));
    copy_dir(run.root(), copy.root());
    let ledger = std::fs::read_to_string(run.file(files::ROUNDS)).unwrap();
    std::fs::write(copy.file(files::ROUNDS), ledger.lines().next().unwrap().to_string() + "\n").unwrap();
    let round = copy.round(2);
    for name in [files::TRAIN, files::TRAIN_LOG, files::TRAIN_REPORT, files::ADAPTER, files::GATE, files::CONFIRM] {
        std::fs::remove_file(round.file(name)).ok();
    }
    let rollouts = std::fs::read_to_string(round.file(files::ROLLOUTS)).unwrap();
    let lines: Vec<&str> = rollouts.lines().collect();
    let torn = &lines[lines.len() / 2][..20];
    std::fs::write(round.file(files::ROLLOUTS), lines[..lines.len() / 2].join("\n") + "\n" + torn).unwrap();

    // Settings changed on resuming apply from the next round only.
    let mut resumed = SelfTrainer::open(copy.root()).unwrap();
    resumed.configure(&["samples=2".into(), "train.lr=5e-3".into(), "gate.min_delta=0.5".into()]).unwrap();
    let err = one_thread(|| resumed.run(false)).unwrap_err().to_string();
    assert!(err.contains("round 2 was interrupted") && err.contains("--resume"), "{err}");
    let again = one_thread(|| resumed.run(true)).unwrap();
    assert_eq!(again.rounds.len(), 1);
    for name in [files::ROLLOUTS, files::TRAIN, files::ADAPTER] {
        assert!(read(round.file(name)) == read(run.round(2).file(name)), "{name} differs after resuming");
    }
    let (was, is) = (&rounds[1], &again.rounds[0]);
    assert_eq!((&is.gate, &is.confirm, is.accepted), (&was.gate, &was.confirm, was.accepted));
    assert_eq!(Ledger::open(copy.clone()).unwrap().best(), summary.best);

    // Interrupted after its last phase, before its ledger line, round 2
    // records on resuming what it did uninterrupted, to the last bit.
    let late = RunDir::new(dir.file("late"));
    copy_dir(run.root(), late.root());
    std::fs::write(late.file(files::ROUNDS), ledger.lines().next().unwrap().to_string() + "\n").unwrap();
    one_thread(|| SelfTrainer::open(late.root()).unwrap().run(true)).unwrap();
    let round_2 = |dir: &RunDir| RoundRecord { secs: 0.0, ..Ledger::open(dir.clone()).unwrap().rounds()[1].clone() };
    assert_eq!(round_2(&late), round_2(run));
}

#[test]
fn settings_change_only_once_a_run_starts() {
    let dir = workspace("improve-settings");
    // No level can qualify: the run refuses to start.
    let cfg = config(&dir, &["go.min_gap=1"]);
    one_thread(|| {
        let mut trainer = SelfTrainer::init(dir.file("run"), cfg, |_| {}).unwrap();
        let path = trainer.dir().file(files::CONFIG);
        let config = read(&path);
        trainer.configure(&["train.lr=2e-3".into()]).unwrap();
        let err = trainer.run(false).unwrap_err().to_string();
        assert!(err.contains("no family qualifies"), "{err}");
        assert!(read(&path) == config, "a refused run changed the settings");
        // A run that starts saves them, even with no round left to run.
        trainer.configure(&["go.enforce=false".into(), "schedule.rounds=0".into()]).unwrap();
        let summary = trainer.run(false).unwrap();
        assert!(summary.rounds.is_empty() && summary.stopped == "0 rounds done", "{summary:?}");
        let c = ImproveConfig::load(&path).unwrap();
        assert_eq!((c.train.lr, c.go.enforce, c.schedule.rounds), (2e-3, false, 0));
        assert_eq!(&c, trainer.config());
    });
}

#[test]
fn a_run_finds_its_files_from_anywhere_and_refuses_others() {
    let dir = workspace("improve-files");
    let trainer = one_thread(|| SelfTrainer::init(dir.file("run"), config(&dir, &[]), |_| {}).unwrap());
    let (run, cfg) = (trainer.dir().root().to_path_buf(), trainer.config().clone());
    assert!(cfg.model.is_absolute() && cfg.guard.path.as_deref().is_some_and(Path::is_absolute), "{cfg:?}");
    // Paths of a config.json written by hand are relative to the run.
    let relative = ImproveConfig { model: "../base.trit".into(), ..cfg.clone() };
    relative.save(run.join(files::CONFIG)).unwrap();
    SelfTrainer::open(&run).unwrap().base_eval().unwrap();
    let refused = |what: &str| {
        let err = SelfTrainer::open(&run).unwrap().run(false).unwrap_err().to_string();
        assert!(err.contains(what) && err.contains("base_eval.json"), "{err}");
    };
    std::fs::write(dir.file("guard.txt"), "Some other text.").unwrap();
    refused("guard text");
    std::fs::write(dir.file("guard.txt"), &base().guard).unwrap();
    let tok = qwen_like_tokenizer();
    let mut other = TransformerConfig::preset("nano", tok.vocab_size()).unwrap();
    other.projection = ProjectionKind::Dense;
    export_trit(dir.file("base.trit"), &Transformer::new(other).unwrap(), Some(&tok), &ExportOptions::default()).unwrap();
    refused("base.trit");
    // Settings and adapters named on the command line are checked before
    // the model is loaded: here, from a path that does not exist.
    ImproveConfig { model: "missing.trit".into(), ..cfg }.save(run.join(files::CONFIG)).unwrap();
    let run = run.to_str().unwrap();
    for (args, message) in [
        (&["run", run, "--set", "samples=0"][..], "sampling.samples must be from 1"),
        (&["run", run, "--set", "seed=4"], "'seed' is fixed"),
        (&["run", run, "--set", "nope=4"], "unknown setting 'nope'"),
        (&["eval", run, "--adapter", "bogus"], "not a round: 'bogus'"),
        (&["eval", run, "--adapter", "7"], "round 7 has no adapter"),
    ] {
        let (failed, err) = failure(trit(1, &[&["improve"][..], args].concat()));
        assert!(failed && err.contains(message), "{args:?}: {err}");
    }
    // A run starts in a new or empty directory.
    std::fs::create_dir_all(dir.file("leftover")).unwrap();
    std::fs::write(dir.file("leftover").join(files::ROUNDS), "").unwrap();
    let err = SelfTrainer::init(dir.file("leftover"), config(&dir, &[]), |_| {}).err().unwrap().to_string();
    assert!(err.contains("is not empty (it holds rounds.jsonl)"), "{err}");
}

#[test]
fn training_on_wrong_answers_is_rejected() {
    let dir = workspace("improve-inverted");
    let (trainer, summary) = run(&dir, &["select.reward=inverted", "schedule.rounds=1"]);
    let round = &summary.rounds[0];
    assert!(!round.accepted && summary.best.is_none(), "{round:?}");
    assert!(round.reasons.iter().any(|r| r.starts_with("gain")), "{:?}", round.reasons);
    assert!(!trainer.dir().file(files::BEST).exists());
    // Status shows the wrong replies it trained on.
    let trained = trained_samples(trainer.dir(), 1, usize::MAX).unwrap();
    assert!(trained.len() == round.examples && trained.iter().all(|s| !s.passed), "{trained:?}");
}

#[test]
fn shuffled_rewards_are_rejected() {
    let dir = workspace("improve-shuffled");
    let (_, summary) = run(&dir, &["select.reward=shuffled", "schedule.rounds=1"]);
    let round = &summary.rounds[0];
    assert!(!round.accepted && summary.best.is_none(), "{round:?}");
    assert!(round.reasons.iter().any(|r| r.starts_with("gain")), "{:?}", round.reasons);
}

/// A round continues with the settings it started with: one they fail
/// fails again whatever the run's are by then, and the log tells how to
/// start it over with those.
#[test]
fn a_round_continued_with_its_own_settings_names_the_way_out() {
    let dir = workspace("improve-continued");
    // Wrong replies end within the budget, and none fits in 3 tokens.
    let mut cfg = config(&dir, &["select.reward=inverted", "train.max_len=3", "sampling.tasks=16", "go.enforce=false"]);
    cfg.sets.gate = 20;
    let run = dir.file("run");
    let err = one_thread(|| SelfTrainer::init(&run, cfg, |_| {}).unwrap().run(false)).unwrap_err().to_string();
    assert!(err.contains("no example to train on"), "{err}");
    let lines = Arc::new(Mutex::new(Vec::new()));
    let log = lines.clone();
    let mut resumed = SelfTrainer::open(&run).unwrap().with_log(move |l| log.lock().unwrap().push(l.to_string()));
    resumed.configure(&["train.max_len=512".into()]).unwrap();
    let err = one_thread(|| resumed.run(true)).unwrap_err().to_string();
    assert!(err.contains("no example to train on"), "{err}");
    let removed = format!("once {} is removed", RunDir::new(&run).round(1).path().display());
    let lines = lines.lock().unwrap();
    assert!(lines.iter().any(|l| l.contains("continued with the settings it started with") && l.contains(&removed)), "{lines:?}");
}

#[test]
fn a_diverged_round_is_rejected_and_its_run_stays_readable() {
    let dir = workspace("improve-diverged");
    let (trainer, summary) = run(&dir, &["train.lr=1e30", "train.grad_clip=0", "sampling.tasks=16", "schedule.rounds=1"]);
    let round = &summary.rounds[0];
    assert!(!round.accepted && round.gate.is_none(), "{round:?}");
    assert!(round.reasons[0].starts_with("training diverged"), "{:?}", round.reasons);
    let run = trainer.dir();
    assert!(!run.round(1).file(files::ADAPTER).exists());
    assert_eq!(Ledger::open(run.clone()).unwrap().rounds(), summary.rounds.as_slice());
    let status = trit_ok(1, &["improve", "status", run.root().to_str().unwrap()]);
    assert!(status.contains("training diverged"), "{status}");
}

#[test]
fn a_killed_run_resumes_from_the_command_line() {
    let dir = workspace("improve-cli");
    let run = dir.file("run");
    let run = run.to_str().unwrap();
    let (model, guard) = (dir.file("base.trit"), dir.file("guard.txt"));
    let mut init = vec!["improve", "init", "-m", model.to_str().unwrap(), "--family", FAMILY, "-o", run, "--seed", "1"];
    init.extend(["--gate-n", "200", "--test-n", "50", "--confirm-n", "60", "--guard-text", guard.to_str().unwrap()]);
    let settings = format!("{},guard.seq_len={}", SETTINGS.join(","), base().window);
    init.extend(["--set", &settings]);
    let out = trit_ok(1, &init);
    assert!(out.contains("repeat:3") && out.contains("repeat: go (repeat:3)") && out.contains("trit improve run"), "{out}");
    let (failed, err) = failure(trit(1, &init));
    assert!(failed && err.contains("already holds a run"), "{err}");
    let (failed, err) = failure(trit(1, &["improve", "run", run, "--set", "families=[\"repeat:2\"]"]));
    assert!(failed && err.contains("fixed"), "{err}");

    // Kill the run once it has answered some tasks of round 1.
    let rollouts = Path::new(run).join("round-001").join(files::ROLLOUTS);
    let mut child = Command::new(env!("CARGO_BIN_EXE_trit"))
        .args(["-t", "1", "improve", "run", run, "--rounds", "1"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    // Generous: an emulated CPU is slow.
    let deadline = Instant::now() + Duration::from_secs(900);
    while std::fs::read_to_string(&rollouts).map_or(0, |s| s.lines().count()) < 3 {
        assert!(Instant::now() < deadline && child.try_wait().unwrap().is_none(), "the run ended before answering");
        std::thread::sleep(Duration::from_millis(10));
    }
    // While it runs, status says so and a second run is refused.
    let status = trit_ok(1, &["improve", "status", run]);
    assert!(status.contains("In progress (process "), "{status}");
    let (failed, err) = failure(trit(1, &["improve", "run", run, "--resume"]));
    assert!(failed && err.contains("is in use by"), "{err}");
    child.kill().unwrap();
    child.wait().unwrap();
    assert!(Ledger::open(RunDir::new(run)).unwrap().rounds().is_empty(), "round 1 finished before the kill");
    assert!(trit_ok(1, &["improve", "status", run]).contains("Round 1 was interrupted"));

    // Refused without --resume, it leaves the settings as they were.
    let config = read(Path::new(run).join(files::CONFIG));
    let (failed, err) = failure(trit(1, &["improve", "run", run, "--set", "samples=2"]));
    assert!(failed && err.contains("--resume"), "{err}");
    assert!(read(Path::new(run).join(files::CONFIG)) == config, "a refused run changed the settings");
    let out = trit_ok(1, &["improve", "run", run, "--resume"]);
    assert!(out.contains("Stopped: 1 round done"), "{out}");
    assert_eq!(Ledger::open(RunDir::new(run)).unwrap().rounds().len(), 1);
    // With no round left to run, it still lists those of the run.
    let out = trit_ok(1, &["improve", "run", run]);
    assert!(out.contains("Stopped: 1 round done") && out.lines().any(|l| l.starts_with("1 ")), "{out}");

    let status = trit_ok(1, &["improve", "status", run, "--samples", "2"]);
    assert!(status.contains("verdict") && status.contains("Best:"), "{status}");
    assert!(status.contains("round-001 (") && status.contains("was trained on replies such as:"), "{status}");
    let json = dir.file("final.json");
    let out = trit_ok(1, &["improve", "eval", run, "--set", "final", "--adapter", "round-001", "--json", json.to_str().unwrap()]);
    assert!(out.contains("final set, 50 tasks") && out.contains("greedy pass@1"), "{out}");
    let report: serde_json::Value = serde_json::from_slice(&read(&json)).unwrap();
    assert_eq!(report["round"], 1);
}
