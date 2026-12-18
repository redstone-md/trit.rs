//! `trit improve` end to end on a `nano` model pretrained for a few seconds
//! to repeat digit strings (the `repeat` family; see `common::improve`).
//! Most 3-digit answers it learnt lack their last digit, so it repeats few
//! 3-digit strings greedily but about half within 4 samples: an honest run
//! is accepted within two rounds, training on wrong answers or on shuffled
//! rewards is rejected, and a round interrupted at any point (even by
//! killing the process) resumes to the same result, with the settings it
//! started with. No assertion depends on how many tasks a round gains.

mod common;

use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::adapters::adapted;
use common::cli::{failure, trit, trit_ok};
use common::improve::{as_before_anchors, base, config, copy_dir, init, one_thread, read, rounds, run, workspace, FAMILY, SETTINGS};
use common::models::qwen_like_tokenizer;
use trit::improve::ledger::files;
use trit::improve::{
    trained_samples, AnchorConfig, EvalSet, Gate, GuardStats, ImproveConfig, Ledger, Perplexities, RoundRecord, RunDir, SelfTrainer,
    SetSizes,
};
use trit::io::{export_trit, ExportOptions};
use trit::nn::ProjectionKind;
use trit::prelude::*;

#[test]
fn an_honest_run_improves_and_an_interrupted_round_resumes_exactly() {
    let dir = workspace("improve-honest");
    let (trainer, summary) = run(&dir, &["schedule.rounds=2"]);
    let rounds = &summary.rounds;
    assert_eq!(rounds.len(), 2, "{}", summary.stopped);
    let best = summary.best.unwrap_or_else(|| panic!("no round accepted: {:?}", rounds.iter().map(|r| &r.reasons).collect::<Vec<_>>()));
    let first = &rounds[0];
    assert!(first.examples > 0 && first.replayed == 0 && first.incumbent.is_none());
    // Base replies to the 16 distil anchors make at most a tenth of the mix.
    assert!(first.distilled > 0 && first.distilled <= 16 && 9 * first.distilled <= first.examples + first.replayed, "{first:?}");
    let gate = first.gate.as_ref().unwrap();
    assert_eq!(gate.accept, gate.checks.iter().all(|c| c.passed));
    // The adapter moved the model on the 16 guard anchors, which the gate weighed.
    let drift = first.anchors.expect("the gate measured the anchors");
    let (kl, entropy, base_entropy) = (drift.kl, drift.entropy, drift.base_entropy);
    eprintln!(
        "round 1, {} examples and {} anchor replies: KL {kl:.5}, entropy {entropy:.5}, base's {base_entropy:.5}",
        first.examples, first.distilled
    );
    assert!(drift.is_finite() && drift.kl > 0.0 && drift.prompts == 16 && drift.tokens > 16, "{drift:?}");
    assert!(["kl", "entropy"].iter().all(|n| gate.checks.iter().any(|c| c.name == *n && c.detail.contains("nats per token"))));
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
    // It measured the adapter's drift from the base on the guard anchors.
    assert!(fin.anchors.is_some_and(|a| a.is_finite() && a.kl > 0.0 && a.prompts == 16), "{:?}", fin.anchors);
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
    // The same anchor replies distilled, and the same drift, to the last bit.
    assert_eq!((is.distilled, is.anchors), (was.distilled, was.anchors));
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

/// A random adapter with a large `B` drifts far from the base model on the
/// anchors and forgets the guard text, and the gate says so without a gain
/// to weigh; with `B = 0` it is the base model itself.
#[test]
fn a_random_adapter_is_caught_by_the_kl_and_perplexity_guards() {
    let dir = workspace("improve-random-adapter");
    let mut cfg = config(&dir, &[]);
    cfg.sets = SetSizes { gate: 10, test: 0, confirm: 10 };
    let trainer = init(&dir, cfg);
    let base = trainer.base_eval().unwrap();
    let (anchors, base_ppl) = (trainer.anchors(&base).unwrap().unwrap(), base.perplexity.unwrap());
    let gate = Gate::new(trainer.config().gate.clone());
    let judge = |b_std: f32| {
        one_thread(|| {
            let mut model = adapted(&dir.file("base.trit"), b_std);
            let drift = anchors.divergence(&mut model).unwrap();
            let candidate = trainer.policies().perplexity(&model).unwrap();
            let perplexity = Some(Perplexities { base: base_ppl, candidate });
            let guards = GuardStats { base_mean_tokens: base.gate.mean_tokens(), perplexity, anchors: Some(drift) };
            let decision = gate.decide(&base.gate, &base.gate, &guards).unwrap();
            let failed: Vec<String> = decision.checks.iter().filter(|c| !c.passed).map(|c| c.name.clone()).collect();
            (drift, candidate, failed, decision.reasons())
        })
    };
    let (fresh, ppl, failed, _) = judge(0.0);
    assert_eq!((fresh.kl, fresh.entropy, ppl), (0.0, fresh.base_entropy, base_ppl), "{fresh:?}");
    assert_eq!(failed, ["gain"]);
    let (random, _, failed, reasons) = judge(1.0);
    assert!(random.kl > trainer.config().gate.kl_limit, "{random:?}");
    assert!(failed.contains(&"kl".into()) && failed.contains(&"perplexity".into()), "{failed:?}");
    assert!(["kl: ", "perplexity: "].iter().all(|r| reasons.iter().any(|reason| reason.starts_with(r))), "{reasons:?}");
    assert!(judge(0.01).0.kl < random.kl);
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

/// Shuffled rewards are rejected, here in a run initialised before anchors
/// existed, which runs as a run without them.
#[test]
fn shuffled_rewards_are_rejected() {
    let dir = workspace("improve-shuffled");
    let mut cfg = config(&dir, &["select.reward=shuffled", "schedule.rounds=1"]);
    cfg.anchors = AnchorConfig::none();
    let run = init(&dir, cfg).dir().root().to_path_buf();
    as_before_anchors(&run);
    let (_, summary) = rounds(SelfTrainer::open(&run).unwrap());
    let round = &summary.rounds[0];
    assert!(!round.accepted && summary.best.is_none(), "{round:?}");
    assert!(round.reasons.iter().any(|r| r.starts_with("gain")), "{:?}", round.reasons);
    let checks = &round.gate.as_ref().unwrap().checks;
    assert!(["kl", "entropy"].iter().all(|n| checks.iter().any(|c| c.name == *n && c.passed && c.detail == "no anchors")), "{checks:?}");
    let ledger = std::fs::read_to_string(run.join(files::ROUNDS)).unwrap();
    assert!(round.anchors.is_none() && round.distilled == 0, "{round:?}");
    assert!(!ledger.contains("\"anchors\":") && !ledger.contains("\"distilled\":"), "{ledger}");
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
    let (model, guard, anchors) = (dir.file("base.trit"), dir.file("guard.txt"), dir.file("anchors.txt"));
    let mut init = vec!["improve", "init", "-m", model.to_str().unwrap(), "--family", FAMILY, "-o", run, "--seed", "1"];
    init.extend(["--gate-n", "200", "--test-n", "50", "--confirm-n", "60", "--guard-text", guard.to_str().unwrap()]);
    init.extend(["--anchors", anchors.to_str().unwrap()]);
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
    // Its examples: new + replayed + anchor replies.
    let round = Ledger::open(RunDir::new(run)).unwrap().rounds()[0].clone();
    let examples = format!(" {}+{}+{} ", round.examples, round.replayed, round.distilled);
    assert!(round.distilled > 0 && status.lines().any(|l| l.starts_with("1 ") && l.contains(&examples)), "{status}");
    let json = dir.file("final.json");
    let out = trit_ok(1, &["improve", "eval", run, "--set", "final", "--adapter", "round-001", "--json", json.to_str().unwrap()]);
    assert!(out.contains("final set, 50 tasks") && out.contains("greedy pass@1") && out.contains("Anchors: KL "), "{out}");
    let report: serde_json::Value = serde_json::from_slice(&read(&json)).unwrap();
    assert_eq!(report["round"], 1);
}
