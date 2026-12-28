//! Tests of the settings of a run.

use super::*;
use crate::improve::Reward;

fn config() -> ImproveConfig {
    ImproveConfig::new("m.trit", vec!["arith:4x3".into()])
}

#[test]
fn settings_are_set_by_path_or_unique_name() {
    let mut c = config();
    let keys = c.apply(&["samples=8,lr=2e-4".into(), "gate.alpha=0.1".into(), "reward=shuffled".into()], false).unwrap();
    assert_eq!(keys, ["sampling.samples", "train.lr", "gate.alpha", "select.reward"]);
    assert_eq!((c.sampling.samples, c.train.lr, c.gate.alpha, c.select.reward), (8, 2e-4, 0.1, Reward::Shuffled));
    c.set("layers=14..").unwrap();
    c.set("train.layers=3").unwrap();
    assert_eq!(c.train.layers.unwrap().to_string(), "3");
    c.set(r#"targets=["q_proj","v_proj"]"#).unwrap();
    assert_eq!(c.train.targets, ["q_proj", "v_proj"]);
    assert_eq!(split_assignments(r#"targets=["a","b"],rounds=2,"#), [r#"targets=["a","b"]"#, "rounds=2"]);
    c.set("guard.path=general.txt").unwrap();
    assert_eq!(c.guard.path.as_deref(), Some(Path::new("general.txt")));
}

/// A list of names is also given as text, the names split at commas, as
/// `trit finetune --targets` takes them.
#[test]
fn lists_are_set_from_text() {
    let mut c = config();
    c.set("train.targets=q_proj").unwrap();
    assert_eq!(c.train.targets, ["q_proj"]);
    c.apply(&["train.targets=q_proj, v_proj,lr=1e-4".into()], false).unwrap();
    assert_eq!((&c.train.targets[..], c.train.lr), (&["q_proj".to_string(), "v_proj".to_string()][..], 1e-4));
    c.set("targets=all").unwrap();
    assert!(c.train.lora().targets.is_empty(), "every projection");
    c.set(r#"targets=["all"]"#).unwrap();
    assert!(c.train.lora().targets.is_empty(), "every projection");
    // Neither a list with a mistake in it nor an empty name is a projection.
    let before = c.clone();
    for (value, message) in [
        (r#"["q_proj""#, "json error: EOF while parsing a list"),
        (r#""q_proj","v_proj""#, "json error"),
        ("q_proj]", "json error"),
        ("", "an empty name in the list"),
        ("q_proj,,v_proj", "an empty name in the list"),
        ("5", "json error"),
    ] {
        let err = c.set(&format!("train.targets={value}")).unwrap_err().to_string();
        assert!(err.contains("train.targets") && err.contains(message), "{value}: {err}");
    }
    assert_eq!(c, before);
}

#[test]
fn bad_settings_are_refused() {
    let mut c = config();
    let err = |c: &mut ImproveConfig, a: &str, fixed: bool| c.apply(&[a.to_string()], fixed).unwrap_err().to_string();
    assert!(err(&mut c, "alpha=1", true).contains("ambiguous setting 'alpha': gate.alpha, train.alpha"));
    assert!(err(&mut c, "nope=1", true).contains("unknown setting 'nope'"));
    assert!(err(&mut c, "samples=many", true).contains("samples"));
    assert!(err(&mut c, "samples", true).contains("expected key=value"));
    assert!(err(&mut c, "samples=0", true).contains("sampling.samples must be from 1 to 1024, not 0"));
    assert!(err(&mut c, "temperature=-1", true).contains("'temperature' must be a number >= 0"));
    assert!(err(&mut c, "top_p=1.5", true).contains("'top_p' must be between 0 and 1"));
    assert!(err(&mut c, "seed=3", false).contains("'seed' is fixed"));
    assert!(err(&mut c, "sets.gate=3", false).contains("'sets.gate' is fixed"));
    assert!(err(&mut c, "max_new_tokens=64", false).contains("'sampling.max_new_tokens' is fixed"));
    // Nor through their section, even by leaving them out of it.
    assert!(err(&mut c, r#"sampling={"max_new_tokens":64}"#, false).contains("'sampling.max_new_tokens' is fixed"));
    assert!(err(&mut c, r#"guard={"tokens":5}"#, false).contains("'guard' is fixed"));
    c.apply(&["max_new_tokens=64".into()], true).unwrap();
    assert!(err(&mut c, r#"sampling={"samples":8}"#, false).contains("'sampling.max_new_tokens' is fixed"));
    c.apply(&[r#"sampling={"samples":8,"max_new_tokens":64}"#.into()], false).unwrap();
    assert_eq!((c.sampling.samples, c.sampling.max_new_tokens), (8, 64));
    assert!(err(&mut c, "max_greedy=85", false).contains("go.max_greedy must be in [0, 1]"));
    c.apply(&["sampling.tasks=64".into(), "train.max_len=64".into()], false).unwrap();
    c.apply(&["seed=3".into()], true).unwrap();
    assert_eq!(c.seed, 3);
}

/// Sizes too large to run and shares out of range are refused, before a
/// model is loaded (config.json is read from disk).
#[test]
fn settings_are_bounded() {
    let mut c = config();
    let err = |c: &mut ImproveConfig, a: &str| c.apply(&[a.to_string()], true).unwrap_err().to_string();
    for (assignment, message) in [
        ("sets.test=1000000000000", "sets.test must be at most 100000"),
        ("sets.gate=0", "sets.gate must be from 1 to 100000, not 0"),
        ("sampling.tasks=1000000000000", "sampling.tasks must be from 1 to 100000"),
        ("samples=2000", "sampling.samples must be from 1 to 1024"),
        ("max_new_tokens=100000000", "sampling.max_new_tokens must be from 1"),
        ("rounds=5000", "schedule.rounds must be at most 1000"),
        ("patience=0", "schedule.patience must be from 1 to 1000, not 0"),
        ("guard.seq_len=0", "guard.seq_len must be from 1"),
        ("train.rank=1000000000", "train.rank must be from 1 to 4096"),
        ("grad_accum=100000000", "train.grad_accum must be from 1 to 4096"),
        ("epochs=0", "train.epochs must be from 1"),
        ("gate.alpha=5", "gate.alpha must be in (0, 1], not 5"),
        ("gate.alpha=0", "gate.alpha must be in (0, 1], not 0"),
        ("perplexity_tolerance=3", "gate.perplexity_tolerance must be in [0, 1], not 3"),
        ("well_formed_alpha=-1", "gate.well_formed_alpha must be in (0, 1]"),
        ("truncation_tolerance=2", "gate.truncation_tolerance must be in [0, 1]"),
        ("min_delta=2", "gate.min_delta must be in [0, 1]"),
        ("family_min_delta=0.5", "gate.family_min_delta must be in [-1, 0]"),
        ("family_alpha=10", "gate.family_alpha must be in (0, 1]"),
        ("length_ratio=0", "gate.length_ratio must be a positive number"),
        ("curriculum.high=80", "curriculum.high must be in [0, 1]"),
        // Beyond the range of an f32, named even when another assignment follows.
        ("train.alpha=1e39,rounds=1", "train.alpha: 1e39 is out of range"),
        ("temperature=-1e39,samples=4", "sampling.temperature: -1e39 is out of range"),
        (r#"families=["arith:2x2","arith:3x3"]"#, "families: arith is named twice"),
    ] {
        assert!(err(&mut c, assignment).contains(message), "{assignment}: {}", err(&mut c, assignment));
    }
    // Sizes that fit alone but not together.
    let sets = ["sets.gate=100000".into(), "sets.test=100000".into(), "sets.confirm=10000".into(), "rounds=100".into()];
    assert!(c.apply(&sets, true).unwrap_err().to_string().contains("1210000 evaluation prompts per family"));
    let many = ["sampling.tasks=100000".into(), "samples=1000".into()];
    assert!(c.apply(&many, true).unwrap_err().to_string().contains("would sample 100100000 replies"));
    assert_eq!(c, config(), "nothing changes unless every assignment applies");
    // From a file, naming it.
    let dir = crate::testing::TempDir::new("improve-config-bounds");
    std::fs::write(dir.file("config.json"), r#"{"model": "m", "families": ["repeat:2"], "sets": {"test": 1000000000000}}"#).unwrap();
    let err = ImproveConfig::load(dir.file("config.json")).unwrap_err().to_string();
    assert!(err.contains("config.json") && err.contains("sets.test must be at most"), "{err}");
}

/// The settings M7 added are bounded as the others are.
#[test]
fn gate_settings_are_bounded() {
    let mut c = config();
    let err = |c: &mut ImproveConfig, a: &str| c.apply(&[a.to_string()], true).unwrap_err().to_string();
    for (assignment, message) in [
        ("anchors.guard_share=1.5", "anchors.guard_share must be in [0, 1], not 1.5"),
        ("anchors.guard_share=-0.1", "anchors.guard_share must be in [0, 1], not -0.1"),
        ("anchors.reply_tokens=0", "anchors.reply_tokens must be from 1 to 1048576, not 0"),
        ("gate.kl_limit=0", "gate.kl_limit must be a positive number of nats per token, not 0"),
        ("gate.kl_limit=-1", "gate.kl_limit must be a positive number of nats per token, not -1"),
        ("gate.entropy_ratio=50", "gate.entropy_ratio must be in [0, 1], not 50"),
        ("gate.entropy_slack=-1", "gate.entropy_slack must be a finite number of nats of at least 0, not -1"),
        ("replay.distil=1", "replay.distil must be in [0, 1)"),
        ("distil=-0.1", "replay.distil must be in [0, 1)"),
    ] {
        assert!(err(&mut c, assignment).contains(message), "{assignment}: {}", err(&mut c, assignment));
    }
    c.apply(&["guard_share=0".into(), "reply_tokens=64".into()], true).unwrap();
    assert_eq!((c.anchors.guard_share, c.anchors.reply_tokens), (0.0, 64));
    // A guard is relaxed with a large limit.
    c.apply(&["kl_limit=1e9".into(), "entropy_ratio=0".into(), "entropy_slack=0".into()], false).unwrap();
    assert_eq!((c.gate.kl_limit, c.gate.entropy_ratio, c.gate.entropy_slack), (1e9, 0.0, 0.0));
}

/// The anchors are sampled at init: none of their settings changes later.
#[test]
fn anchor_settings_are_fixed_at_init() {
    let mut c = config();
    let err = |c: &mut ImproveConfig, a: &str, fixed: bool| c.apply(&[a.to_string()], fixed).unwrap_err().to_string();
    assert!(err(&mut c, "anchors.builtin=false", false).contains("'anchors.builtin' is fixed"));
    assert!(err(&mut c, "reply_tokens=64", false).contains("'anchors.reply_tokens' is fixed"));
    assert!(err(&mut c, r#"anchors={"builtin":true}"#, false).contains("'anchors' is fixed"));
    // The guards' limits and the share distilled are not: rounds may change them.
    c.apply(&["kl_limit=0.3".into(), "entropy_slack=0.1".into(), "replay.distil=0.2".into()], false).unwrap();
    assert_eq!((c.gate.kl_limit, c.gate.entropy_slack, c.replay.distil), (0.3, 0.1, 0.2));
    c.apply(&["distil=0".into()], false).unwrap();
    assert_eq!(c.replay.distil, 0.0);
    // `path` names the guard text and the anchors alike: the full key is needed.
    assert!(err(&mut c, "path=g.txt", true).contains("ambiguous setting 'path': anchors.path, guard.path"));
    c.apply(&["anchors.path=a.txt".into(), "builtin=false".into()], true).unwrap();
    assert_eq!((c.anchors.path.as_deref(), c.anchors.builtin), (Some(Path::new("a.txt")), false));
    assert!(ImproveConfig::FILES.contains(&"anchors.path") && !c.fixed_settings(false).unwrap()["anchors"].to_string().contains("a.txt"));
}

/// A config.json written before anchors existed reads as a run without
/// them, whose stored fixed settings still match.
#[test]
fn a_config_without_anchors_has_none() {
    use crate::improve::AnchorConfig;
    assert_eq!(config().anchors, AnchorConfig::default());
    assert!(config().anchors.builtin && !config().anchors.is_none());
    let old: ImproveConfig = serde_json::from_str(r#"{"model": "m", "families": ["arith"]}"#).unwrap();
    assert_eq!(old.anchors, AnchorConfig::none());
    assert!(old.anchors.is_none());
    let mut stored = old.fixed_settings(false).unwrap();
    stored.remove("anchors");
    assert!(fixed_change(&stored, &old.fixed_settings(false).unwrap()).is_some());
    let mut filled = ImproveConfig::absent_fixed_settings(false).unwrap();
    filled.extend(stored);
    assert_eq!(fixed_change(&filled, &old.fixed_settings(false).unwrap()), None);
    // Whereas a run with anchors must have measured them.
    let new = ImproveConfig { anchors: AnchorConfig::default(), ..old };
    assert_eq!(fixed_change(&filled, &new.fixed_settings(false).unwrap()), Some("anchors"));
    let mut c = config();
    c.anchors.path = Some("anchors.txt".into());
    let root = std::env::temp_dir();
    assert_eq!(c.rooted(&root).anchors.path, Some(root.join("anchors.txt")));
}

#[test]
fn relative_paths_are_taken_from_a_root() {
    let root = std::env::temp_dir();
    let mut c = config();
    c.guard.path = Some(root.join("guard.txt"));
    let rooted = c.rooted(&root.join("run"));
    assert_eq!(rooted.model, root.join("run").join("m.trit"));
    assert_eq!((rooted.tokenizer, rooted.guard.path), (None, c.guard.path));
}

#[test]
fn configs_roundtrip_and_reject_unknown_fields() {
    let dir = crate::testing::TempDir::new("improve-config");
    let mut c = config();
    c.set("rounds=5").unwrap();
    c.save(dir.file("config.json")).unwrap();
    assert_eq!(ImproveConfig::load(dir.file("config.json")).unwrap(), c);
    std::fs::write(dir.file("bad.json"), r#"{"model": "m", "families": ["arith"], "gate": {"alpah": 1}}"#).unwrap();
    let err = ImproveConfig::load(dir.file("bad.json")).unwrap_err().to_string();
    assert!(err.contains("alpah"), "{err}");
    let partial: ImproveConfig = serde_json::from_str(r#"{"model": "m", "families": ["arith"]}"#).unwrap();
    assert_eq!(partial.sampling, RoundSampling::default());
}
