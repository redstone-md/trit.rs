//! Task evaluation on a tiny random model of the `tiny` preset, exported to
//! `.trit` with a Qwen-like tokenizer: rollouts are reproducible, a sample
//! drawn after a resumed prefill or as a row is the one a fresh generator
//! draws and the one drawn for the bare prompt, replies decoded together
//! are those decoded one by one, every stored verdict can be recomputed (for
//! every built-in task family), and `trit eval-tasks` writes the same report
//! twice.

mod common;

use std::path::Path;

use serde_json::Value;

use common::models::{export_random, qwen_like_tokenizer};
use trit::dtype::DType;
use trit::improve::{
    families, families::Arith, EvalReport, Evaluation, Metrics, Reply, Rollout, RolloutConfig, RolloutSampler, Task, TaskFamily,
    TaskRollouts, TaskSpec, Throughput,
};
use trit::inference::{ChatTemplate, GenerationConfig, Generator, SamplingConfig, Thinking};
use trit::io::{load_model, LoadOptions};
use trit::memory::MemoryBudget;
use trit::prelude::*;
use trit::testing::TempDir;

const MAX_NEW: usize = 10;

/// Export a random `tiny` model with the tokenizer embedded to `path`.
fn export_tiny(path: &Path) {
    export_random(path, TransformerConfig::preset("tiny", qwen_like_tokenizer().vocab_size()).unwrap(), 42);
}

fn load_tiny(dir: &TempDir) -> Transformer {
    let path = dir.file("tiny.trit");
    export_tiny(&path);
    load_model(&path, &LoadOptions::default()).unwrap().model
}

fn config(samples: usize) -> RolloutConfig {
    RolloutConfig { samples, max_new_tokens: MAX_NEW, seed: 5, ..RolloutConfig::default() }
}

fn template() -> ChatTemplate {
    ChatTemplate::ChatMl { think: Thinking::Unsupported }
}

#[test]
fn rollouts_are_reproducible_and_independent_of_order_and_sample_count() {
    let dir = TempDir::new("eval-tasks-rollouts");
    let (model, tok) = (load_tiny(&dir), qwen_like_tokenizer());
    let tasks = TaskSpec::parse("arith:2x1+3x2").unwrap().tasks(2, 9);
    let mut sampler = RolloutSampler::new(&model, &tok, template(), config(3));
    let first: Vec<_> = tasks.iter().map(|t| sampler.rollouts(&Arith, t).unwrap()).collect();

    let mut fewer = RolloutSampler::new(&model, &tok, template(), config(2));
    for (task, earlier) in tasks.iter().zip(&first).rev() {
        let again = fewer.rollouts(&Arith, task).unwrap();
        assert_eq!(again.greedy, earlier.greedy);
        assert_eq!(again.samples[..], earlier.samples[..2]);
        assert_eq!(again.prompt_tokens, earlier.prompt_tokens);
    }
    let seeds: Vec<Option<u64>> = first[0].samples.iter().map(|s| s.seed).collect();
    assert_eq!(seeds, (0..3).map(|k| Some(config(3).sample_seed(&tasks[0], k))).collect::<Vec<_>>());
    for r in &first {
        assert!(r.samples.iter().any(|s| s.tokens != r.greedy.as_ref().unwrap().tokens), "samples vary");
    }

    let end = [tok.token_id("<|im_end|>").unwrap(), tok.eos_id().unwrap()];
    for r in first.iter().flat_map(|r| r.replies()) {
        assert!(r.tokens.len() <= MAX_NEW);
        let stopped = r.tokens.last().is_some_and(|t| end.contains(t));
        assert_eq!(r.truncated, !stopped, "{:?}", r.tokens);
    }
}

#[test]
fn every_sample_is_the_one_a_fresh_generator_draws() {
    let dir = TempDir::new("eval-tasks-fresh");
    let (model, tok) = (load_tiny(&dir), qwen_like_tokenizer());
    let cfg = config(3);
    let task = Arith.task(4, 1, 0);
    // Resumed from the prompt one after another, or rows of one batch.
    let answer = |rows| RolloutSampler::new(&model, &tok, template(), cfg.clone()).with_rows(rows).rollouts(&Arith, &task).unwrap();
    let rollouts = answer(false);
    assert_eq!(answer(true), rollouts);
    let ids = RolloutSampler::new(&model, &tok, template(), cfg.clone()).prompt(&task).unwrap();
    assert_eq!(ids, tok.encode(&template().render(&task.messages)));
    let stops = vec![tok.token_id("<|im_end|>").unwrap(), tok.eos_id().unwrap()];
    for (k, sample) in rollouts.samples.iter().enumerate() {
        let sampling = SamplingConfig { seed: Some(cfg.sample_seed(&task, k)), ..cfg.sampling.clone() };
        let gen_cfg = GenerationConfig {
            max_new_tokens: MAX_NEW,
            sampling,
            eos_id: None,
            stop_tokens: stops.clone(),
            checkpoint_before: None,
            logprobs: None,
        };
        let mut fresh = Generator::new(&model, ids.len() + MAX_NEW).unwrap();
        let out = fresh.generate(&ids, &gen_cfg, |_| true).unwrap();
        assert_eq!(out.tokens, sample.tokens, "sample {k}");
    }
}

#[test]
fn a_bare_prompt_gets_the_reply_its_task_gets() {
    let dir = TempDir::new("eval-tasks-reply");
    let (model, tok) = (load_tiny(&dir), qwen_like_tokenizer());
    let cfg = config(3);
    let tasks = TaskSpec::parse("arith:2x1+3x2").unwrap().tasks(2, 9);
    for rows in [false, true] {
        let mut sampler = RolloutSampler::new(&model, &tok, template(), cfg.clone()).with_rows(rows);
        let rollouts: Vec<_> = tasks.iter().map(|t| sampler.rollouts(&Arith, t).unwrap()).collect();
        let reply = |r: &Rollout| Reply { text: r.text.clone(), tokens: r.tokens.clone(), truncated: r.truncated };
        // The last task's prompt first and the samples before the greedy reply:
        // every reply starts from a reset cache, whatever it held.
        let before = sampler.throughput().clone();
        let mut prompts = 0;
        for (task, r) in tasks.iter().zip(&rollouts).rev() {
            let prompt = sampler.prompt(task).unwrap();
            for (k, sample) in r.samples.iter().enumerate().rev() {
                let got = sampler.reply(&prompt, Some(cfg.sample_seed(task, k))).unwrap();
                assert_eq!(got, reply(sample), "rows {rows}, task {}, sample {k}", task.id);
            }
            assert_eq!(sampler.reply(&prompt, None).unwrap(), reply(r.greedy.as_ref().unwrap()), "rows {rows}, task {}", task.id);
            prompts += r.replies().count() * prompt.len();
        }
        let fed = sampler.throughput().since(&before);
        assert_eq!((fed.prefill_tokens, fed.resumed_tokens, fed.most_rows), (prompts, 0, if rows { 4 } else { 1 }));
    }
}

/// The replies of `sampler` to `tasks` and what it processed for them.
fn answers(mut sampler: RolloutSampler, tasks: &[Task]) -> (Vec<TaskRollouts>, Throughput) {
    let replies = tasks.iter().map(|t| sampler.rollouts(&Arith, t).unwrap()).collect();
    (replies, sampler.throughput().clone())
}

#[test]
fn replies_decoded_together_are_those_decoded_one_by_one() {
    let dir = TempDir::new("eval-tasks-rows");
    let (model, tok) = (load_tiny(&dir), qwen_like_tokenizer());
    let tasks = TaskSpec::parse("arith:2x1+3x2").unwrap().tasks(2, 11);
    let sampler = || RolloutSampler::new(&model, &tok, template(), config(5)).with_cache(DType::F32).unwrap();
    // Room for the caches of two rows of the longest prompt, and not for three of any.
    let longest = tasks.iter().map(|t| sampler().prompt(t).unwrap().len()).max().unwrap();
    let row = model.config().kv_cache_bytes(1, longest + MAX_NEW, DType::F32, 0);
    let pairs = MemoryBudget { total: u64::MAX, available: 2 * row };
    let (one_by_one, alone) = answers(sampler().with_rows(false), &tasks);
    let (rows, together) = answers(sampler().with_rows(true), &tasks);
    let (pairs, paired) = answers(sampler().with_rows(true).with_memory(pairs), &tasks);
    assert!(rows == one_by_one && pairs == one_by_one);
    // Greedy and 5 samples: 6 rows, or 3 groups of 2 resuming twice per task, or 5 resumes.
    assert_eq!([together.most_rows, alone.most_rows, paired.most_rows], [6, 1, 2]);
    assert_eq!([together.resumed_tokens, paired.resumed_tokens, alone.resumed_tokens], [0, 4 * 2, 4 * 5]);
    let prompts: usize = one_by_one.iter().map(|t| t.prompt_tokens).sum();
    assert_eq!([together.prefill_tokens, paired.prefill_tokens, alone.prefill_tokens], [prompts; 3]);
    let generated: usize = one_by_one.iter().flat_map(|t| t.replies()).map(|r| r.tokens.len()).sum();
    assert_eq!([together.generated_tokens, paired.generated_tokens], [generated; 2]);
    assert!(together.decode_passes < alone.decode_passes, "{} passes, {} one by one", together.decode_passes, alone.decode_passes);
    // A pass, the prompt's included, gives each of the rows at most a token.
    for t in [&together, &paired, &alone] {
        assert!(t.generated_tokens <= t.decode_passes * t.most_rows, "{t:?}");
    }
}

#[test]
fn replies_beyond_the_most_rows_decode_in_groups() {
    let dir = TempDir::new("eval-tasks-groups");
    let (model, tok) = (load_tiny(&dir), qwen_like_tokenizer());
    let tasks = TaskSpec::parse("arith:2x1").unwrap().tasks(2, 3);
    let sampler = |rows| RolloutSampler::new(&model, &tok, template(), config(20)).with_rows(rows);
    let (rows, together) = answers(sampler(true), &tasks);
    assert_eq!(rows, answers(sampler(false), &tasks).0);
    // 21 replies: a group of 16, then one of 5 resuming from the prompt.
    assert_eq!((together.most_rows, together.resumed_tokens), (16, tasks.len()));
}

#[test]
fn replies_without_a_token_limit_run_to_the_end_of_the_context() {
    let dir = TempDir::new("eval-tasks-unlimited");
    let (model, tok) = (load_tiny(&dir), qwen_like_tokenizer());
    let task = Arith.task(1, 3, 0);
    let answer = |max_new_tokens| {
        let cfg = RolloutConfig { max_new_tokens, ..config(2) };
        RolloutSampler::new(&model, &tok, template(), cfg).rollouts(&Arith, &task).unwrap()
    };
    let unlimited = answer(usize::MAX);
    let max_seq_len = model.config().max_seq_len;
    assert_eq!(unlimited, answer(max_seq_len));
    let room = max_seq_len - unlimited.prompt_tokens;
    assert!(unlimited.replies().any(|r| r.truncated), "some reply reaches the end of the context");
    for r in unlimited.replies() {
        assert!(r.tokens.len() <= room);
        assert_eq!(r.truncated, r.tokens.len() == room, "{} of {room} tokens", r.tokens.len());
    }
}

#[test]
fn evaluation_reports_levels_and_recomputable_verdicts() {
    let dir = TempDir::new("eval-tasks-report");
    let (model, tok) = (load_tiny(&dir), qwen_like_tokenizer());
    let eval = Evaluation { specs: vec![TaskSpec::parse("arith:2x1-2x2").unwrap()], tasks_per_level: 3, seed: 2 };
    assert_eq!(eval.len(), 6);
    // One by one, as the resumes counted below say.
    let mut sampler = RolloutSampler::new(&model, &tok, template(), config(2)).with_rows(false);
    let mut seen = Vec::new();
    let report = eval.run(&mut sampler, |i, label, r| seen.push((i, r.task.id, label.to_string()))).unwrap();
    assert_eq!(seen.iter().map(|s| s.0).collect::<Vec<_>>(), (0..6).collect::<Vec<_>>());
    assert_eq!(report.tasks.iter().map(|t| t.task.id).collect::<Vec<_>>(), seen.iter().map(|s| s.1).collect::<Vec<_>>());
    assert_eq!(seen.iter().map(|s| s.2.as_str()).collect::<Vec<_>>(), [["arith:2x1"; 3], ["arith:2x2"; 3]].concat());
    assert_eq!(report.levels.iter().map(|l| l.label.as_str()).collect::<Vec<_>>(), ["arith:2x1", "arith:2x2"]);
    assert_eq!(report.levels[1].metrics, Metrics::of(&report.tasks[3..]));
    assert_eq!(report.overall, Metrics::of(&report.tasks));
    assert_eq!((report.overall.tasks, report.overall.samples), (6, 2));
    let generated: usize = report.tasks.iter().flat_map(|t| t.replies()).map(|r| r.tokens.len()).sum();
    assert_eq!(report.throughput.generated_tokens, generated);
    // Each prompt is prefilled once; the two later replies of a task feed its last token again.
    let prompts: usize = report.tasks.iter().map(|t| t.prompt_tokens).sum();
    assert_eq!((report.throughput.prefill_tokens, report.throughput.resumed_tokens), (prompts, 6 * 2));
    assert_verdicts_recompute(&report, &template());
    let huge = Evaluation { specs: vec![TaskSpec::parse("arith:2x1").unwrap()], tasks_per_level: usize::MAX, seed: 2 };
    assert!(huge.run(&mut sampler, |_, _, _| panic!("no task is answered")).is_err());
    // Timings aside (serde_json may read arbitrary floats back off by an ulp), the report survives JSON.
    let untimed = EvalReport { throughput: Default::default(), secs: 0.0, ..report };
    let json = serde_json::to_string(&untimed).unwrap();
    assert_eq!(serde_json::from_str::<EvalReport>(&json).unwrap(), untimed);
}

/// Check every stored verdict against the family's verdict on the reply's
/// answer: what follows `</think>` (nothing without it) when the template
/// opens a reasoning block, else the whole reply; failed when cut.
fn assert_verdicts_recompute(report: &EvalReport, template: &ChatTemplate) {
    for t in &report.tasks {
        let family = families::by_name(&t.task.family).unwrap();
        for r in t.replies() {
            let answer = if template.reasoning() {
                r.text.split_once("</think>").map_or("", |(_, answer)| answer.trim_start())
            } else {
                r.text.as_str()
            };
            let verdict = family.verify(&t.task, answer);
            assert_eq!(r.verdict, if r.truncated { verdict.truncated() } else { verdict }, "{:?}", r.text);
        }
    }
}

/// A random model solves nothing: this checks the plumbing of every family
/// (prompt layout, system messages, verdicts, determinism), not skill.
#[test]
fn every_family_runs_on_a_tiny_model_with_recomputable_verdicts() {
    let dir = TempDir::new("eval-tasks-families");
    let (path, tok) = (dir.file("tiny-4k.trit"), qwen_like_tokenizer());
    // Byte-level tokens: a `call6` prompt is about 1,800 of them.
    let config4k = TransformerConfig { max_seq_len: 4096, ..TransformerConfig::preset("tiny", tok.vocab_size()).unwrap() };
    export_random(&path, config4k, 42);
    let model = load_model(&path, &LoadOptions::default()).unwrap().model;
    let specs = ["arith:1", "repeat:2", "countdown:2+4", "extract:json2+call6"].map(|s| TaskSpec::parse(s).unwrap());
    let eval = Evaluation { specs: specs.into(), tasks_per_level: 2, seed: 6 };
    let run = || eval.run(&mut RolloutSampler::new(&model, &tok, template(), config(2)), |_, _, _| {}).unwrap();
    let report = run();
    let labels: Vec<&str> = report.levels.iter().map(|l| l.label.as_str()).collect();
    assert_eq!(labels, ["arith:2x1", "repeat:2", "countdown:2", "countdown:4", "extract:json2", "extract:call6"]);
    assert!(report.tasks.iter().all(|t| t.replies().count() == 3));
    // As written to the report file: the verdicts recompute and every task
    // keeps what its family needs to pass a right reply.
    let stored: EvalReport = serde_json::from_str(&serde_json::to_string(&report).unwrap()).unwrap();
    assert_verdicts_recompute(&stored, &template());
    // Greedy replies swapped for reference ones, which only their own family passes.
    let mut solved = stored.clone();
    for t in &mut solved.tasks {
        let family = families::by_name(&t.task.family).unwrap();
        let text = family.reference_reply(&t.task).unwrap();
        let verdict = family.verify(&t.task, &text);
        assert!(verdict.passed, "{:?}", t.task);
        let greedy = t.greedy.as_mut().unwrap();
        (greedy.text, greedy.truncated, greedy.verdict) = (text, false, verdict);
    }
    assert_verdicts_recompute(&solved, &template());
    let call = report.tasks.iter().find(|t| t.task.family == "extract" && t.task.level == 8).unwrap();
    assert!(template().render(&call.task.messages).contains("<tools>"));
    let untimed = |r: EvalReport| EvalReport { throughput: Default::default(), secs: 0.0, ..r };
    assert_eq!(untimed(run()), untimed(report));
}

#[test]
fn replies_of_reasoning_templates_are_verified_after_the_reasoning() {
    let dir = TempDir::new("eval-tasks-think");
    let (model, tok) = (load_tiny(&dir), qwen_like_tokenizer());
    let eval = Evaluation { specs: vec![TaskSpec::parse("arith:2x1").unwrap()], tasks_per_level: 2, seed: 4 };
    for (think, reply_start) in [(Thinking::Skip, "<think>\n\n</think>\n\n"), (Thinking::Open, "<think>\n")] {
        let template = ChatTemplate::ChatMl { think };
        let mut sampler = RolloutSampler::new(&model, &tok, template.clone(), config(2));
        let report = eval.run(&mut sampler, |_, _, _| {}).unwrap();
        let prompt = template.render(&report.tasks[0].task.messages);
        assert!(prompt.ends_with(&format!("<|im_start|>assistant\n{reply_start}")), "{prompt:?}");
        assert_eq!(sampler.prompt(&report.tasks[0].task).unwrap(), tok.encode(&prompt));
        assert_eq!(report.settings.template, format!("{template:?}"));
        assert_verdicts_recompute(&report, &template);
    }
}

/// Run `trit eval-tasks` with `args`, returning its stdout (or its stderr as the error).
fn eval_tasks(args: &[&str]) -> std::result::Result<String, String> {
    let (ok, stdout, stderr) = eval_tasks_with(&[], args);
    if ok {
        Ok(stdout)
    } else {
        Err(stderr)
    }
}

/// Run `trit eval-tasks` with `args` and the environment variables `env`:
/// whether it succeeded, its stdout and its stderr.
fn eval_tasks_with(env: &[(&str, &str)], args: &[&str]) -> (bool, String, String) {
    let out = common::cli::trit_with_env(2, env, &[&["eval-tasks"], args].concat());
    let text = |b: Vec<u8>| String::from_utf8(b).unwrap();
    (out.status.success(), text(out.stdout), text(out.stderr))
}

/// A report without its timings.
fn untimed(path: &Path) -> Value {
    let mut v: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let o = v.as_object_mut().unwrap();
    o.remove("secs");
    o.remove("throughput");
    v
}

#[test]
fn cli_writes_the_same_report_twice() {
    let dir = TempDir::new("eval-tasks-cli");
    let model = dir.file("tiny.trit");
    export_tiny(&model);
    // Decoding the replies to a task (greedy and 2 samples) together or one
    // by one gives the same report; a value of TRIT_ROWS that is no switch
    // is ignored with a warning.
    let run = |rows: &str, json: &Path| {
        let (m, j) = (model.to_str().unwrap(), json.to_str().unwrap());
        let args = ["-m", m, "--family", "arith:2x1,arith:3x2", "--n", "2", "--samples", "2", "--max-new", "6", "--seed", "3", "--json", j];
        let (ok, stdout, stderr) = eval_tasks_with(&[("TRIT_ROWS", rows)], &args);
        assert!(ok, "{stderr}");
        (stdout, stderr)
    };
    let (a, b, c) = (dir.file("a.json"), dir.file("b.json"), dir.file("c.json"));
    let (table, _) = run("off", &a);
    let (together, _) = run("on", &b);
    let (_, warned) = run("maybe", &c);
    assert_eq!(untimed(&a), untimed(&b));
    assert_eq!(untimed(&a), untimed(&c));
    assert!(table.contains("tok/s decode, one reply at a time;"), "{table}");
    assert!(together.contains("tokens per pass, up to 3 replies together;"), "{together}");
    assert!(warned.contains("TRIT_ROWS=maybe is neither on, off, 1 nor 0; ignored"), "{warned}");
    for column in ["greedy", "samples", "pass@1", "format", "lenient", "pass@2", "maj@2", "arith:2x1", "arith:3x2", "all"] {
        assert!(table.contains(column), "{column} missing from\n{table}");
    }
    let report = untimed(&a);
    assert_eq!(report["tasks"].as_array().unwrap().len(), 4);
    assert_eq!(report["tasks"][0]["samples"].as_array().unwrap().len(), 2);
    assert_eq!(report["settings"]["rollout"]["sampling"]["temperature"].as_f64(), Some(0.7));
    assert_eq!(report["overall"]["samples"], 2);

    let m = model.to_str().unwrap();
    let err = eval_tasks(&["-m", m, "--family", "nope"]).unwrap_err();
    assert!(err.contains("unknown task family 'nope'"), "{err}");
    let err = eval_tasks(&["-m", m, "--family", "arith:7x7"]).unwrap_err();
    assert!(err.contains("no level '7x7'"), "{err}");
    let err = eval_tasks(&["-m", m, "--family", "arith", "--n", "0"]).unwrap_err();
    assert!(err.contains("'--n <N>': must be at least 1"), "{err}");
    // Sampling settings are checked before the model loads.
    let missing = dir.file("missing.trit");
    for (flag, value) in [("--temp", "nan"), ("--top-p", "1.5"), ("--min-p", "2")] {
        let err = eval_tasks(&["-m", missing.to_str().unwrap(), "--family", "arith", flag, value]).unwrap_err();
        assert!(err.contains("must be") && !err.contains("missing.trit"), "{flag} {value}: {err}");
    }
}

#[test]
fn cli_lays_out_prompts_as_chat_commands_do() {
    let dir = TempDir::new("eval-tasks-layout");
    let model = dir.file("tiny.trit");
    export_tiny(&model);
    let template = |extra: &[&str]| {
        let json = dir.file("layout.json");
        let (m, j) = (model.to_str().unwrap(), json.to_str().unwrap());
        let args = [&["-m", m, "--family", "arith:2x1", "--n", "1", "--samples", "0", "--max-new", "2", "--json", j], extra].concat();
        eval_tasks(&args).unwrap();
        untimed(&json)["settings"]["template"].as_str().unwrap().to_string()
    };
    assert_eq!(template(&[]), format!("{:?}", ChatTemplate::ChatMl { think: Thinking::Unsupported }));
    let plain = template(&["--template", "plain", "--user-prefix", "Q: ", "--assistant-prefix", "A:"]);
    assert_eq!(plain, format!("{:?}", ChatTemplate::Plain { user: "Q: ".into(), assistant: "A:".into() }));
}

#[test]
fn cli_rejects_task_sets_too_large_to_report_before_loading_the_model() {
    let dir = TempDir::new("eval-tasks-huge");
    let missing = dir.file("missing.trit");
    let n = usize::MAX.to_string();
    for family in ["arith:2x1", "arith"] {
        let err = eval_tasks(&["-m", missing.to_str().unwrap(), "--family", family, "--n", &n]).unwrap_err();
        assert!(err.contains("more than a report can hold"), "{err}");
    }
}

#[test]
fn cli_checks_the_report_destination_before_loading_the_model() {
    let dir = TempDir::new("eval-tasks-json");
    let missing = dir.file("missing.trit");
    let json = dir.file("no-such-dir").join("report.json");
    let err = eval_tasks(&["-m", missing.to_str().unwrap(), "--family", "arith:2x1", "--json", json.to_str().unwrap()]).unwrap_err();
    assert!(err.contains(&format!("{}: ", json.display())), "{err}");
    let err = eval_tasks(&["-m", missing.to_str().unwrap(), "--family", "arith:2x1", "--json", dir.path().to_str().unwrap()]).unwrap_err();
    assert!(err.contains("is a directory"), "{err}");
}
