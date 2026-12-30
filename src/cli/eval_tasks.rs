//! `trit eval-tasks`: accuracy of a model on machine-checked task families.

use std::io::Write;
use std::path::PathBuf;

use clap::Args;

use super::common::{describe, CacheArgs, ModelArgs};
use super::parse::positive;
use super::template::LayoutArgs;
use trit::improve::{EvalReport, Evaluation, Metrics, ReplyStats, RolloutConfig, RolloutSampler, TaskRollouts, TaskSpec};
use trit::inference::SamplingConfig;
use trit::storage::{check_writable, write_json};
use trit::Result;

#[derive(Args)]
pub struct EvalTasksArgs {
    #[command(flatten)]
    pub model: ModelArgs,
    #[command(flatten)]
    pub cache: CacheArgs,
    #[command(flatten)]
    pub layout: LayoutArgs,
    /// Task families and levels: `arith` (every level), `arith:4x3`,
    /// `arith:2x2-4x3` or `arith:2x2+4x3`, levels by name or number;
    /// several separated by commas. Families: `arith` (products, levels
    /// `2x1` to `5x5` digits per factor), `repeat` (writing back 1 to 12
    /// digits, levels by their number), `countdown` (an expression that
    /// makes a target from 2 to 4 given numbers, levels by their count),
    /// `extract` (the fields of a note as a JSON object, levels `json2` to
    /// `json6`, or as a call of an offered tool, `call2` to `call6`; levels
    /// by name only), `python` (a function of 1 to 4 steps, run in a
    /// container: needs docker or podman) and `manual` (a program in a
    /// made-up language, with the manual's page, `page1` to `page3` steps,
    /// the whole manual, `book1` to `book3`, or none, `bare2`).
    #[arg(long, value_delimiter = ',', required = true)]
    pub family: Vec<String>,
    /// Tasks per level.
    #[arg(long, default_value_t = 100, value_parser = positive)]
    pub n: usize,
    /// Seed of the tasks and of the samples' seeds.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Sampled replies per task besides the greedy one (0: greedy only).
    #[arg(long, default_value_t = RolloutConfig::DEFAULT_SAMPLES)]
    pub samples: usize,
    /// Temperature of the samples.
    #[arg(long = "temp", visible_alias = "temperature", default_value_t = RolloutConfig::SAMPLING.temperature)]
    pub temperature: f32,
    /// Sample only among this many most likely tokens (0: no limit).
    #[arg(long, default_value_t = RolloutConfig::SAMPLING.top_k)]
    pub top_k: usize,
    /// Sample only among the most likely tokens whose probabilities add up to this (1: no limit).
    #[arg(long, default_value_t = RolloutConfig::SAMPLING.top_p)]
    pub top_p: f32,
    /// Leave out tokens less likely than this share of the most likely one (0: none).
    #[arg(long, default_value_t = RolloutConfig::SAMPLING.min_p)]
    pub min_p: f32,
    /// Most tokens per reply; longer replies are cut and fail.
    #[arg(long, default_value_t = RolloutConfig::DEFAULT_MAX_NEW_TOKENS)]
    pub max_new: usize,
    /// Let models that reason (`<think>`) do so before answering; only the
    /// answer after the reasoning is verified (default: an empty reasoning
    /// block is pre-filled, so they answer directly).
    #[arg(long)]
    pub think: bool,
    /// Write the report, with every reply and verdict, as JSON.
    #[arg(long)]
    pub json: Option<PathBuf>,
    /// Print every reply.
    #[arg(short, long)]
    pub verbose: bool,
}

impl EvalTasksArgs {
    /// The rollout settings; fails for sampling settings that sample nothing
    /// (see [`SamplingConfig::validate`]).
    fn rollout_config(&self) -> Result<RolloutConfig> {
        let sampling = SamplingConfig {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            ..RolloutConfig::SAMPLING
        };
        sampling.validate()?;
        Ok(RolloutConfig { greedy: true, samples: self.samples, sampling, max_new_tokens: self.max_new, seed: self.seed })
    }
}

pub fn eval_tasks(a: EvalTasksArgs) -> Result<()> {
    let rollout = a.rollout_config()?;
    let specs = a.family.iter().map(|s| TaskSpec::parse(s)).collect::<Result<Vec<_>>>()?;
    let eval = Evaluation { specs, tasks_per_level: a.n, seed: a.seed };
    let total = eval.count()?;
    // Fail now rather than after hours of evaluation.
    if let Some(path) = &a.json {
        check_writable(path)?;
    }
    eval.specs.iter().try_for_each(|s| s.family.ready())?;
    let (model, tok) = a.model.load_for_inference()?;
    let template = a.layout.resolve(&tok, a.think);
    let mut sampler = RolloutSampler::new(&model, &tok, template, rollout).with_cache(a.cache.cache_type)?;
    eprintln!("model: {}", describe(&model));
    eprintln!(
        "{total} tasks: greedy + {} samples each (temperature {}), at most {} new tokens; {:?}",
        a.samples,
        a.temperature,
        a.max_new,
        sampler.template()
    );
    let report = eval.run(&mut sampler, |i, label, r| progress(i, total, label, r, a.verbose))?;
    print_table(&report);
    if let Some(path) = &a.json {
        write_json(path, &report)?;
        eprintln!("report written to {}", path.display());
    }
    Ok(())
}

/// One line per task on stderr (and its replies when `verbose`).
fn progress(i: usize, total: usize, label: &str, r: &TaskRollouts, verbose: bool) {
    let mark = |ok: bool| if ok { "pass" } else { "fail" };
    let greedy = r.greedy.as_ref().map_or(String::new(), |g| format!("greedy {}", mark(g.verdict.passed)));
    let mut err = std::io::stderr().lock();
    let _ = writeln!(
        err,
        "[{:>4}/{total}] {label} #{:016x}: {greedy}, samples {}/{} passed",
        i + 1,
        r.task.id,
        r.passed_samples(),
        r.samples.len()
    );
    if verbose {
        let _ = writeln!(err, "  Q: {}\n  gold: {}", r.task.question(), r.task.gold);
        for (i, reply) in r.replies().enumerate() {
            let name = match reply.seed {
                None => "greedy".to_string(),
                Some(_) => format!("sample {}", i - usize::from(r.greedy.is_some())),
            };
            let v = &reply.verdict;
            let _ = writeln!(
                err,
                "  -- {name}: {} (well-formed {}, lenient {}, {} tokens{})\n{}",
                mark(v.passed),
                v.well_formed,
                v.lenient,
                reply.tokens.len(),
                if reply.truncated { ", truncated" } else { "" },
                reply.text.trim_end()
            );
        }
    }
}

/// Width of a table column.
pub(super) const W: usize = 7;

/// The metrics per level (and overall with several levels) on stdout.
fn print_table(report: &EvalReport) {
    // pass@1 and maj@1 of the samples are the per-sample accuracy and that of the first sample.
    let ks: Vec<usize> = report.overall.pass_at.keys().copied().filter(|&k| k > 1).collect();
    let block = |name: &str| format!(" {name:-^width$}", width = 5 * (W + 1) - 1);
    println!("{:18}{}{}", "", block(" greedy "), block(" samples "));
    let mut head = format!("{:<12} {:>5}", "level", "tasks");
    for name in ["pass@1", "format", "lenient", "tokens", "cut", "pass", "format", "lenient", "tokens", "cut"] {
        head += &format!(" {name:>W$}");
    }
    for k in &ks {
        head += &format!(" {:>W$}", format!("pass@{k}"));
    }
    for k in &ks {
        head += &format!(" {:>W$}", format!("maj@{k}"));
    }
    println!("{head}");
    let mut rows: Vec<(&str, &Metrics)> = report.levels.iter().map(|l| (l.label.as_str(), &l.metrics)).collect();
    if rows.len() > 1 {
        rows.push(("all", &report.overall));
    }
    for (label, m) in rows {
        let mut line = format!("{label:<12} {:>5}{}{}", m.tasks, stats_cells(m.greedy.as_ref()), stats_cells(m.sampled.as_ref()));
        for k in &ks {
            line += &pct(m.pass_at.get(k).copied());
        }
        for k in &ks {
            line += &pct(m.maj_at.get(k).copied());
        }
        println!("{line}");
    }
    let t = &report.throughput;
    println!(
        "Shares in %, tokens per reply; pass@k (unbiased) and maj@k from the samples. \
         {} tokens generated in {:.0} s ({:.1} tok/s decode, {}; {:.1} tok/s prefill).",
        t.generated_tokens,
        report.secs,
        t.decode_tokens_per_sec(),
        t.batching(),
        t.prefill_tokens_per_sec()
    );
}

/// Cells of a share in percent (`-` without a value).
pub(super) fn pct(x: Option<f64>) -> String {
    match x {
        Some(x) => format!(" {:>W$.1}", 100.0 * x),
        None => format!(" {:>W$}", "-"),
    }
}

/// The cells of a set of replies: passed, well-formed, lenient, mean tokens, truncated.
fn stats_cells(s: Option<&ReplyStats>) -> String {
    let tokens = s.map_or_else(|| format!(" {:>W$}", "-"), |s| format!(" {:>W$.1}", s.mean_tokens));
    let shares = |f: fn(&ReplyStats) -> f64| pct(s.map(f));
    format!("{}{}{}{tokens}{}", shares(|s| s.passed), shares(|s| s.well_formed), shares(|s| s.lenient), shares(|s| s.truncated))
}
