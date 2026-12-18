//! `trit improve`: verified self-improvement of a model on task families.

use std::time::Instant;

use super::eval_tasks::{pct, W};
use super::improve_args::{EvalArgs, ImproveArgs, ImproveCommand, InitArgs, RunArgs, StatusArgs};
use trit::improve::ledger::files;
use trit::improve::{
    level_label, parse_round, trained_samples, BaseEval, EvalSet, GoCriteria, ImproveConfig, Ledger, Metrics, Paired, RoundRecord,
    RunActivity, RunDir, SelfTrainer, SetEvaluation, TaskSpec,
};
use trit::storage::{check_writable, write_json};
use trit::Result;

pub fn improve(a: ImproveArgs) -> Result<()> {
    match a.command {
        ImproveCommand::Init(a) => init(a),
        ImproveCommand::Run(a) => run(a),
        ImproveCommand::Status(a) => status(a),
        ImproveCommand::Eval(a) => eval(a),
    }
}

/// Progress lines on stderr, stamped with the time since the command started.
fn progress_log() -> impl FnMut(&str) + Send + Sync + 'static {
    let t0 = Instant::now();
    move |line| eprintln!("[{:>7.1}s] {line}", t0.elapsed().as_secs_f64())
}

fn init(a: InitArgs) -> Result<()> {
    let cfg = a.config()?;
    let trainer = SelfTrainer::init(&a.out, cfg, progress_log())?;
    let base = trainer.base_eval()?;
    print_calibration(&base, trainer.config(), trainer.policies().specs());
    let dir = a.out.display();
    if trainer.config().go.enforce && !base.families(&trainer.config().go).iter().any(|f| f.go) {
        println!("No family qualifies, so `trit improve run` will refuse to start (unless --set go.enforce=false).");
    } else {
        println!("Run initialised in {dir}; continue with `trit improve run {dir}`.");
    }
    Ok(())
}

fn run(a: RunArgs) -> Result<()> {
    // Checked before the model loads, and saved in config.json once the run starts.
    let mut trainer = SelfTrainer::open_configured(&a.dir, &a.assignments())?.with_log(progress_log());
    let summary = trainer.run(a.resume)?;
    let base = trainer.base_eval()?;
    let specs = trainer.config().specs()?;
    // Every round of the run, not only those of this call.
    print_rounds(trainer.ledger()?.rounds(), &base, &specs);
    println!("Stopped: {}. Best: {}.", summary.stopped, policy_name(summary.best));
    Ok(())
}

fn status(a: StatusArgs) -> Result<()> {
    let dir = RunDir::new(&a.dir);
    let holder = dir.holder();
    // An init writes config.json last.
    if let Some(holder) = holder.as_ref().filter(|_| !dir.file(files::CONFIG).exists()) {
        println!("{}: being initialised by {holder}, which evaluates the base model.", a.dir.display());
        return Ok(());
    }
    let cfg = ImproveConfig::load(dir.file(files::CONFIG))?;
    let specs = cfg.specs()?;
    let base: BaseEval = dir.read(files::BASE_EVAL)?;
    let ledger = Ledger::open(dir.clone())?;
    let greedy = 100.0 * base.gate.pass_rate();
    println!(
        "{}: {} on {} (seed {}); base greedy pass@1 {greedy:.1}% on {} gate tasks",
        a.dir.display(),
        cfg.model.display(),
        cfg.families.join(", "),
        cfg.seed,
        base.gate.len()
    );
    println!("{}", anchors_line(&base, &cfg));
    print_rounds(ledger.rounds(), &base, &specs);
    let next = ledger.next_round();
    match holder {
        Some(holder) if holder.activity == Some(RunActivity::Eval) => println!("Being evaluated by {holder}."),
        Some(holder) => println!("In progress ({holder}): round {next}."),
        None if dir.round(next).path().exists() => {
            println!("Round {next} was interrupted: `trit improve run {} --resume` continues it.", a.dir.display())
        }
        None => {}
    }
    println!("Best: {}.", policy_name(ledger.best()));
    for record in ledger.rounds() {
        let samples = trained_samples(&dir, record.round, a.samples)?;
        if samples.is_empty() {
            continue;
        }
        println!("\n{} ({}) was trained on replies such as:", RunDir::round_name(record.round), verdict(record));
        for s in samples {
            let failed = if s.passed { "" } else { "  (fails the verifier)" };
            println!("  Q: {}\n  A: {}{failed}", one_line(&s.question), one_line(&s.reply));
        }
    }
    Ok(())
}

fn eval(a: EvalArgs) -> Result<()> {
    let set: EvalSet = a.set.parse()?;
    if let Some(path) = &a.json {
        check_writable(path)?;
    }
    // The run, the round and its adapter are checked before the model loads.
    let dir = RunDir::new(&a.dir);
    ImproveConfig::load(dir.file(files::CONFIG))?;
    let round = parse_round(Some(&a.adapter), Ledger::open(dir.clone())?.best())?;
    dir.adapter(round)?;
    let trainer = SelfTrainer::open(&a.dir)?;
    eprintln!("evaluating {} and the base model on the {} set", RunDir::round_name(round), set.name());
    let report = trainer.evaluate(set, round)?;
    print_evaluation(&report);
    if let Some(path) = &a.json {
        write_json(path, &report)?;
        eprintln!("evaluation written to {}", path.display());
    }
    Ok(())
}

/// The base model per level of the gate set, with the pass@k go reads
/// ([`GoCriteria::pass_k`]), the families' go or no-go and the guard text's
/// perplexity.
fn print_calibration(base: &BaseEval, cfg: &ImproveConfig, specs: &[TaskSpec]) {
    let k = GoCriteria::pass_k(cfg.sampling.samples);
    println!(
        "{:<12} {:>5} {:>W$} {:>W$} {:>W$} {:>W$} {:>W$} {:>W$}",
        "level",
        "tasks",
        "greedy",
        "sample",
        format!("pass@{k}"),
        "format",
        "tokens",
        "cut"
    );
    for l in &base.levels {
        let m = &l.metrics;
        let greedy = m.greedy.as_ref();
        let tokens = greedy.map_or_else(|| format!(" {:>W$}", "-"), |g| format!(" {:>W$.1}", g.mean_tokens));
        println!(
            "{:<12} {:>5}{}{}{}{}{tokens}{}",
            l.label,
            m.tasks,
            pct(m.pass1()),
            pct(m.sampled.as_ref().map(|s| s.passed)),
            pct(m.pass_at.get(&GoCriteria::pass_k(m.samples)).copied()),
            pct(greedy.map(|g| g.well_formed)),
            pct(greedy.map(|g| g.truncated))
        );
    }
    println!("Shares in %, greedy tokens per reply; {} samples per task.", cfg.sampling.samples);
    for f in base.families(&cfg.go) {
        let levels: Vec<String> = f.levels.iter().map(|&l| level_label(specs, &f.family, l)).collect();
        let verdict = if f.go { format!("go ({})", levels.join(", ")) } else { "no-go: no level has the headroom".into() };
        println!("{}: {verdict}", f.family);
    }
    if let Some(ppl) = base.perplexity {
        println!("Guard text perplexity: {ppl:.3}");
    }
    println!("{}", anchors_line(base, cfg));
    if let Some(warning) = base.anchors.as_ref().and_then(|a| a.cut_warning(cfg.anchors.reply_tokens)) {
        println!("{warning}");
    }
}

/// The anchors the base model replied to (`Anchors: none` without).
fn anchors_line(base: &BaseEval, cfg: &ImproveConfig) -> String {
    match &base.anchors {
        Some(a) => format!(
            "Anchors: {} held out for the KL and entropy guards, {} to distil; base replies of {:.1} tokens on average, {} cut at {}",
            a.guard, a.distil, a.mean_tokens, a.truncated, cfg.anchors.reply_tokens
        ),
        None => "Anchors: none (no KL or entropy guard, no distillation)".into(),
    }
}

/// One line per round.
fn print_rounds(rounds: &[RoundRecord], base: &BaseEval, specs: &[TaskSpec]) {
    if rounds.is_empty() {
        println!("No round finished yet.");
        return;
    }
    println!(
        "{:<5} {:<9} {:<16} {:>W$} {:>11} {:>13} {:>W$} {:>9} {:>9} {:>W$} {:>W$} {:>W$}  verdict",
        "round", "policy", "levels", "sampled", "examples", "loss", "gate Δ", "gain/loss", "p", "ppl Δ", "KL", "conf Δ"
    );
    for r in rounds {
        let levels: Vec<String> = r.levels.iter().map(|l| level_label(specs, &l.family, l.level)).collect();
        let finite = |l: Option<f32>| l.map_or("NaN".into(), |l| format!("{l:.3}"));
        let loss = r.train.as_ref().map_or("-".into(), |t| format!("{}→{}", finite(t.first_loss), finite(t.last_loss)));
        let gate = r.gate.as_ref().map(|d| &d.paired);
        let ppl = r.perplexity.zip(base.perplexity).map(|(c, b)| c / b - 1.0);
        println!(
            "{:<5} {:<9} {:<16}{} {:>11} {loss:>13} {} {:>9} {:>9} {} {:>W$} {}  {}",
            r.round,
            policy_name(r.incumbent),
            levels.join(","),
            pct(Some(r.samples.passed)),
            examples(r),
            points(gate.map(|p| p.delta)),
            gate.map_or("-".into(), |p| format!("{}/{}", p.n01, p.n10)),
            gate.map_or("-".into(), |p| p_value(p.p_better)),
            points(ppl),
            r.anchors.map_or("-".into(), |a| format!("{:.3}", a.kl)),
            points(r.confirm.as_ref().map(|c| c.paired.delta)),
            verdict(r)
        );
    }
    println!(
        "Sampled: verified share of the samples in %; examples: new + replayed (+ anchor replies); gate and confirm Δ in \
         percentage points; ppl Δ: change of the guard text's perplexity from the base model's, in %; KL: the candidate's \
         divergence from the base model on the anchors' replies, in nats per token."
    );
}

/// A round's examples: new + replayed, + anchor replies if it distilled any.
fn examples(r: &RoundRecord) -> String {
    match r.distilled {
        0 => format!("{}+{}", r.examples, r.replayed),
        n => format!("{}+{}+{n}", r.examples, r.replayed),
    }
}

/// The adapted model against the base model.
fn print_evaluation(e: &SetEvaluation) {
    println!("{} set, {} tasks: base model against {}", e.set, e.tasks, RunDir::round_name(e.round));
    println!("{:<14} {:>W$} {:>W$}", "", "base", "adapted");
    for (name, f) in metric_rows(&e.base) {
        println!("{name:<14}{}{}", pct(f(&e.base)), pct(f(&e.adapted)));
    }
    let p = &e.paired;
    println!(
        "Greedy pass@1 Δ {} pp (95% CI {:+.1} to {:+.1}); {} gained, {} lost; p(better) {}, p(worse) {}.",
        signed(p.delta),
        100.0 * e.ci95[0],
        100.0 * e.ci95[1],
        p.n01,
        p.n10,
        p_value(p.p_better),
        p_value(p.p_worse)
    );
    for (family, p) in &e.families {
        println!("  {family}: {}", paired_line(p));
    }
    if let Some(a) = &e.anchors {
        println!(
            "Anchors: KL {:.4} nats per token from the base model on {} held-out anchors; entropy {:.3} against the base's {:.3}.",
            a.kl, a.prompts, a.entropy, a.base_entropy
        );
    }
}

/// A metric of a [`Metrics`], if measured.
type MetricFn = Box<dyn Fn(&Metrics) -> Option<f64>>;

/// The rows of an evaluation table (shares in percent).
fn metric_rows(m: &Metrics) -> Vec<(String, MetricFn)> {
    let mut rows: Vec<(String, MetricFn)> = vec![
        ("greedy pass@1".into(), Box::new(|m: &Metrics| m.pass1())),
        ("well-formed".into(), Box::new(|m: &Metrics| m.greedy.as_ref().map(|g| g.well_formed))),
        ("truncated".into(), Box::new(|m: &Metrics| m.greedy.as_ref().map(|g| g.truncated))),
    ];
    if m.samples > 0 {
        rows.push(("per sample".into(), Box::new(|m: &Metrics| m.sampled.as_ref().map(|s| s.passed))));
        for &k in m.pass_at.keys().filter(|&&k| k > 1) {
            rows.push((format!("pass@{k}"), Box::new(move |m: &Metrics| m.pass_at.get(&k).copied())));
            rows.push((format!("maj@{k}"), Box::new(move |m: &Metrics| m.maj_at.get(&k).copied())));
        }
    }
    rows
}

/// `Δ +x.x pp, gained/lost, p`.
fn paired_line(p: &Paired) -> String {
    format!("Δ {} pp, {} gained, {} lost, p(better) {}", signed(p.delta), p.n01, p.n10, p_value(p.p_better))
}

/// `round-00k`, or the base model.
fn policy_name(round: Option<usize>) -> String {
    round.map_or_else(|| "base".into(), RunDir::round_name)
}

/// Accepted, or rejected with the reasons.
fn verdict(r: &RoundRecord) -> String {
    if r.accepted {
        "accepted".into()
    } else {
        format!("rejected: {}", r.reasons.join("; "))
    }
}

/// A share difference in percentage points, signed.
fn signed(x: f64) -> String {
    format!("{:+.1}", 100.0 * x)
}

/// A share difference as a table cell (`-` without one).
fn points(x: Option<f64>) -> String {
    x.map_or_else(|| format!("{:>W$}", "-"), |x| format!("{:>W$}", signed(x)))
}

/// A p-value, readable however small.
fn p_value(p: f64) -> String {
    if p >= 0.001 {
        format!("{p:.3}")
    } else {
        format!("{p:.1e}")
    }
}

/// `text` on one line, shortened to 120 characters.
fn one_line(text: &str) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    match flat.char_indices().nth(120) {
        Some((i, _)) => format!("{}…", &flat[..i]),
        None => flat,
    }
}
