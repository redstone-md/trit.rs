//! `trit agent`.

use std::io::Write;
use std::path::PathBuf;
use std::time::Duration;

use clap::Args;

use super::common::{describe, describe_speculation, print_stats, CacheArgs, ModelArgs, SamplingArgs, SpeculationArgs};
use super::parse::positive;
use super::signals::Interrupt;
use super::template::TemplateArgs;
use trit::agent::{Agent, End, Event, ModelVoice, ReplyEvent, Shell, Toolbox, Workspace, SYSTEM};
use trit::inference::{Effort, GenerationConfig, ThinkingChoice};
use trit::{bail, Result, TritError};

/// Context of an agent unless `--ctx` says otherwise, if the model has as much.
const CONTEXT: usize = 32_768;
/// Lines shown of the result of a call.
const SHOWN_LINES: usize = 12;

#[derive(Clone, Copy, clap::ValueEnum)]
pub enum EffortArg {
    Low,
    Medium,
    High,
}

#[derive(Args)]
pub struct AgentArgs {
    #[command(flatten)]
    pub model: ModelArgs,
    /// What to do.
    #[arg(required_unless_present = "file")]
    pub task: Option<String>,
    /// Read the task from a file.
    #[arg(short = 'f', long, conflicts_with = "task")]
    pub file: Option<PathBuf>,
    /// The project: the one directory that the agent reads and changes.
    #[arg(short = 'd', long, default_value = ".")]
    pub dir: PathBuf,
    /// Container image that commands run in, with a shell and what the
    /// project's tests need. It must be there already; containers have no network.
    #[arg(long)]
    pub image: String,
    /// Command that succeeds once the task is done, such as the project's
    /// tests: while it fails, the agent is shown its output and goes on.
    #[arg(long)]
    pub check: Option<String>,
    /// Most steps (replies of the model).
    #[arg(long, default_value_t = 60, value_parser = positive)]
    pub max_steps: usize,
    /// Most seconds that a command may take.
    #[arg(long, default_value_t = 120, value_parser = positive)]
    pub command_time: usize,
    /// Maximum tokens per step, reasoning included.
    #[arg(short = 'n', long = "n-predict", default_value_t = 4096)]
    pub n_predict: usize,
    /// Context size; once it is full, old parts of the work are cut (default: the model's maximum, at most 32768).
    #[arg(short = 'c', long, value_parser = positive)]
    pub ctx: Option<usize>,
    /// Text placed before the task instead of trit's own.
    #[arg(long, default_value = SYSTEM, hide_default_value = true)]
    pub system: String,
    /// How much to reason, for models that know levels of it.
    #[arg(long, value_enum, conflicts_with = "no_think")]
    pub effort: Option<EffortArg>,
    #[command(flatten)]
    pub sampling: SamplingArgs,
    #[command(flatten)]
    pub cache: CacheArgs,
    #[command(flatten)]
    pub speculation: SpeculationArgs,
    #[command(flatten)]
    pub template: TemplateArgs,
}

pub fn agent(a: AgentArgs) -> Result<()> {
    let task = match (&a.task, &a.file) {
        (Some(task), _) => task.clone(),
        (None, Some(path)) => std::fs::read_to_string(path).map_err(|e| TritError::io_at(path, e))?,
        (None, None) => bail!(Config, "there is no task"),
    };
    // What can fail at once, before the model is loaded.
    let sampling = a.sampling.config()?;
    let workspace = Workspace::new(&a.dir)?;
    let shell = Shell::new(&workspace, &a.image, Duration::from_secs(a.command_time as u64))?;
    let (model, tok, draft) = a.speculation.load_with(&a.model)?;
    let template = a.template.resolve(&tok);
    let effort = a.effort.map(|e| match e {
        EffortArg::Low => Effort::Low,
        EffortArg::Medium => Effort::Medium,
        EffortArg::High => Effort::High,
    });
    let start = template.start(&tok, ThinkingChoice { enabled: None, effort });
    let context = a.ctx.unwrap_or(CONTEXT).min(model.config().max_seq_len);
    let mut generator = a.cache.generator(&model, context)?;
    a.speculation.attach(&mut generator, draft.as_ref(), a.cache.cache_type)?;
    eprintln!("model: {}\ncontext: {context} tokens; project: {}", describe(&model), workspace.root().display());
    if let Some(line) = describe_speculation(&generator) {
        eprintln!("{line}");
    }
    let cfg = GenerationConfig::for_tokenizer(a.n_predict, sampling, &tok, false);
    let voice = ModelVoice::new(generator, &tok, template, start, &a.system, &Toolbox::definitions()?, cfg)?;
    let mut agent = Agent { voice, toolbox: Toolbox { workspace, shell }, max_steps: a.max_steps, check: a.check };
    let interrupt = Interrupt::watch();
    let outcome = agent.run(&task, |event| {
        show(&event);
        !interrupt.pressed()
    })?;
    eprintln!("\n{} steps", outcome.steps);
    print_stats(&outcome.stats);
    println!("{}", outcome.answer.trim());
    let why = match outcome.end {
        End::Done => return Ok(()),
        End::Steps => format!("the task is not done after {} steps (--max-steps)", outcome.steps),
        End::Context => format!("the work filled the context of {context} tokens (--ctx)"),
        End::Stuck => "the model made the same call over and over".to_string(),
        End::Stopped => "stopped".to_string(),
    };
    bail!(Config, "{why}; what was changed in the project stays")
}

/// Show the work on stderr; the answer alone goes to stdout.
fn show(event: &Event<'_>) {
    match event {
        Event::Reply(ReplyEvent::Reasoning(text) | ReplyEvent::Text(text) | ReplyEvent::CallArguments { text, .. }) => eprint!("{text}"),
        Event::Reply(ReplyEvent::CallStart { name, .. }) => eprint!("\n> {name} "),
        Event::Replied(reply) => {
            let note = if reply.shortened { "; the context was full, old parts were cut" } else { "" };
            eprintln!("\n[{} tokens read, {} written{note}]", reply.stats.prompt_tokens, reply.stats.generated_tokens)
        }
        Event::Result(text) => eprintln!("{}", excerpt(text)),
        Event::Checked(ran) => eprintln!("> check\n{}", excerpt(&ran.describe())),
    }
    let _ = std::io::stderr().flush();
}

/// The last lines of `text`, each after a bar.
fn excerpt(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let left_out = lines.len().saturating_sub(SHOWN_LINES);
    let note = (left_out > 0).then(|| format!("  | … {left_out} lines"));
    note.into_iter().chain(lines[left_out..].iter().map(|l| format!("  | {l}"))).collect::<Vec<_>>().join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn excerpts_keep_the_end() {
        assert_eq!(excerpt("a\nb"), "  | a\n  | b");
        let long: String = (1..=20).map(|i| format!("{i}\n")).collect();
        let shown = excerpt(&long);
        assert!(shown.starts_with("  | … 8 lines\n  | 9\n") && shown.ends_with("  | 20"), "{shown}");
    }
}
