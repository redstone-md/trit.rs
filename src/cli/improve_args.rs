//! Arguments of `trit improve`.

use std::path::PathBuf;

use clap::{Args, Subcommand};

use super::parse::positive;
use super::template::LayoutArgs;
use trit::improve::{ImproveConfig, SetSizes};

#[derive(Args)]
pub struct ImproveArgs {
    #[command(subcommand)]
    pub command: ImproveCommand,
}

#[derive(Subcommand)]
pub enum ImproveCommand {
    /// Start a run: write its config.json, evaluate the base model on the
    /// gate set and tell which families are worth improving.
    Init(InitArgs),
    /// Run rounds (sample, verify, train a fresh adapter, gate), continuing
    /// an interrupted round with --resume.
    Run(RunArgs),
    /// The rounds of a run and replies they were trained on.
    Status(StatusArgs),
    /// Compare an adapter of a run with the base model on a task set (the
    /// sealed test set with `--set final`).
    Eval(EvalArgs),
}

#[derive(Args)]
pub struct InitArgs {
    /// Base model (`.trit` file, GGUF file, training checkpoint or
    /// HuggingFace directory) that stores no LoRA adapters; never changed.
    #[arg(short, long)]
    pub model: PathBuf,
    /// Tokenizer JSON, or a model whose tokenizer to use (overrides the one
    /// embedded in the model).
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,
    #[command(flatten)]
    pub layout: LayoutArgs,
    /// Let models that reason (`<think>`) do so before answering (default:
    /// an empty reasoning block is pre-filled).
    #[arg(long)]
    pub think: bool,
    /// Task families and levels to improve (e.g. `arith:3x2-4x3`,
    /// `countdown:3-4` or `extract:call3`), separated by commas: those of
    /// `trit eval-tasks`, `arith`, `countdown`, `extract`, `manual`,
    /// `python` and `repeat`.
    #[arg(long, value_delimiter = ',', required = true)]
    pub family: Vec<String>,
    /// Run directory to create.
    #[arg(short, long)]
    pub out: PathBuf,
    /// Gate tasks per family: every round is judged on them.
    #[arg(long, default_value_t = SetSizes::default().gate, value_parser = positive)]
    pub gate_n: usize,
    /// Sealed test tasks per family, only used by `trit improve eval --set final`.
    #[arg(long, default_value_t = SetSizes::default().test)]
    pub test_n: usize,
    /// Confirm tasks per family, fresh in every round.
    #[arg(long, default_value_t = SetSizes::default().confirm, value_parser = positive)]
    pub confirm_n: usize,
    /// General text whose perplexity must not rise much (the guard against
    /// forgetting); without it, no perplexity guard.
    #[arg(long, value_name = "FILE")]
    pub guard_text: Option<PathBuf>,
    /// Anchor prompts, one per line, in place of the built-in ones (`none`:
    /// no anchors, so no KL or entropy guard and no distillation).
    #[arg(long, value_name = "FILE|none")]
    pub anchors: Option<String>,
    /// Seed every task set, sample and adapter derives from.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Other settings, `key=value` (e.g. `samples=8,lr=2e-4`; see config.json).
    #[arg(long = "set", value_name = "KEY=VALUE")]
    pub settings: Vec<String>,
}

impl InitArgs {
    /// The run's settings.
    pub fn config(&self) -> trit::Result<ImproveConfig> {
        let mut cfg = ImproveConfig::new(&self.model, self.family.clone());
        cfg.tokenizer = self.tokenizer.clone();
        cfg.layout = self.layout.layout(self.think);
        cfg.sets = SetSizes { gate: self.gate_n, test: self.test_n, confirm: self.confirm_n };
        cfg.guard.path = self.guard_text.clone();
        if let Some(anchors) = &self.anchors {
            cfg.anchors.builtin = false;
            cfg.anchors.path = (anchors != "none").then(|| anchors.into());
        }
        cfg.seed = self.seed;
        cfg.apply(&self.settings, true)?;
        Ok(cfg)
    }
}

#[derive(Args)]
pub struct RunArgs {
    /// Run directory (written by `trit improve init`).
    pub dir: PathBuf,
    /// Rounds in all, counting finished ones (saved in config.json once
    /// the run starts).
    #[arg(long, value_parser = positive)]
    pub rounds: Option<usize>,
    /// Change settings, `key=value` (e.g. `samples=8,lr=2e-4`); saved in
    /// config.json once the run starts. Those fixed by `trit improve init`
    /// (the task sets, the guard text, the layout and the reply budget)
    /// cannot change.
    #[arg(long = "set", value_name = "KEY=VALUE")]
    pub settings: Vec<String>,
    /// Continue a round an earlier run left unfinished.
    #[arg(long)]
    pub resume: bool,
}

impl RunArgs {
    /// Every assignment, `--rounds` included.
    pub fn assignments(&self) -> Vec<String> {
        let mut all = self.settings.clone();
        all.extend(self.rounds.map(|r| format!("schedule.rounds={r}")));
        all
    }
}

#[derive(Args)]
pub struct StatusArgs {
    /// Run directory.
    pub dir: PathBuf,
    /// Replies each round trained on to show.
    #[arg(long, default_value_t = 3)]
    pub samples: usize,
}

#[derive(Args)]
pub struct EvalArgs {
    /// Run directory.
    pub dir: PathBuf,
    /// Task set: `gate`, `confirm` (a set of the confirm set's size that no
    /// round trained on or was judged on) or `final`
    /// (the sealed test set, with samples; written to final.json for the
    /// best adapter, to final-round-00k.json for another).
    #[arg(long = "set", default_value = "final")]
    pub set: String,
    /// Adapter to evaluate: a round (`round-002` or `2`) or `best`.
    #[arg(long, default_value = "best")]
    pub adapter: String,
    /// Also write the evaluation as JSON.
    #[arg(long)]
    pub json: Option<PathBuf>,
}
