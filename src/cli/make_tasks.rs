//! `trit make-tasks`: supervised examples from the task families.

use std::io::Write;
use std::path::PathBuf;

use clap::Args;

use super::parse::positive;
use trit::improve::TaskSpec;
use trit::storage::write_atomic;
use trit::{bail, Result, TritError};

#[derive(Args)]
pub struct MakeTasksArgs {
    /// Task families and levels, as `trit eval-tasks` takes them (e.g.
    /// `manual:page1-page3`), separated by commas.
    #[arg(long, value_delimiter = ',', required = true)]
    pub family: Vec<String>,
    /// Tasks per level.
    #[arg(long, default_value_t = 100, value_parser = positive)]
    pub n: usize,
    /// Seed of the tasks. There is no default: examples with the seed of an
    /// evaluation would teach the very tasks that it asks.
    #[arg(long)]
    pub seed: u64,
    /// File to write: a line per task, `{"messages": [...]}`, its last
    /// message the reference reply (for `trit finetune --sft`).
    #[arg(short, long)]
    pub out: PathBuf,
}

pub fn make_tasks(a: MakeTasksArgs) -> Result<()> {
    let specs = a.family.iter().map(|s| TaskSpec::parse(s)).collect::<Result<Vec<_>>>()?;
    let mut count = 0;
    write_atomic(&a.out, |w| {
        for spec in &specs {
            for task in spec.levels.iter().flat_map(|&level| spec.level_tasks(level, a.n, a.seed)) {
                let Some(reply) = spec.family.reference_reply(&task) else {
                    bail!(Config, "{} has no reference replies", spec.family.name());
                };
                writeln!(w, "{}", task.example(&reply)?).map_err(TritError::from)?;
                count += 1;
            }
        }
        Ok(())
    })?;
    eprintln!("{count} examples written to {}", a.out.display());
    Ok(())
}
