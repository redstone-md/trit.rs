//! Families whose replies are programs: they are run, and pass when every
//! case comes out right, whatever they look like.

mod manual;
mod python;
mod sandbox;
mod steps;

pub use manual::Manual;
pub use python::Python;

use serde_json::Value;

use self::steps::{code_blocks, Job};
use crate::improve::Verdict;
use crate::Result;

/// The verdict on a `reply` that should hold one code block. `outputs` runs
/// a program and gives what came out of each case of `job` (`Null`: nothing),
/// or `None` for a text that is no program.
fn judge(job: &Job, reply: &str, outputs: impl Fn(&str) -> Result<Option<Vec<Value>>>) -> Result<Verdict> {
    let blocks = code_blocks(reply);
    let Some(program) = blocks.last() else { return Ok(Verdict::default()) };
    let Some(outputs) = outputs(program)? else { return Ok(Verdict::default()) };
    let right = outputs.iter().eq(job.cases.iter().map(|c| &c.output));
    let well_formed = blocks.len() == 1;
    // Programs that do the same count as the same answer.
    let answer = well_formed.then(|| Value::from(outputs).to_string());
    Ok(Verdict { passed: right && well_formed, well_formed, lenient: right, answer })
}
