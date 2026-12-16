//! Machine-checked tasks for measuring (and later improving) a model.
//!
//! A [`TaskFamily`] generates problems of increasing difficulty whose answers
//! a deterministic verifier checks, such as multiplying numbers
//! ([`families::Arith`]). A [`RolloutSampler`] answers each [`Task`] greedily
//! and with `K` seeded samples from one prefill; [`Metrics`] turns the
//! verdicts into pass@1, per-sample accuracy, pass@k, maj@k, the share of
//! well-formed replies, a lenient accuracy, reply lengths and truncations;
//! an [`Evaluation`] runs a whole task set and reports per level.
//!
//! Every task and every sample has a seed derived from one run seed, so the
//! same command gives the same numbers.
//!
//! ```
//! use trit::improve::{families::Arith, TaskFamily};
//!
//! let task = Arith.task(3, 7, 0); // level 3 (3×2 digits), seed 7, task 0
//! assert_eq!(task, Arith.task(3, 7, 0));
//! let gold = task.gold.as_u64().unwrap();
//! let reply = format!("Some work.\nAnswer: {gold}");
//! assert!(Arith.verify(&task, &reply).passed);
//! assert!(!Arith.verify(&task, &format!("Answer: {gold}.")).passed);
//! ```

mod config;
mod curriculum;
mod eval;
pub mod families;
mod gate;
mod learn;
pub mod ledger;
mod metrics;
mod paired;
mod replay;
mod rollout;
mod scorecard;
mod seed;
mod select;
mod sets;
mod task;
mod verify;

pub use config::{split_assignments, GoCriteria, GuardText, ImproveConfig, Layout, RoundSampling, Schedule, SetSizes, TemplateKind};
pub use curriculum::{Curriculum, CurriculumConfig, LevelQuota, LevelStats};
pub use eval::{EvalReport, EvalSettings, Evaluation, LevelReport};
pub use gate::{Check, Confirmation, Decision, Gate, GateConfig, GuardStats, Perplexities};
pub use learn::{train_adapter, AdapterTraining, TrainReport};
pub use ledger::{Ledger, RoundRecord, RunDir};
pub use metrics::{majority, pass_at_k, report_ks, Metrics, ReplyStats};
pub use paired::{binomial_tail_half, bootstrap_delta, Paired};
pub use replay::{ReplayBuffer, ReplayConfig};
pub use rollout::{Rollout, RolloutConfig, RolloutSampler, TaskRollouts, Throughput};
pub use scorecard::{Outcome, Scorecard};
pub use seed::{derive_seed, name_hash};
pub use select::{Reward, SelectConfig, Selection, Selector, TrainRecord};
pub use sets::{task_key, Purpose, TaskSets};
pub use task::{Problem, Task, TaskFamily, TaskSpec};
pub use verify::{answer_line, last_integer, parse_integer, verify_integer, Verdict, ANSWER_MARKER};
