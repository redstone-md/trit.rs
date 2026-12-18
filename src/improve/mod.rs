//! Machine-checked tasks for measuring and improving a model.
//!
//! A [`TaskFamily`] generates problems of increasing difficulty whose answers
//! a deterministic verifier checks, such as multiplying numbers
//! ([`families::Arith`]), reaching a target from given numbers
//! ([`families::Countdown`]) or extracting the fields of a note
//! ([`families::Extract`]). A [`RolloutSampler`] answers each [`Task`] greedily
//! and with `K` seeded samples, its prompt processed once and its replies
//! decoded together as the rows of one batch; [`Metrics`] turns the
//! verdicts into pass@1, per-sample accuracy, pass@k, maj@k, the share of
//! well-formed replies, a lenient accuracy, reply lengths and truncations;
//! an [`Evaluation`] runs a whole task set and reports per level.
//!
//! A [`SelfTrainer`] improves a model by verified expert iteration: each
//! round samples replies with the incumbent policy, keeps the verified ones
//! ([`Selector`]) with some of earlier accepted rounds' ([`ReplayBuffer`])
//! on levels the [`Curriculum`] picks, trains a fresh LoRA adapter on the
//! frozen base model, and lets a [`Gate`] (an exact McNemar test plus
//! guards against forgetting) decide whether it replaces the incumbent. The
//! [`Ledger`] keeps every round on disk, so runs resume where they stopped.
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

mod anchors;
mod baseline;
mod config;
mod curriculum;
mod eval;
pub mod families;
mod gate;
mod guards;
mod inspect;
mod learn;
pub mod ledger;
mod lock;
mod metrics;
mod paired;
mod phases;
mod policy;
mod replay;
mod rollout;
mod rows;
mod scorecard;
mod seed;
mod select;
mod sets;
mod task;
mod throughput;
mod trainer;
mod verify;

pub use anchors::{Anchor, AnchorBase, AnchorConfig, AnchorReply, AnchorRole, AnchorSet, AnchorStats, Anchors, BUILTIN as BUILTIN_ANCHORS};
pub use baseline::{BaseEval, FamilyGo};
pub use config::{split_assignments, GoCriteria, GuardText, ImproveConfig, RoundSampling, Schedule, SetSizes};
pub use curriculum::{Curriculum, CurriculumConfig, LevelQuota, LevelStats};
pub use eval::{EvalReport, EvalSettings, Evaluation, LevelReport};
pub use gate::{Check, Confirmation, Decision, Gate, GateConfig};
pub use guards::{GuardStats, Perplexities};
pub use inspect::{parse_round, trained_samples, EvalSet, Sample, SetEvaluation};
pub use learn::{train_adapter, AdapterTraining, TrainReport};
pub use ledger::{Ledger, RoundRecord, RunDir};
pub use lock::{LockHolder, RunActivity, RunLock};
pub use metrics::{majority, pass_at_k, report_ks, Metrics, ReplyStats};
pub use paired::{binomial_tail_half, bootstrap_delta, Paired};
pub use phases::{ConfirmReport, GateReport, RoundPlan, RoundSettings};
pub use policy::Policies;
pub use replay::{ReplayBuffer, ReplayConfig};
pub use rollout::{Reply, Rollout, RolloutConfig, RolloutSampler, TaskRollouts};
pub use scorecard::{Outcome, Scorecard};
pub use seed::{derive_seed, name_hash};
pub use select::{Reward, SelectConfig, Selection, Selector, TrainRecord};
pub use sets::{prompt_hash, task_key, Purpose, Split, TaskSets, TRAIN_SHARE};
pub use task::{level_label, Problem, Task, TaskFamily, TaskSpec};
pub use throughput::Throughput;
pub use trainer::{SelfTrainer, Summary};
pub use verify::{answer_line, last_integer, parse_integer, verify_integer, Verdict, ANSWER_MARKER};

/// The prompt layout of a run ([`ImproveConfig::layout`]).
pub use crate::inference::{Layout, TemplateKind};
