//! The `trit improve` end-to-end harness: a `nano` model pretrained for a
//! few seconds to repeat digit strings (the `repeat` family), the guard
//! text it learnt, and runs of it with small settings.
//!
//! The runs improve 3-digit copies; their anchor prompts are 1- and 2-digit
//! ones, the base's "general" skill, which it does right (as the guard text
//! is 3-digit conversations it answers right). They break the built-in
//! list's rule of no copying of digits, which binds only that list, and
//! confound the controls a little: a run that trains on wrong replies
//! also distils about 10% of right 1- and 2-digit copies. They are the
//! base's own replies, which pull the candidate towards the base the gate
//! compares it with, so they cannot make a gain on 3-digit copies by
//! themselves; were a control ever accepted, a run of it with
//! `replay.distil=0` is the first thing to check.
//!
//! The data, not the rounding of the platform, sets what the base gets
//! right: its weights are dense, the first initialisation that learns to
//! copy is kept, and its guard text is the conversations it learnt. Every
//! run uses one thread, which makes training bit-exact and lets the tests
//! run side by side.

use std::path::Path;
use std::sync::OnceLock;

use super::models::qwen_like_tokenizer;
use trit::data::{DataLoader, Example, SftDataset, SftEncoder};
use trit::improve::ledger::files;
use trit::improve::{derive_seed, families::Repeat, ImproveConfig, SelfTrainer, Summary, TaskFamily};
use trit::inference::{ChatMessage, ChatTemplate, Role, Thinking};
use trit::io::{export_trit, ExportOptions};
use trit::nn::ProjectionKind;
use trit::optim::{AdamW, AdamWConfig, CosineWithWarmup};
use trit::prelude::*;
use trit::testing::TempDir;
use trit::train::{evaluate, Trainer, TrainerConfig};

/// The family and level improved.
pub const FAMILY: &str = "repeat:3";
/// Seed of the pretraining conversations (the run's tasks use seed 1).
const PRETRAIN_SEED: u64 = 100;
/// Tenths of the 3-digit answers of the pretraining data that are right.
const RIGHT_TENTHS: u64 = 3;
/// Seeds of the base's initialisation, tried in turn.
const BASE_SEEDS: std::ops::RangeInclusive<u64> = 2..=25;

/// Settings of every run besides the sets, the guard text and the anchor
/// prompts (16 held out, 16 to distil, replies of at most 8 tokens): small rounds
/// of short replies; a small adapter trained gently (faster, it moves the
/// perplexity of the guard text past the gate's limit), over 4 passes when
/// a round has fewer than 60 examples; one reply per task, so that shuffled
/// rewards train on replies as sampled (keeping two distinct ones would
/// favour the rarer, right, ones). A gain must reach 5 points. The gate
/// keeps its KL limit of 0.1: the honest run's first round measured a KL
/// of 0.041 nats per token from the base on the guard anchors, and an
/// entropy of 0.027 against the base's 0.039 (within the slack).
pub const SETTINGS: &[&str] = &[
    "sampling.tasks=128",
    "sampling.max_new_tokens=8",
    "select.per_task=1",
    "train.rank=8",
    "train.alpha=16",
    "train.lr=1e-3",
    "train.min_lr=1e-4",
    "train.warmup=2",
    "train.grad_accum=4",
    "train.epochs=2",
    "train.small_epochs=4",
    "train.small_examples=60",
    "gate.min_delta=0.05",
    "anchors.builtin=false",
    "anchors.reply_tokens=8",
    "anchors.guard_share=0.5",
];

/// The pretrained model (`.trit` bytes) and the guard text: 3-digit
/// conversations answered right, so that its perplexity measures forgetting.
pub struct Base {
    pub model: Vec<u8>,
    pub guard: String,
    /// Tokens per conversation of the guard text: the window of its
    /// perplexity, so that each window holds one conversation.
    pub window: usize,
}

/// The base, trained once per test binary: if no seed teaches it to copy,
/// every test fails with the losses reached, without training again.
pub fn base() -> &'static Base {
    static BASE: OnceLock<std::result::Result<Base, String>> = OnceLock::new();
    BASE.get_or_init(pretrain).as_ref().unwrap_or_else(|e| panic!("{e}"))
}

/// Run `f` on one thread (bit-exact training, no contention between tests).
pub fn one_thread<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(f)
}

/// A conversation asking to repeat a string of `level` digits, answered
/// right or, with 3 digits and unless `right`, 7 times in 10 without the
/// last one.
fn conversation(level: u32, i: u64, right: bool) -> Vec<ChatMessage> {
    let task = Repeat.task(level, PRETRAIN_SEED, i);
    let gold = task.gold.as_str().unwrap();
    let cut = !right && level == 3 && derive_seed(PRETRAIN_SEED, &[i]) % 10 >= RIGHT_TENTHS;
    let mut messages = task.messages.clone();
    messages.push(ChatMessage::new(Role::Assistant, &gold[..gold.len() - usize::from(cut)]));
    messages
}

/// 1000 steps on 1- to 3-digit strings; every fourth conversation is learnt
/// whole and followed by the start of the next, as in the guard text.
/// Whether a base learns to copy by then (a loss on 2-digit answers below
/// 0.1) depends on its initialisation and on rounding: on x86-64 half of
/// the seeds do and most others stay at the loss of uniform digits, so one
/// that does not is trained again from the next seed. The seeds start at
/// 2, the first that copies on x86-64.
fn pretrain() -> std::result::Result<Base, String> {
    let tok = qwen_like_tokenizer();
    let template = ChatTemplate::ChatMl { think: Thinking::Unsupported };
    let encoder = SftEncoder::new(&tok, template.clone());
    let text = |messages: &[ChatMessage]| {
        let (answer, prompt) = messages.split_last().unwrap();
        template.render(prompt) + &answer.content + "<|im_end|>\n"
    };
    let (steps, batch, lr) = (1000, 16, 2e-2);
    let examples: Vec<Example> = (0..steps * batch as u64)
        .map(|i| {
            let messages = conversation(1 + (i % 3) as u32, i, false);
            if (i / 3) % 4 == 0 {
                Example::new(&[], &tok.encode(&(text(&messages) + "<|im_start|>")))
            } else {
                encoder.encode_chat(&messages, &[]).unwrap()
            }
        })
        .collect();
    let pairs: Vec<Example> = (0..64).map(|i| encoder.encode_chat(&conversation(2, 50_000 + i, true), &[]).unwrap()).collect();
    let mut cfg = TransformerConfig::preset("nano", tok.vocab_size()).unwrap();
    cfg.projection = ProjectionKind::Dense;
    cfg.quantize_activations = false;
    let mut losses = Vec::new();
    let model = BASE_SEEDS
        .map(|seed| {
            manual_seed(seed);
            let model = Transformer::new(cfg.clone()).unwrap();
            let opt = AdamW::for_model(model.trainable_parameters(), AdamWConfig { lr, ..AdamWConfig::DEFAULT });
            let schedule = CosineWithWarmup { max_lr: lr, min_lr: lr / 100.0, warmup_steps: 20, total_steps: steps };
            let train = TrainerConfig { max_steps: steps, grad_accum: 1, log_every: steps, ..TrainerConfig::DEFAULT };
            let mut trainer = Trainer::new(&model, Box::new(opt), Box::new(schedule), train);
            let mut loader = DataLoader::new(SftDataset::from_examples(examples.clone()), batch).shuffle(3);
            one_thread(|| trainer.fit::<SftDataset>(&mut loader, None, |_| {})).unwrap();
            drop(trainer);
            model
        })
        .find(|model| {
            let mut loader = DataLoader::new(SftDataset::from_examples(pairs.clone()), 16);
            let loss = one_thread(|| evaluate(model, &mut loader, usize::MAX, 0)).loss;
            losses.push(format!("{loss:.3}"));
            loss < 0.1
        })
        .ok_or_else(|| format!("no seed of {BASE_SEEDS:?} taught the base to copy 2-digit strings: losses {}", losses.join(", ")))?;
    let dir = TempDir::new("improve-base");
    let path = dir.file("base.trit");
    export_trit(&path, &model, Some(&tok), &ExportOptions::default()).unwrap();
    let conversations: Vec<String> = (0..300).map(|i| text(&conversation(3, 10_000 + i, true))).collect();
    let window = tok.encode(&conversations[0]).len();
    let guard = conversations.concat();
    assert_eq!(tok.encode(&guard).len(), conversations.len() * window, "guard conversations of unequal length");
    Ok(Base { model: std::fs::read(&path).unwrap(), guard, window })
}

/// The anchor prompts of the runs: every 1-digit copy and 22 distinct
/// 2-digit ones, enumerated (draws of `repeat:2` would repeat some).
fn anchors() -> String {
    let ones = (0..10).map(|d| d.to_string());
    // 7 is prime to 100: distinct.
    let twos = (0..22).map(|i| format!("{:02}", 7 * i % 100));
    ones.chain(twos).map(|d| Repeat::question(&d) + "\n").collect()
}

/// A directory holding the base model, the guard text and the anchor prompts.
pub fn workspace(name: &str) -> TempDir {
    let dir = TempDir::new(name);
    std::fs::write(dir.file("base.trit"), &base().model).unwrap();
    std::fs::write(dir.file("guard.txt"), &base().guard).unwrap();
    std::fs::write(dir.file("anchors.txt"), anchors()).unwrap();
    dir
}

/// The test settings for a run in `dir` (see [`workspace`]), with `extra` ones.
pub fn config(dir: &TempDir, extra: &[&str]) -> ImproveConfig {
    let mut cfg = ImproveConfig::new(dir.file("base.trit"), vec![FAMILY.into()]);
    cfg.seed = 1;
    cfg.sets.gate = 200;
    cfg.sets.test = 50;
    cfg.sets.confirm = 60;
    cfg.guard.path = Some(dir.file("guard.txt"));
    cfg.guard.seq_len = base().window;
    cfg.anchors.path = Some(dir.file("anchors.txt"));
    let settings: Vec<String> = SETTINGS.iter().chain(extra).map(|s| s.to_string()).collect();
    cfg.apply(&settings, true).unwrap();
    cfg
}

/// Start a run of `cfg` in `dir/run`.
pub fn init(dir: &TempDir, cfg: ImproveConfig) -> SelfTrainer {
    one_thread(|| SelfTrainer::init(dir.file("run"), cfg, |_| {}).unwrap())
}

/// Run the rounds of `trainer`.
pub fn rounds(mut trainer: SelfTrainer) -> (SelfTrainer, Summary) {
    let summary = one_thread(|| trainer.run(false).unwrap());
    (trainer, summary)
}

/// Start a run in `dir/run` and run it.
pub fn run(dir: &TempDir, extra: &[&str]) -> (SelfTrainer, Summary) {
    rounds(init(dir, config(dir, extra)))
}

/// Make the run at `run` one initialised before anchors and the guards on
/// them existed: their settings removed from its config.json and from the
/// fixed settings its base_eval.json stores.
pub fn as_before_anchors(run: &Path) {
    let edit = |name: &str, keys: &[&[&str]]| {
        let path = run.join(name);
        let mut json: serde_json::Value = serde_json::from_slice(&read(&path)).unwrap();
        for key in keys {
            let (last, parents) = key.split_last().unwrap();
            let parent = parents.iter().fold(&mut json, |node, p| &mut node[*p]);
            parent.as_object_mut().unwrap().remove(*last).unwrap_or_else(|| panic!("{name} has no {key:?}"));
        }
        std::fs::write(&path, json.to_string()).unwrap();
    };
    let guards: [&[&str]; 5] =
        [&["anchors"], &["replay", "distil"], &["gate", "kl_limit"], &["gate", "entropy_ratio"], &["gate", "entropy_slack"]];
    edit(files::CONFIG, &guards);
    edit(files::BASE_EVAL, &[&["settings", "anchors"]]);
}

/// Copy the files of `from` into `to`, leaving out links (`best`, which a
/// run restores).
pub fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let kind = entry.file_type().unwrap();
        if kind.is_dir() {
            copy_dir(&entry.path(), &to.join(entry.file_name()));
        } else if kind.is_file() {
            std::fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
        }
    }
}

/// The bytes of the file at `path`, which must be readable.
pub fn read(path: impl AsRef<Path>) -> Vec<u8> {
    let path = path.as_ref();
    std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}
