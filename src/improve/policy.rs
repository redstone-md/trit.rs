//! The policies of a run: the frozen base model, alone or with an adapter,
//! rebuilt from the memory-mapped file whenever one is needed.

use std::path::{Path, PathBuf};

use super::config::ImproveConfig;
use super::rollout::{prompt_ids, RolloutConfig, RolloutSampler, TaskRollouts};
use super::scorecard::Scorecard;
use super::seed::{derive_seed, name_hash};
use super::task::{Task, TaskFamily, TaskSpec};
use super::throughput::Throughput;
use crate::data::{DataLoader, TokenDataset};
use crate::inference::{ChatMessage, ChatTemplate, Layout, Role};
use crate::io::{load_model, load_with_tokenizer, LoadOptions};
use crate::models::Transformer;
use crate::nn::LoraConfig;
use crate::storage::read_text;
use crate::tokenizer::{AnyTokenizer, Tokenizer};
use crate::{bail, Result, TritError};

/// Loads the policies of a run and lets them answer tasks.
pub struct Policies {
    model: PathBuf,
    tokenizer: AnyTokenizer,
    template: ChatTemplate,
    /// The template without reasoning, which anchor prompts are laid out with.
    direct: ChatTemplate,
    specs: Vec<TaskSpec>,
    /// Tokens of the guard text, if any.
    guard: Option<Vec<u32>>,
    guard_seq_len: usize,
    /// The model's context.
    max_seq_len: usize,
    /// [`Transformer::base_fingerprint`] of the base model.
    fingerprint: u64,
}

impl Policies {
    /// The policies of the run configured by `cfg`, whose tasks `specs` verify.
    pub fn new(cfg: &ImproveConfig, specs: Vec<TaskSpec>) -> Result<Self> {
        specs.iter().try_for_each(|s| s.family.ready())?;
        let opts = LoadOptions { no_vision: true, ..LoadOptions::default() };
        let (loaded, tokenizer) = load_with_tokenizer(&cfg.model, cfg.tokenizer.as_deref(), &opts)?;
        let tokenizer = tokenizer.ok_or_else(|| TritError::config("no tokenizer embedded in the model; set one"))?;
        // Evaluated with them, it would not be the model each round's adapter is trained on.
        if let Some(lora) = &loaded.model.config().lora {
            bail!(
                Config,
                "{}: the model stores LoRA adapters ({lora}), which the adapter of every round would replace: improve the model \
                 they were trained on",
                cfg.model.display()
            );
        }
        let template = cfg.layout.resolve(&tokenizer);
        let direct = Layout { think: false, ..cfg.layout.clone() }.resolve(&tokenizer);
        let guard = match &cfg.guard.path {
            Some(path) => {
                let mut ids = tokenizer.encode(&read_text(path)?);
                ids.truncate(cfg.guard.tokens);
                if ids.len() < 2 {
                    bail!(Config, "{}: the guard text needs at least two tokens", path.display());
                }
                Some(ids)
            }
            None => None,
        };
        let max_seq_len = loaded.model.config().max_seq_len;
        let guard_seq_len = cfg.guard.seq_len.min(max_seq_len);
        let fingerprint = loaded.model.base_fingerprint();
        Ok(Self { model: cfg.model.clone(), tokenizer, template, direct, specs, guard, guard_seq_len, max_seq_len, fingerprint })
    }

    /// [`Transformer::base_fingerprint`] of the base model.
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// A hash of the tokens of the guard text, if one is set.
    pub fn guard_fingerprint(&self) -> Option<u64> {
        Some(fold_ids(name_hash(""), self.guard.as_ref()?))
    }

    /// A hash of the prompt ids of `tasks`: it changes with the tokenizer
    /// and with the template they are laid out with.
    pub fn prompt_fingerprint(&self, tasks: &[Task]) -> Result<u64> {
        tasks.iter().try_fold(name_hash(""), |h, task| {
            let ids = self.prompt(task)?;
            Ok(fold_ids(derive_seed(h, &[ids.len() as u64]), &ids))
        })
    }

    /// The tokenizer.
    pub fn tokenizer(&self) -> &AnyTokenizer {
        &self.tokenizer
    }

    /// The template tasks are laid out with.
    pub fn template(&self) -> &ChatTemplate {
        &self.template
    }

    /// The template without reasoning (the run's, but for models that
    /// reason under `layout.think`): an empty reasoning block is pre-filled.
    pub fn direct(&self) -> &ChatTemplate {
        &self.direct
    }

    /// The model's context, in tokens.
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// The families and levels of the run.
    pub fn specs(&self) -> &[TaskSpec] {
        &self.specs
    }

    /// The base model with `adapter` on it (none: the base model), for inference.
    pub fn load(&self, adapter: Option<&Path>) -> Result<Transformer> {
        let opts = LoadOptions { adapter: adapter.map(Path::to_path_buf), no_vision: true, ..LoadOptions::default() };
        Ok(load_model(&self.model, &opts)?.model)
    }

    /// The base model with fresh adapters of `lora` to train, in place of
    /// any it stores (as an adapter file replaces them when applied).
    pub fn load_trainable(&self, lora: LoraConfig) -> Result<Transformer> {
        let opts = LoadOptions { lora: Some(lora), fresh_adapters: true, no_vision: true, ..LoadOptions::default() };
        Ok(load_model(&self.model, &opts)?.model)
    }

    /// Fails unless the adapters of `lora` fit the base model, such as when
    /// a target names none of its projections; judged on adapters of rank 1.
    pub fn check_adapters(&self, lora: LoraConfig) -> Result<()> {
        self.load_trainable(LoraConfig { rank: 1, ..lora }).map(drop)
    }

    /// Prompt ids of `task`, as rollouts lay it out.
    pub fn prompt(&self, task: &Task) -> Result<Vec<u32>> {
        prompt_ids(&self.tokenizer, &self.template, &task.messages)
    }

    /// Prompt ids of an anchor prompt `text`: one user message laid out
    /// without reasoning ([`Policies::direct`]).
    pub fn anchor_prompt(&self, text: &str) -> Result<Vec<u32>> {
        prompt_ids(&self.tokenizer, &self.direct, &[ChatMessage::new(Role::User, text)])
    }

    /// A sampler of `model` laying out prompts with `template`.
    pub fn sampler<'m>(&'m self, model: &'m Transformer, template: ChatTemplate, cfg: RolloutConfig) -> RolloutSampler<'m> {
        RolloutSampler::new(model, &self.tokenizer, template, cfg)
    }

    /// The family that verifies `task`.
    pub fn family(&self, task: &Task) -> Result<&dyn TaskFamily> {
        match self.specs.iter().find(|s| s.family.name() == task.family) {
            Some(spec) => Ok(&*spec.family),
            None => bail!(Config, "no task family '{}' in this run", task.family),
        }
    }

    /// Answer `tasks` with `model` as `cfg` says; `each` sees every task's
    /// replies as soon as they are verified, with what was processed for the
    /// tasks so far.
    pub fn answer(
        &self,
        model: &Transformer,
        tasks: &[Task],
        cfg: RolloutConfig,
        mut each: impl FnMut(&TaskRollouts, &Throughput) -> Result<()>,
    ) -> Result<Vec<TaskRollouts>> {
        let mut sampler = self.sampler(model, self.template.clone(), cfg);
        let mut out = Vec::with_capacity(tasks.len());
        for task in tasks {
            let replies = sampler.rollouts(self.family(task)?, task)?;
            each(&replies, sampler.throughput())?;
            out.push(replies);
        }
        Ok(out)
    }

    /// Greedy results of `model` on `tasks`, replies of at most `max_new` tokens.
    pub fn scorecard(&self, model: &Transformer, tasks: &[Task], max_new: usize) -> Result<Scorecard> {
        let cfg = RolloutConfig { greedy: true, samples: 0, max_new_tokens: max_new, ..RolloutConfig::default() };
        Ok(Scorecard::greedy(&self.answer(model, tasks, cfg, |_, _| Ok(()))?))
    }

    /// Perplexity of `model` on the guard text, if there is one.
    pub fn perplexity(&self, model: &Transformer) -> Option<f64> {
        let ids = self.guard.as_ref()?;
        let seq = self.guard_seq_len.min(ids.len() - 1).max(1);
        let mut loader = DataLoader::new(TokenDataset::from_tokens(ids.clone(), seq), 1).drop_last(false);
        Some(f64::from(crate::train::evaluate(model, &mut loader, usize::MAX, 0).loss).exp())
    }
}

/// `h` with the token `ids` mixed in, one after the other.
pub(super) fn fold_ids(h: u64, ids: &[u32]) -> u64 {
    ids.iter().fold(h, |h, &id| derive_seed(h, &[id.into()]))
}
