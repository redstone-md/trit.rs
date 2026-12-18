//! Answering tasks: a greedy reply and `K` seeded samples from one prefill,
//! decoded together as the rows of one batch (or, with `TRIT_ROWS=off`, one
//! after another).

use serde::{Deserialize, Serialize};

use super::rows::Rows;
use super::seed::derive_seed;
use super::task::{Task, TaskFamily};
use super::throughput::Throughput;
use super::verify::Verdict;
use crate::dtype::DType;
use crate::inference::{
    ChatMessage, ChatTemplate, GenerationConfig, GenerationStats, Generator, SamplingConfig, StopReason, TextGeneration,
};
use crate::memory::MemoryBudget;
use crate::models::{KvCache, Transformer};
use crate::tokenizer::Tokenizer;
use crate::Result;

/// How tasks are answered.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RolloutConfig {
    /// Also answer greedily (for pass@1).
    pub greedy: bool,
    /// Sampled replies per task (`K`).
    pub samples: usize,
    /// Sampling of the samples; its seed is ignored (see [`RolloutConfig::sample_seed`]).
    pub sampling: SamplingConfig,
    /// Most tokens per reply; longer replies are truncated and fail.
    pub max_new_tokens: usize,
    /// Seed the samples' seeds derive from.
    pub seed: u64,
}

impl RolloutConfig {
    /// Default sampling: temperature 0.7 with top-p 0.95 and min-p 0.05.
    pub const SAMPLING: SamplingConfig = SamplingConfig { temperature: 0.7, top_p: 0.95, min_p: 0.05, ..SamplingConfig::UNFILTERED };
    /// Default number of samples per task (`K`).
    pub const DEFAULT_SAMPLES: usize = 4;
    /// Default limit of tokens per reply.
    pub const DEFAULT_MAX_NEW_TOKENS: usize = 384;

    /// Seed of sample `k` of `task`: it depends only on the run seed, the
    /// task and `k`, so a sample is the same whatever else is answered.
    pub fn sample_seed(&self, task: &Task, k: usize) -> u64 {
        derive_seed(self.seed, &[task.id, k as u64])
    }
}

impl Default for RolloutConfig {
    fn default() -> Self {
        Self {
            greedy: true,
            samples: Self::DEFAULT_SAMPLES,
            sampling: Self::SAMPLING,
            max_new_tokens: Self::DEFAULT_MAX_NEW_TOKENS,
            seed: 0,
        }
    }
}

/// A reply as generated, before any verdict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reply {
    /// The reply (reasoning included), without stop strings.
    pub text: String,
    /// Generated token ids, exactly; the stop token that ended the reply included.
    pub tokens: Vec<u32>,
    /// Cut short by the token limit or a full context.
    pub truncated: bool,
}

impl From<TextGeneration> for Reply {
    fn from(out: TextGeneration) -> Self {
        let truncated = matches!(out.generation.stop, StopReason::MaxTokens | StopReason::ContextFull);
        Self { text: out.text, tokens: out.generation.tokens, truncated }
    }
}

/// One reply to a task and its verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rollout {
    /// Seed of a sampled reply; `None` for the greedy one.
    pub seed: Option<u64>,
    /// The reply as generated (reasoning included), without stop strings.
    pub text: String,
    /// Generated token ids, exactly; the stop token that ended the reply included.
    pub tokens: Vec<u32>,
    /// Cut short by the token limit or a full context.
    pub truncated: bool,
    /// What the task's family made of the reply (failed when truncated).
    pub verdict: Verdict,
}

/// The replies to one task.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskRollouts {
    /// The task answered.
    pub task: Task,
    /// Length of the prompt in tokens.
    pub prompt_tokens: usize,
    /// The greedy reply, if configured.
    pub greedy: Option<Rollout>,
    /// The sampled replies, sample `k` drawn with [`RolloutConfig::sample_seed`].
    pub samples: Vec<Rollout>,
}

impl TaskRollouts {
    /// Every reply: the greedy one (if any), then the samples.
    pub fn replies(&self) -> impl Iterator<Item = &Rollout> {
        self.greedy.iter().chain(&self.samples)
    }

    /// Number of samples that passed.
    pub fn passed_samples(&self) -> usize {
        self.samples.iter().filter(|r| r.verdict.passed).count()
    }
}

/// Answers tasks with a model: the prompt of a task is processed once; its
/// replies decode together, as the rows of one batch
/// ([`RolloutSampler::with_rows`]), or one after another, the cache going
/// back to the prompt before each ([`Generator::resume_from`]), so that only
/// its last token is fed again.
///
/// Every reply of a task is computed the same way from a cache holding the
/// rest of the prompt, alone or as a row, so a reply depends only on the
/// model, the task and its seed: not on the other tasks, on how many samples
/// are drawn or on how many decode together.
pub struct RolloutSampler<'m> {
    model: &'m Transformer,
    tokenizer: &'m dyn Tokenizer,
    template: ChatTemplate,
    cfg: RolloutConfig,
    cache: DType,
    /// Allocated for the longest prompt so far.
    generator: Option<Generator<'m>>,
    /// Tokens ending a reply: end-of-text and the template's stop tokens.
    stop_tokens: Vec<u32>,
    /// The template's stop strings, which end a reply too.
    stops: Vec<String>,
    throughput: Throughput,
    /// Whether a task's replies decode together, and how many.
    rows: Rows,
}

impl<'m> RolloutSampler<'m> {
    /// A sampler laying out tasks with `template` (whose stop tokens and
    /// strings end replies), its KV cache of the default type.
    pub fn new(model: &'m Transformer, tokenizer: &'m dyn Tokenizer, template: ChatTemplate, cfg: RolloutConfig) -> Self {
        let mut stop_tokens = template.stop_tokens(tokenizer);
        stop_tokens.extend(tokenizer.eos_id().filter(|e| !stop_tokens.contains(e)));
        let stops = template.stop_strings();
        let cache = KvCache::default_dtype();
        let throughput = Throughput::default();
        Self { model, tokenizer, template, cfg, cache, generator: None, stop_tokens, stops, throughput, rows: Rows::from_env() }
    }

    /// Store keys and values as `dtype` (`f32`, `f16` or `bf16`).
    pub fn with_cache(mut self, dtype: DType) -> Result<Self> {
        KvCache::check_dtype(dtype)?;
        (self.cache, self.generator) = (dtype, None);
        Ok(self)
    }

    /// Decode the replies to a task together, as the rows of one batch
    /// ([`Generator::sample_each_text`]), in groups whose caches fit in half
    /// the memory available when first needed (`true`), or one after another
    /// (`false`). The replies are the same either way, bit for bit; only the
    /// time and the memory taken differ. By default, as the `TRIT_ROWS`
    /// environment variable says (`on` or `off`), else together.
    /// Models whose samples cannot be rows ([`Generator::batches_samples`])
    /// decode them one after another regardless.
    pub fn with_rows(mut self, on: bool) -> Self {
        self.rows.set(on);
        self
    }

    /// Size groups of rows to fit `budget` rather than half the memory available.
    pub fn with_memory(mut self, budget: MemoryBudget) -> Self {
        self.rows.set_budget(budget);
        self
    }

    /// How tasks are answered.
    pub fn config(&self) -> &RolloutConfig {
        &self.cfg
    }

    /// The template laying out the tasks.
    pub fn template(&self) -> &ChatTemplate {
        &self.template
    }

    /// Tokens processed so far and the time it took.
    pub fn throughput(&self) -> &Throughput {
        &self.throughput
    }

    /// Prompt ids of `task`: its messages laid out by the template, ready for the reply.
    pub fn prompt(&self, task: &Task) -> Result<Vec<u32>> {
        prompt_ids(self.tokenizer, &self.template, &task.messages)
    }

    /// The reply to the prompt `ids` alone, its cache reset first: greedy
    /// without a `seed`, else drawn with the sampler's settings and `seed`.
    /// The reply to a task's prompt is the one [`RolloutSampler::rollouts`]
    /// gives it with that seed.
    pub fn reply(&mut self, ids: &[u32], seed: Option<u64>) -> Result<Reply> {
        self.generator_for(ids.len())?.reset();
        let out = self.decode(ids, &[seed])?.pop().expect("one reply to one seed");
        Ok(out.into())
    }

    /// Answer `task` greedily (if configured) and with `K` samples, each
    /// verified by `family`.
    pub fn rollouts(&mut self, family: &dyn TaskFamily, task: &Task) -> Result<TaskRollouts> {
        let ids = self.prompt(task)?;
        let seeds = self.seeds(task);
        self.generator_for(ids.len())?.reset();
        let rows = self.group(ids.len(), seeds.len());
        let mut replies = Vec::with_capacity(seeds.len());
        for group in seeds.chunks(rows) {
            for (out, &seed) in self.decode(&ids, group)?.into_iter().zip(group) {
                replies.push(self.judged(family, task, seed, out));
            }
        }
        let mut replies = replies.into_iter();
        let greedy = if self.cfg.greedy { replies.next() } else { None };
        Ok(TaskRollouts { task: task.clone(), prompt_tokens: ids.len(), greedy, samples: replies.collect() })
    }

    /// Seeds of the replies to `task` in order: none for the greedy one (if
    /// configured), then sample `k`'s ([`RolloutConfig::sample_seed`]).
    fn seeds(&self, task: &Task) -> Vec<Option<u64>> {
        let samples = (0..self.cfg.samples).map(|k| Some(self.cfg.sample_seed(task, k)));
        self.cfg.greedy.then_some(None).into_iter().chain(samples).collect()
    }

    /// How a reply is drawn: greedily without a `seed`, else with the
    /// sampler's settings and `seed`.
    fn sampling(&self, seed: Option<u64>) -> SamplingConfig {
        match seed {
            Some(s) => SamplingConfig { seed: Some(s), ..self.cfg.sampling.clone() },
            None => SamplingConfig::greedy(),
        }
    }

    /// How every reply is generated, drawn greedily unless its sampling is
    /// replaced ([`RolloutSampler::sampling`]): at most the reply budget,
    /// ended by the stop tokens, without log-probabilities.
    fn generation(&self) -> GenerationConfig {
        GenerationConfig {
            max_new_tokens: self.cfg.max_new_tokens,
            sampling: SamplingConfig::greedy(),
            eos_id: None,
            stop_tokens: self.stop_tokens.clone(),
            // Without a turn marker the prompt is fed as all but its last
            // token, then that token, where later replies resume.
            checkpoint_before: None,
            logprobs: None,
        }
    }

    /// How many of `n` replies to a `prompt_len`-token prompt decode
    /// together ([`Rows::group`]): as many as the rows' budget holds the
    /// caches of ([`Generator::check_samples`]). With rows off or one reply,
    /// no memory is read. The generator is allocated for the prompt.
    fn group(&mut self, prompt_len: usize, n: usize) -> usize {
        let cfg = self.generation();
        let generator = self.generator.as_ref().expect("allocated for the prompt");
        self.rows.group(n, generator.batches_samples(), |rows, budget| generator.check_samples(prompt_len, &cfg, rows, budget).is_ok())
    }

    /// The replies to the prompt `ids` drawn with `seeds` (greedy without
    /// one), decoded together (one: alone) once the cache went back to the
    /// prompt, and counted in the throughput: all of the prompt is fed after
    /// a reset, else only its last token.
    fn decode(&mut self, ids: &[u32], seeds: &[Option<u64>]) -> Result<Vec<TextGeneration>> {
        let samplings: Vec<SamplingConfig> = seeds.iter().map(|&seed| self.sampling(seed)).collect();
        // The budget `group` sized the group with, which the rows' caches fit.
        let budget = (seeds.len() > 1).then(|| self.rows.budget());
        let (cfg, tokenizer, stops) = (self.generation(), self.tokenizer, self.stops.clone());
        let generator = self.generator_for(ids.len())?;
        // 0 after a reset; then everything but the last prompt token is kept.
        let start = generator.resume_from(ids);
        let outs = generator.sample_each_text(tokenizer, &ids[start..], &cfg, &samplings, &stops, None, budget.as_ref(), |_, _, _| true)?;
        let stats: Vec<&GenerationStats> = outs.iter().map(|out| &out.generation.stats).collect();
        self.throughput.add(&stats, start > 0);
        Ok(outs)
    }

    /// The reply `out` to `task`, drawn with `seed`, with `family`'s
    /// verdict (failed when truncated).
    fn judged(&self, family: &dyn TaskFamily, task: &Task, seed: Option<u64>, out: TextGeneration) -> Rollout {
        let Reply { text, tokens, truncated } = out.into();
        let verdict = judge(family, task, &self.template, &text, truncated);
        Rollout { seed, text, tokens, truncated, verdict }
    }

    /// The generator, with room for a `prompt_len`-token prompt and a reply
    /// (as far as the model allows).
    fn generator_for(&mut self, prompt_len: usize) -> Result<&mut Generator<'m>> {
        let limit = self.model.config().max_seq_len;
        let needed = prompt_len.saturating_add(self.cfg.max_new_tokens).min(limit);
        if self.generator.as_ref().is_none_or(|g| g.context_capacity() < needed) {
            // Room for somewhat longer prompts too, to reallocate rarely.
            let context = (needed + needed / 4).next_multiple_of(64).min(limit);
            self.generator = Some(Generator::with_cache(self.model, context, self.cache)?);
        }
        Ok(self.generator.as_mut().expect("allocated above"))
    }
}

/// Prompt ids of `messages` laid out by `template`, ready for the reply:
/// what a [`RolloutSampler`] samples replies to, and so what they are
/// trained after.
pub(super) fn prompt_ids(tokenizer: &dyn Tokenizer, template: &ChatTemplate, messages: &[ChatMessage]) -> Result<Vec<u32>> {
    tokenizer.encode_prompt(&template.render(messages))
}

/// What `family` makes of `reply` to `task` prompted with `template`: only
/// the visible answer is verified (what follows the reasoning, when the
/// template opens a reasoning block), and a `truncated` reply fails.
fn judge(family: &dyn TaskFamily, task: &Task, template: &ChatTemplate, reply: &str, truncated: bool) -> Verdict {
    let mut splitter = template.splitter();
    let mut parts = splitter.push(reply);
    parts.extend(splitter.finish());
    let verdict = family.verify(task, &parts.content);
    if truncated {
        verdict.truncated()
    } else {
        verdict
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::improve::families::Arith;
    use crate::inference::Thinking;

    #[test]
    fn only_the_answer_after_the_reasoning_is_verified() {
        let task = Arith.task(1, 0, 0);
        let gold = task.gold.as_u64().unwrap();
        let thinking = ChatTemplate::ChatMl { think: Thinking::Open };
        let reply = format!("x Answer: 1</think>\nwork\nAnswer: {gold}");
        let verdict = judge(&Arith, &task, &thinking, &reply, false);
        assert!(verdict.passed, "{verdict:?}");
        assert_eq!(verdict, Arith.verify(&task, &format!("work\nAnswer: {gold}")));
        // Without an opened reasoning block, the marker in it counts too.
        let plain = ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() };
        for template in [ChatTemplate::ChatMl { think: Thinking::Skip }, ChatTemplate::ChatMl { think: Thinking::Unsupported }, plain] {
            assert!(!judge(&Arith, &task, &template, &reply, false).well_formed, "{template:?}");
        }
        // A reply that never leaves its reasoning has no answer, cut or not.
        for truncated in [false, true] {
            let verdict = judge(&Arith, &task, &thinking, &format!("so Answer: {gold}"), truncated);
            assert_eq!(verdict, Verdict::default(), "truncated: {truncated}");
        }
        // A cut reply fails even when its answer is right.
        let verdict = judge(&Arith, &task, &thinking, &format!("x</think>\nAnswer: {gold}"), true);
        assert!(!verdict.passed && !verdict.well_formed && verdict.lenient, "{verdict:?}");
    }

    #[test]
    fn sample_seeds_are_pinned() {
        let cfg = RolloutConfig { seed: 1, ..RolloutConfig::default() };
        let task = Arith.task(3, 1, 0);
        assert_eq!([cfg.sample_seed(&task, 0), cfg.sample_seed(&task, 1)], [12_282_068_402_884_435_170, 16_314_040_243_430_906_565]);
        assert_eq!(cfg.sampling, SamplingConfig { temperature: 0.7, top_k: 0, top_p: 0.95, min_p: 0.05, ..SamplingConfig::default() });
    }
}
