//! Several samples of one prompt ([`Generator::sample_n`]).
//!
//! The prompt is processed once; its cache is then forked into one row per
//! sample ([`KvCache::fork_rows`]) and the samples are decoded in lockstep,
//! every forward pass feeding each unfinished row its next token. A token
//! gets the same result whatever batch it is in (the kernels split no sum
//! by batch), so each row draws exactly the tokens that
//! [`Generator::generate`] would with the sample's settings (its seed
//! derived by [`SamplingConfig::for_sample`], or settings of its own:
//! [`Generator::sample_each_text`]).
//!
//! A row leaves the batch as soon as its sample ends
//! ([`KvCache::retain_rows`]), the last rows moving into the places of ended
//! ones. Decoding a batch is bound by the arithmetic of the int8 kernels,
//! not by streaming the weights, so a row kept in it costs a forward pass
//! nearly as much as a whole token: far more than copying the cached
//! positions of the row that moves (none when the ended rows are the last).
//! Between passes, rows without a constraint draw their next tokens on
//! several threads, each with its own sampler, and the tokens are passed
//! on in the order of the rows.
//!
//! Recurrent layers (whose states cannot be forked) and speculative
//! decoding (whose guesses follow one sequence) decode the samples one
//! after another instead, resuming from the prompt for each.

mod row;
#[cfg(test)]
mod tests;

use std::time::Instant;

use self::row::{GuideTemplate, OwnedGuide, Row};
use super::decode::{Decoding, TextSink};
use super::{Constraint, Generation, GenerationConfig, GenerationStats, Generator, SamplingConfig, TextGeneration, TokenLogprob};
use crate::data::Tokens;
use crate::kernels::pool;
use crate::memory::MemoryBudget;
use crate::models::KvCache;
use crate::tensor::NoGradGuard;
use crate::tokenizer::Tokenizer;
use crate::Result;

impl Generator<'_> {
    /// `n` samples continuing `prompt` (fed after the history): sample `i`
    /// is what [`Generator::generate`] draws with
    /// [`SamplingConfig::for_sample`](super::SamplingConfig::for_sample)`(i)`,
    /// so with one sample this is exactly `generate`.
    ///
    /// The prompt is processed once, its cache is copied into one row per
    /// sample and the rows are decoded together, every forward pass feeding
    /// each unfinished row its next token. The prompt's processing counts in
    /// the statistics of the first sample, and the time of decoding is shared
    /// among the samples, so that the statistics of all add up
    /// ([`GenerationStats::total`]).
    ///
    /// With one sample, the context then holds it as after `generate`; with
    /// more, it ends at the prompt (or, decoding one sample after another,
    /// before it at the latest checkpoint).
    pub fn sample_n(&mut self, prompt: &[u32], cfg: &GenerationConfig, n: usize) -> Result<Vec<Generation>> {
        self.sample_rows(prompt, cfg, &cfg.sampling.samples(n), None, None, |_, _, _| true)
    }

    /// Text-level [`Generator::sample_n`]: the tokens of every sample satisfy
    /// a copy of `constraint` if given (see [`Guide`](super::Guide)), its
    /// text goes to `on_text(sample, piece, logprobs)` in pieces as for
    /// [`Generator::generate_text_while`] (`false` stops that sample) and
    /// ends at any of `stops`. `logprobs` are those of the sample's tokens
    /// whose bytes the text was given so far, when asked for (else none).
    ///
    /// Every sample, the first included, follows a copy of `constraint`
    /// ([`Constraint::fork`]), which is left as it is; fails when it cannot
    /// be copied. Samples decoded together fail first when their caches
    /// need more memory than `budget` has (`None`: the memory available
    /// now; see [`Generator::check_samples`]).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_n_text(
        &mut self,
        tokenizer: &dyn Tokenizer,
        prompt: &[u32],
        cfg: &GenerationConfig,
        n: usize,
        stops: &[String],
        constraint: Option<&dyn Constraint>,
        budget: Option<&MemoryBudget>,
        on_text: impl FnMut(usize, &str, &[TokenLogprob]) -> bool,
    ) -> Result<Vec<TextGeneration>> {
        self.sample_each_text(tokenizer, prompt, cfg, &cfg.sampling.samples(n), stops, constraint, budget, on_text)
    }

    /// [`Generator::sample_n_text`] with sample `i` drawn with `samplings[i]`
    /// (its temperature, filters, penalty and seed) rather than
    /// `cfg.sampling.for_sample(i)`, `cfg.sampling` being unused: a greedy
    /// sample beside seeded ones, for example. Sample `i` is what
    /// [`Generator::generate_text_guided`] draws with
    /// `GenerationConfig { sampling: samplings[i].clone(), ..cfg.clone() }`,
    /// so with one sampling this is exactly that call.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_each_text(
        &mut self,
        tokenizer: &dyn Tokenizer,
        prompt: &[u32],
        cfg: &GenerationConfig,
        samplings: &[SamplingConfig],
        stops: &[String],
        constraint: Option<&dyn Constraint>,
        budget: Option<&MemoryBudget>,
        mut on_text: impl FnMut(usize, &str, &[TokenLogprob]) -> bool,
    ) -> Result<Vec<TextGeneration>> {
        let mut sinks: Vec<TextSink> = samplings.iter().map(|_| TextSink::new(stops)).collect();
        // Log-probabilities of every sample's tokens given to its text (not of a stop token).
        let mut given = vec![0; samplings.len()];
        let guide = constraint.map(|constraint| GuideTemplate { constraint, tokenizer });
        let generations = self.sample_rows(prompt, cfg, samplings, guide, budget, |i, t, logprobs| {
            given[i] = logprobs.len();
            sinks[i].push(&tokenizer.decode_bytes(&[t]), &mut |piece: &str| on_text(i, piece, logprobs))
        })?;
        let texts: Vec<String> = sinks
            .into_iter()
            .zip(&generations)
            .enumerate()
            .map(|(i, (sink, generation))| sink.finish(&mut |piece: &str| on_text(i, piece, &generation.logprobs[..given[i]])))
            .collect();
        Ok(texts.into_iter().zip(generations).map(|(text, generation)| TextGeneration { text, generation }).collect())
    }

    /// Fail, before any work, when `n` samples continuing a context of
    /// `context` tokens (history and prompt) need more memory than `budget`
    /// has: decoded in lockstep, every sample gets a cache of its own with
    /// room for the tokens it may add; one after another, they need none.
    pub fn check_samples(&self, context: usize, cfg: &GenerationConfig, n: usize, budget: &MemoryBudget) -> Result<()> {
        if n > 1 && self.batches_samples() {
            let bytes = self.model.config().kv_cache_bytes(n, self.sample_room(context, cfg), self.cache.dtype(), 0);
            budget.check(bytes, "KV cache of the samples")?;
        }
        Ok(())
    }

    /// Whether several samples decode as the rows of one batch: not with
    /// speculative decoding or recurrent layers, which decode them one after
    /// another, each resuming from the prompt.
    pub fn batches_samples(&self) -> bool {
        self.speculator.is_none() && !self.cache.has_linear()
    }

    /// Positions a row of samples continuing a `context`-token context
    /// needs: room for the tokens it may feed, not for the whole context.
    fn sample_room(&self, context: usize, cfg: &GenerationConfig) -> usize {
        self.cache.capacity().min(context.saturating_add(cfg.max_new_tokens))
    }

    /// One sample of `prompt` drawn with each of `samplings`, guided by
    /// copies of `guide`, passing every new token of sample `i` to
    /// `on_token(i, token, logprobs)` with the sample's log-probabilities so
    /// far (`false` ends the sample); samples decoded together must fit in
    /// `budget` (`None`: the memory available).
    fn sample_rows(
        &mut self,
        prompt: &[u32],
        cfg: &GenerationConfig,
        samplings: &[SamplingConfig],
        guide: Option<GuideTemplate<'_>>,
        budget: Option<&MemoryBudget>,
        on_token: impl FnMut(usize, u32, &[TokenLogprob]) -> bool,
    ) -> Result<Vec<Generation>> {
        if samplings.len() > 1 && self.batches_samples() {
            self.decode_rows(prompt, cfg, samplings, guide, budget, on_token)
        } else {
            self.decode_one_by_one(prompt, cfg, samplings, guide, on_token)
        }
    }

    /// The samples one after another, each resuming from the prompt.
    fn decode_one_by_one(
        &mut self,
        prompt: &[u32],
        cfg: &GenerationConfig,
        samplings: &[SamplingConfig],
        guide: Option<GuideTemplate<'_>>,
        mut on_token: impl FnMut(usize, u32, &[TokenLogprob]) -> bool,
    ) -> Result<Vec<Generation>> {
        let n = samplings.len();
        let context = [self.history.as_slice(), prompt].concat();
        // Images of the context, known once it was fed.
        let mut images = Vec::new();
        let mut samples = Vec::with_capacity(n);
        for (i, sampling) in samplings.iter().enumerate() {
            let fed = if i == 0 { context.len() - prompt.len() } else { self.resume_with_images(&context, &images) };
            let cfg = GenerationConfig { sampling: sampling.clone(), ..cfg.clone() };
            let mut owned = guide.map(|g| g.copy()).transpose()?;
            let mut guide = owned.as_mut().map(|g| g.guide());
            samples.push(self.generate_logged(&context[fed..], &cfg, guide.as_mut(), |t, logprobs| on_token(i, t, logprobs))?);
            if i == 0 {
                images = self.vision.history().to_vec();
            }
        }
        if n > 1 {
            self.resume_with_images(&context, &images);
        }
        Ok(samples)
    }

    /// The samples as rows of one batch, decoded in lockstep, once their
    /// caches were found to fit in `budget` (`None`: the memory available).
    fn decode_rows(
        &mut self,
        prompt: &[u32],
        cfg: &GenerationConfig,
        samplings: &[SamplingConfig],
        guide: Option<GuideTemplate<'_>>,
        budget: Option<&MemoryBudget>,
        mut on_token: impl FnMut(usize, u32, &[TokenLogprob]) -> bool,
    ) -> Result<Vec<Generation>> {
        let n = samplings.len();
        let budget = budget.copied().unwrap_or_else(MemoryBudget::detect);
        self.check_samples(self.history.len() + prompt.len(), cfg, n, &budget)?;
        let t0 = Instant::now();
        let logits = self.feed_prompt(prompt, cfg.checkpoint_before)?;
        let prefill = GenerationStats {
            prompt_tokens: prompt.len(),
            prefill_secs: t0.elapsed().as_secs_f64(),
            vision_secs: self.vision.take_encode_secs(),
            ..Default::default()
        };
        let capacity = self.cache.capacity();
        let mut cache = self.cache.fork_rows(n, self.sample_room(self.history.len(), cfg))?;
        let mut rows: Vec<Row> = samplings
            .iter()
            .enumerate()
            .map(|(i, sampling)| Row::new(i, Decoding::new(cfg, sampling.clone(), capacity), self.history.clone(), logits.clone()))
            .collect();
        // The constraint of every row, if any.
        let mut guides: Vec<OwnedGuide> = match guide {
            Some(g) => samplings.iter().map(|_| g.copy()).collect::<Result<_>>()?,
            None => Vec::new(),
        };
        // The sample in every row of the cache.
        let mut slots: Vec<usize> = (0..n).collect();
        while !slots.is_empty() {
            let t = Instant::now();
            let feed: Vec<Option<u32>> = if guides.is_empty() {
                // Each row draws with its own sampler from its own logits: in
                // parallel, it draws what it would one after another. The
                // tokens are passed on in order on this thread.
                let mut going: Vec<&mut Row> = rows.iter_mut().filter(|r| r.going()).collect();
                pool::for_each_chunk(&mut going, 1, |_, row| row[0].draw());
                slots.iter().map(|&i| rows[i].deliver(&mut on_token)).collect()
            } else {
                slots.iter().map(|&i| rows[i].step(&mut guides[i].guide(), &mut on_token)).collect()
            };
            let keep = compaction(&feed);
            if !keep.is_empty() && keep.len() < feed.len() {
                cache.retain_rows(&keep);
            }
            let ids: Vec<u32> = keep.iter().map(|&r| feed[r].expect("kept rows go on")).collect();
            let kept: Vec<usize> = keep.iter().map(|&r| slots[r]).collect();
            if !ids.is_empty() {
                for (logits, &i) in self.run_rows(&mut cache, ids).chunks(self.model.config().vocab_size).zip(&kept) {
                    rows[i].fed(logits);
                }
            }
            // The rows that took part in the iteration share its time.
            let share = t.elapsed().as_secs_f64() / slots.len() as f64;
            slots.iter().for_each(|&i| rows[i].spent(share));
            slots = kept;
        }
        Ok(rows.into_iter().enumerate().map(|(i, row)| row.finish(if i == 0 { prefill.clone() } else { Default::default() })).collect())
    }

    /// One forward pass feeding row `r` of `cache` the token `ids[r]`: the
    /// next-position logits of every row, `[rows, vocab]`.
    fn run_rows(&self, cache: &mut KvCache, ids: Vec<u32>) -> Vec<f32> {
        let rows = ids.len();
        debug_assert_eq!(rows, cache.rows(), "a token for every row");
        let _no_grad = NoGradGuard::new();
        let hidden = self.model.forward_hidden(&Tokens::new(ids, rows, 1), Some(cache));
        self.model.last_logits(&hidden, 1).to_vec()
    }
}

/// The rows of a batch to keep ([`KvCache::retain_rows`]) when the rows
/// `feed` has no token for ended: those that go on, the last ones moved
/// into the places of ended ones before them.
fn compaction(feed: &[Option<u32>]) -> Vec<usize> {
    let live = feed.iter().flatten().count();
    let mut movers = (live..feed.len()).filter(|&r| feed[r].is_some());
    (0..live).map(|r| if feed[r].is_some() { r } else { movers.next().expect("a row going on for every gap") }).collect()
}
