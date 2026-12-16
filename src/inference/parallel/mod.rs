//! Several samples of one prompt ([`Generator::sample_n`]).
//!
//! The prompt is processed once; its cache is then forked into one row per
//! sample ([`KvCache::fork_rows`]) and the samples are decoded in lockstep,
//! every forward pass feeding each unfinished row its next token. A token
//! gets the same result whatever batch it is in (the kernels split no sum
//! by batch), so each row draws exactly the tokens that
//! [`Generator::generate`] would with the sample's seed
//! ([`SamplingConfig::for_sample`](super::SamplingConfig::for_sample)).
//!
//! Finished rows stay in the batch, fed a filler token, until dropping them
//! ([`KvCache::retain_rows`]) saves a whole tile of the ternary kernels
//! ([`planar2::MAX_TILE`] tokens), which stream the weights once per tile:
//! below that a finished row costs a little arithmetic, while dropping it
//! copies the cached positions of a row.
//!
//! Recurrent layers (whose states cannot be forked) and speculative
//! decoding (whose guesses follow one sequence) decode the samples one
//! after another instead, resuming from the prompt for each.

mod row;
#[cfg(test)]
mod tests;

use std::time::Instant;

use self::row::{GuideTemplate, Row};
use super::decode::TextSink;
use super::{Constraint, Generation, GenerationConfig, GenerationStats, Generator, TextGeneration};
use crate::data::Tokens;
use crate::kernels::planar2;
use crate::memory::MemoryBudget;
use crate::models::KvCache;
use crate::tensor::NoGradGuard;
use crate::tokenizer::Tokenizer;
use crate::Result;

/// Token fed to finished rows that are still in the batch (their logits are ignored).
const FILLER: u32 = 0;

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
        self.sample_rows(prompt, cfg, n, None, |_, _| true)
    }

    /// Text-level [`Generator::sample_n`]: the tokens of every sample satisfy
    /// a copy of `constraint` if given (see [`Guide`](super::Guide)), its
    /// text goes to `on_text(sample, piece)` in pieces as for
    /// [`Generator::generate_text_while`] (`false` stops that sample) and
    /// ends at any of `stops`.
    ///
    /// Every sample, the first included, follows a copy of `constraint`
    /// ([`Constraint::fork`]), which is left as it is; fails when it cannot
    /// be copied.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_n_text(
        &mut self,
        tokenizer: &dyn Tokenizer,
        prompt: &[u32],
        cfg: &GenerationConfig,
        n: usize,
        stops: &[String],
        constraint: Option<&dyn Constraint>,
        mut on_text: impl FnMut(usize, &str) -> bool,
    ) -> Result<Vec<TextGeneration>> {
        let mut sinks: Vec<TextSink> = (0..n).map(|_| TextSink::new(stops)).collect();
        let guide = constraint.map(|constraint| GuideTemplate { constraint, tokenizer });
        let generations = self.sample_rows(prompt, cfg, n, guide, |i, t| {
            sinks[i].push(&tokenizer.decode_bytes(&[t]), &mut |piece: &str| on_text(i, piece))
        })?;
        let texts = sinks.into_iter().enumerate().map(|(i, sink)| sink.finish(&mut |piece: &str| on_text(i, piece)));
        Ok(texts.zip(generations).map(|(text, generation)| TextGeneration { text, generation }).collect())
    }

    /// Whether samples can be decoded as rows of one batch.
    fn batches_samples(&self) -> bool {
        self.speculator.is_none() && !self.cache.has_linear()
    }

    /// [`Generator::sample_n`] guided by copies of `guide`, passing every
    /// new token of sample `i` to `on_token(i, token)` (`false` ends the sample).
    fn sample_rows(
        &mut self,
        prompt: &[u32],
        cfg: &GenerationConfig,
        n: usize,
        guide: Option<GuideTemplate<'_>>,
        on_token: impl FnMut(usize, u32) -> bool,
    ) -> Result<Vec<Generation>> {
        if n > 1 && self.batches_samples() {
            self.decode_rows(prompt, cfg, n, guide, on_token)
        } else {
            self.decode_one_by_one(prompt, cfg, n, guide, on_token)
        }
    }

    /// The samples one after another, each resuming from the prompt.
    fn decode_one_by_one(
        &mut self,
        prompt: &[u32],
        cfg: &GenerationConfig,
        n: usize,
        guide: Option<GuideTemplate<'_>>,
        mut on_token: impl FnMut(usize, u32) -> bool,
    ) -> Result<Vec<Generation>> {
        let context = [self.history.as_slice(), prompt].concat();
        // Images of the context, known once it was fed.
        let mut images = Vec::new();
        let mut samples = Vec::with_capacity(n);
        for i in 0..n {
            let fed = if i == 0 { context.len() - prompt.len() } else { self.resume_with_images(&context, &images) };
            let cfg = GenerationConfig { sampling: cfg.sampling.for_sample(i), ..cfg.clone() };
            let mut owned = guide.map(|g| g.copy()).transpose()?;
            let mut guide = owned.as_mut().map(|g| g.guide());
            samples.push(self.generate_guided(&context[fed..], &cfg, guide.as_mut(), |t| on_token(i, t))?);
            if i == 0 {
                images = self.vision.history().to_vec();
            }
        }
        if n > 1 {
            self.resume_with_images(&context, &images);
        }
        Ok(samples)
    }

    /// The samples as rows of one batch, decoded in lockstep.
    fn decode_rows(
        &mut self,
        prompt: &[u32],
        cfg: &GenerationConfig,
        n: usize,
        guide: Option<GuideTemplate<'_>>,
        mut on_token: impl FnMut(usize, u32) -> bool,
    ) -> Result<Vec<Generation>> {
        let t0 = Instant::now();
        let logits = self.feed_prompt(prompt, cfg.checkpoint_before)?;
        let prefill = GenerationStats {
            prompt_tokens: prompt.len(),
            prefill_secs: t0.elapsed().as_secs_f64(),
            vision_secs: self.vision.take_encode_secs(),
            ..Default::default()
        };
        // Rows need room for the tokens they may feed, not for the whole context.
        let capacity = self.cache.capacity();
        let room = capacity.min(self.history.len().saturating_add(cfg.max_new_tokens));
        let bytes = self.model.config().kv_cache_bytes(n, room, self.cache.dtype(), 0);
        MemoryBudget::detect().check(bytes, "KV cache of the samples")?;
        let mut cache = self.cache.fork_rows(n, room)?;
        let mut rows = (0..n)
            .map(|i| {
                let guide = guide.map(|g| g.copy()).transpose()?;
                Ok(Row::new(i, cfg.sampling.for_sample(i), self.history.clone(), logits.clone(), guide))
            })
            .collect::<Result<Vec<_>>>()?;
        // The sample in every row of the cache; `None` once it ended.
        let mut slots: Vec<Option<usize>> = (0..n).map(Some).collect();
        loop {
            let t = Instant::now();
            let started: Vec<usize> = slots.iter().flatten().copied().collect();
            let mut feed: Vec<Option<u32>> = slots.iter().map(|s| s.and_then(|i| rows[i].step(cfg, capacity, &mut on_token))).collect();
            let live = feed.iter().flatten().count();
            if live > 0 {
                slots = feed.iter().zip(&slots).map(|(token, &slot)| slot.filter(|_| token.is_some())).collect();
                if planar2::tiles(live).count() < planar2::tiles(feed.len()).count() {
                    let keep = compaction(&feed);
                    cache.retain_rows(&keep);
                    (feed, slots) = (keep.iter().map(|&r| feed[r]).collect(), keep.iter().map(|&r| slots[r]).collect());
                }
                let ids = feed.iter().map(|t| t.unwrap_or(FILLER)).collect();
                for (logits, slot) in self.run_rows(&mut cache, ids).chunks(self.model.config().vocab_size).zip(&slots) {
                    if let Some(i) = slot {
                        rows[*i].fed(logits);
                    }
                }
            }
            // The rows that took part in the iteration share its time.
            let share = t.elapsed().as_secs_f64() / started.len() as f64;
            started.iter().for_each(|&i| rows[i].spent(share));
            if live == 0 {
                break;
            }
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
/// `feed`s without a token ended: those that go on, the last ones moved
/// into the places of ended ones before them.
fn compaction(feed: &[Option<u32>]) -> Vec<usize> {
    let live = feed.iter().flatten().count();
    let mut movers = (live..feed.len()).filter(|&r| feed[r].is_some());
    (0..live).map(|r| if feed[r].is_some() { r } else { movers.next().expect("a row going on for every gap") }).collect()
}
