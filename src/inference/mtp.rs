//! Guesses of the multi-token prediction head of the model being decoded
//! ([`crate::models::MtpHead`]) for speculative decoding.
//!
//! The head pairs the model's final hidden state at each position `p` with
//! the token at `p + 1`; its cache holds one entry per pair. The generator
//! hands over the hidden states of every forward pass
//! ([`MtpDrafter::observe`]), so the entries follow the model's context:
//! a pair is added once the token after its position is known, and dropped
//! where the context changes (rejected guesses, another prompt, a reset).
//! Guessing starts from the head's output for the last pair, which
//! predicts the next token; paired with that token it stands in for the
//! model's hidden state of the following position, and so on. The entries
//! of rejected guesses leave the cache again; those of accepted ones stay
//! (as in mlx-vlm), so a round runs the head over one new pair with the
//! model's own hidden state, not over every accepted token again.
//!
//! Where the model's context is cut back because its hidden states change
//! although the tokens do not (another image at the same place), the
//! generator says so ([`MtpDrafter::forget_from`]). A pair whose hidden
//! state is gone (the context continues differently right after a position
//! already paired, and the model does not run that position again) is left
//! out: entries keep the rotary positions of their pairs, so the gap is only
//! a missing key. A model returning to a recurrent checkpoint runs it again,
//! so the pair is made from the new hidden state.

use super::PREFILL_CHUNK;
use crate::dtype::DType;
use crate::memory::MemoryBudget;
use crate::models::{KvCache, Transformer};
use crate::nn::Shortlist;
use crate::tensor::{NoGradGuard, Tensor};
use crate::{bail, Result};

/// Tokens the head chooses its guesses from: the one it thinks most likely
/// is practically always among those a sketch of the vocabulary ranks best.
const CHOICES: usize = 256;

/// Guess source over the multi-token prediction head of a model (see the module documentation).
pub struct MtpDrafter<'m> {
    model: &'m Transformer,
    cache: KvCache,
    /// Gives the logits of the tokens that matter, where all take longer.
    shortlist: Option<Shortlist>,
    /// The context the entries follow: the model's as last seen (ahead of
    /// the generator's history by the guesses of a verification pass), and
    /// the guesses drafted after it.
    tokens: Vec<u32>,
    /// Position `p` of the pair (hidden state at `p`, token at `p + 1`) of
    /// every entry of `cache`.
    pairs: Vec<usize>,
    /// Final hidden states of positions `from..` that are not paired yet, row-major.
    rows: Vec<f32>,
    from: usize,
    /// The head's output `[1, 1, W]` for the last pair.
    seed: Option<Tensor>,
}

/// Length of the common prefix of `a` and `b`.
fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl<'m> MtpDrafter<'m> {
    /// Guess with the head of `model` for contexts of up to `capacity`
    /// tokens, caching its keys and values as `dtype`.
    pub fn new(model: &'m Transformer, capacity: usize, dtype: DType) -> Result<Self> {
        if model.mtp().is_none() {
            bail!(Config, "the model has no multi-token prediction head");
        }
        // Room for the guesses of a pass after a full context.
        let capacity = capacity + PREFILL_CHUNK;
        let bytes = model.config().mtp_config().kv_cache_bytes(1, capacity, dtype, 0); // no recurrent layers
        MemoryBudget::detect().check(bytes, "KV cache of the prediction head")?;
        let cache = model.new_mtp_cache(capacity, dtype)?;
        let shortlist = model.logits_shortlist(CHOICES).transpose()?;
        Ok(Self { model, cache, shortlist, tokens: Vec::new(), pairs: Vec::new(), rows: Vec::new(), from: 0, seed: None })
    }

    pub fn model(&self) -> &'m Transformer {
        self.model
    }

    /// Bytes of the head's cache and of the hidden states waiting to be paired.
    pub fn cache_bytes(&self) -> usize {
        self.cache.memory_bytes() + std::mem::size_of_val(self.rows.as_slice())
    }

    pub(super) fn reset(&mut self) {
        self.cache.clear();
        self.tokens.clear();
        self.pairs.clear();
        self.rows.clear();
        self.from = 0;
        self.seed = None;
    }

    /// Width of a final hidden state.
    fn state_width(&self) -> usize {
        self.model.config().state_width()
    }

    /// Positions whose hidden states are waiting to be paired: `from..` this.
    fn rows_end(&self) -> usize {
        self.from + self.rows.len() / self.state_width()
    }

    /// Keep the pairs of positions `< pairs_before` and the hidden states of
    /// positions `< rows_before`.
    fn cut(&mut self, pairs_before: usize, rows_before: usize) {
        let keep = self.pairs.partition_point(|&p| p < pairs_before);
        if keep < self.pairs.len() {
            self.pairs.truncate(keep);
            self.cache.truncate(keep);
            self.seed = None;
        }
        if self.from > rows_before {
            // Waiting from the first unpaired position: the model may run it again.
            (self.from, self.rows) = (self.pairs.last().map_or(0, |p| p + 1), Vec::new());
        }
        let h = self.state_width();
        self.rows.truncate((rows_before - self.from).min(self.rows.len() / h) * h);
    }

    /// Follow the model's context `context`: forget the pairs and hidden
    /// states that depend on tokens after its common prefix with the
    /// context seen so far (rejected guesses among them).
    fn align(&mut self, context: &[u32]) {
        let same = common_prefix(&self.tokens, context);
        self.cut(same.saturating_sub(1), same);
        self.tokens.truncate(same);
        self.tokens.extend_from_slice(&context[same..]);
    }

    /// Forget what follows from the model's hidden states of positions
    /// `len..`: the model runs them again, and they may change although
    /// their tokens do not (another image there).
    pub(super) fn forget_from(&mut self, len: usize) {
        self.cut(len, len);
    }

    /// Take the final hidden states `hidden` (`[1, T, W]`) of the model for
    /// the last `T` tokens of `prefix` followed by `fed`, its context after
    /// a forward pass.
    pub(super) fn observe(&mut self, prefix: &[u32], fed: &[u32], hidden: &Tensor) -> Result<()> {
        let context: Vec<u32> = prefix.iter().chain(fed).copied().collect();
        self.align(&context);
        let start = context.len() - hidden.size(1);
        if self.rows_end() < start {
            // The hidden states in between are gone.
            (self.from, self.rows) = (start, Vec::new());
        }
        // New states replace those of the same positions; positions before
        // `from` are paired already or gone (the context is the same up to here).
        let skip = self.from.saturating_sub(start);
        let h = self.state_width();
        self.rows.truncate((start + skip - self.from) * h);
        self.rows.extend_from_slice(&hidden.data()[skip * h..]);
        // Long feeds (prompts) are paired as they go.
        if self.rows.len() / h >= PREFILL_CHUNK {
            self.catch_up()?;
        }
        Ok(())
    }

    /// Pair the hidden states with the tokens after them as far as the
    /// context `context` (the model's, possibly followed by a token it is
    /// about to be fed) goes.
    pub(super) fn prefill(&mut self, context: &[u32]) -> Result<()> {
        self.align(context);
        self.catch_up()
    }

    /// Run the head over every pair that can be formed.
    fn catch_up(&mut self) -> Result<()> {
        let _no_grad = NoGradGuard::new();
        let h = self.state_width();
        let first = self.pairs.last().map_or(0, |p| p + 1).max(self.from);
        let end = self.rows_end().min(self.tokens.len().saturating_sub(1));
        let mut at = first;
        while at < end {
            let stop = (at + PREFILL_CHUNK).min(end);
            let rows = self.rows[(at - self.from) * h..(stop - self.from) * h].to_vec();
            let hidden = Tensor::from_vec(rows, [1, stop - at, h]);
            let out = self.model.forward_mtp(&self.tokens[at + 1..=stop], &hidden, at, &mut self.cache);
            self.seed = Some(out.narrow(1, stop - at - 1, 1));
            self.pairs.extend(at..stop);
            at = stop;
        }
        if end > self.from {
            self.rows.drain(..(end - self.from) * h);
            self.from = end;
        }
        Ok(())
    }

    /// Logits for the token after `context` (the model's context and the
    /// token it is about to be fed), from which [`MtpDrafter::step`]
    /// continues; `None` when the head has no pair to guess from.
    pub(super) fn start(&mut self, context: &[u32]) -> Result<Option<Vec<f32>>> {
        self.prefill(context)?;
        let Some(last) = context.len().checked_sub(2) else { return Ok(None) };
        let Some(seed) = self.seed.as_ref().filter(|_| self.pairs.last() == Some(&last)) else { return Ok(None) };
        let _no_grad = NoGradGuard::new();
        Ok(Some(self.logits(seed)))
    }

    /// Logits for the head's output `[1, 1, W]`, at least of the likely tokens.
    fn logits(&self, out: &Tensor) -> Vec<f32> {
        match &self.shortlist {
            Some(shortlist) => shortlist.outputs(&self.model.mtp_outputs(out)),
            None => self.model.mtp_logits(out).to_vec(),
        }
    }

    /// Logits for the token after the guess `token`; the guess becomes a pair
    /// whose hidden state is the head's own output for the pair before.
    pub(super) fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        let _no_grad = NoGradGuard::new();
        let (seed, at) = (self.seed.take().expect("drafting"), self.pairs.last().expect("drafting") + 1);
        let out = self.model.forward_mtp(&[token], &seed, at, &mut self.cache);
        let logits = self.logits(&out);
        self.pairs.push(at);
        self.tokens.push(token);
        self.seed = Some(out);
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Tokens;
    use crate::models::TransformerConfig;
    use crate::tensor::no_grad;

    /// Logits of the head after `pieces` of pairs `(tokens after the
    /// hidden states, hidden states, position of the first)` in one cache.
    fn reference(m: &Transformer, pieces: &[(&[u32], Tensor, usize)]) -> Vec<f32> {
        let mut cache = m.new_mtp_cache(512, DType::F32).unwrap();
        let out = pieces.iter().map(|(tokens, hidden, at)| m.forward_mtp(tokens, hidden, *at, &mut cache)).last().unwrap();
        m.logits(&out.narrow(1, out.size(1) - 1, 1)).to_vec()
    }

    #[test]
    fn pairs_follow_the_context() {
        crate::rng::manual_seed(31);
        let m = Transformer::new(TransformerConfig { mtp_layers: 1, ..TransformerConfig::new(13, 16, 2, 2, 1, 512) }).unwrap();
        let ids: Vec<u32> = (0..300u32).map(|i| (i * 7 + i / 5) % 13).collect();
        let other: Vec<u32> = ids[..150].iter().chain(&[5, 3, 8, 1, 9, 2]).copied().collect();
        no_grad(|| {
            let hidden = |seq: &[u32]| m.forward_hidden(&Tokens::single(seq), None);
            let (h, h2) = (hidden(&ids), hidden(&other));
            let mut d = MtpDrafter::new(&m, 512, DType::F32).unwrap();
            // A prompt fed in two passes (paired as it goes), then the head guesses after `ids[..281]`.
            d.observe(&[], &ids[..200], &h.narrow(1, 0, 200)).unwrap();
            d.observe(&ids[..200], &ids[200..280], &h.narrow(1, 200, 80)).unwrap();
            let got = d.start(&ids[..281]).unwrap().unwrap();
            assert!(crate::stats::all_close(&got, &reference(&m, &[(&ids[1..281], h.narrow(1, 0, 280), 0)]), 1e-4, 1e-4));
            // A guess, then the context is cut back to 150 tokens and continues
            // differently: the pairs before the cut stay, the one at it is gone.
            d.step(4).unwrap();
            d.observe(&other[..150], &other[150..], &h2.narrow(1, 150, 6)).unwrap();
            let got = d.start(&[&other[..], &[7]].concat()).unwrap().unwrap();
            let tail = [&other[151..], &[7]].concat();
            let want = reference(&m, &[(&ids[1..150], h.narrow(1, 0, 149), 0), (&tail, h2.narrow(1, 150, 6), 150)]);
            assert!(crate::stats::all_close(&got, &want, 1e-4, 1e-4));
            // Nothing to guess from without a pair before the next token.
            d.reset();
            assert!(d.start(&ids[..2]).unwrap().is_none());
        });
    }

    #[test]
    fn states_fed_again_are_paired() {
        crate::rng::manual_seed(32);
        let m = Transformer::new(TransformerConfig { mtp_layers: 1, ..TransformerConfig::new(13, 16, 2, 2, 1, 512) }).unwrap();
        let ids: Vec<u32> = (0..100u32).map(|i| (i * 5 + i / 3) % 13).collect();
        no_grad(|| {
            let hidden = |seq: &[u32]| m.forward_hidden(&Tokens::single(seq), None);
            let h = hidden(&ids);
            // The context continues differently after 80 tokens, and the
            // model returns to a checkpoint at 60: the state at 79 comes again.
            let other: Vec<u32> = ids[..80].iter().chain(&[5, 3, 8, 1, 9, 2]).copied().collect();
            let h2 = hidden(&other);
            let mut d = MtpDrafter::new(&m, 512, DType::F32).unwrap();
            d.observe(&[], &ids, &h).unwrap();
            d.prefill(&ids).unwrap();
            d.observe(&other[..60], &other[60..], &h2.narrow(1, 60, 26)).unwrap();
            let got = d.start(&[&other[..], &[7]].concat()).unwrap().unwrap();
            assert_eq!(d.pairs, (0..86).collect::<Vec<_>>());
            let tail = [&other[80..], &[7]].concat();
            let want = reference(&m, &[(&ids[1..80], h.narrow(1, 0, 79), 0), (&tail, h2.narrow(1, 79, 7), 79)]);
            assert!(crate::stats::all_close(&got, &want, 1e-4, 1e-4));
            // The same tokens with other states from 5 on (another image there).
            let mut alt = ids.clone();
            alt[5..13].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
            let h3 = hidden(&alt);
            d.forget_from(5);
            d.observe(&ids[..5], &ids[5..], &h3.narrow(1, 5, 95)).unwrap();
            let next = [&ids[..], &[7]].concat();
            let got = d.start(&next).unwrap().unwrap();
            let want = reference(&m, &[(&next[1..], h3, 0)]);
            assert!(crate::stats::all_close(&got, &want, 1e-4, 1e-4));
            assert!(!crate::stats::all_close(&got, &reference(&m, &[(&next[1..], h, 0)]), 1e-4, 1e-4));
        });
    }

    #[test]
    fn the_cache_must_fit_in_memory() {
        let m = Transformer::new(TransformerConfig { mtp_layers: 1, ..TransformerConfig::new(13, 16, 2, 2, 1, 512) }).unwrap();
        let err = MtpDrafter::new(&m, 1 << 40, DType::F32).err().expect("a cache larger than memory");
        assert!(err.to_string().contains("prediction head"), "{err}");
    }
}
