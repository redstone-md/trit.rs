//! Datasets and batching (`torch.utils.data` analogue).

mod example;
mod position;
mod sft;
mod tokens;

pub use example::{Example, IGNORE_TARGET, PAD_INPUT};
pub use position::DataPosition;
pub use sft::{SftDataset, SftEncoder, SftRecord};
pub use tokens::{write_token_file, TokenDataset};

use std::ops::Range;

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

use crate::inference::derive_seed;

/// Fails when `max`, the largest token id of some data, is outside a
/// vocabulary of `vocab_size` entries.
fn check_vocab(max: Option<u32>, vocab_size: usize) -> crate::Result<()> {
    match max {
        Some(max) if max as usize >= vocab_size => crate::bail!(
            Config,
            "data contains token {max} but the vocabulary has {vocab_size} entries (was it tokenized with another tokenizer?)"
        ),
        _ => Ok(()),
    }
}

/// A `[batch, seq]` block of token ids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tokens {
    pub ids: Vec<u32>,
    pub batch: usize,
    pub seq: usize,
}

impl Tokens {
    pub fn new(ids: Vec<u32>, batch: usize, seq: usize) -> Self {
        assert_eq!(ids.len(), batch * seq, "token block is not [batch, seq]");
        Self { ids, batch, seq }
    }

    /// A single sequence (`batch = 1`).
    pub fn single(ids: &[u32]) -> Self {
        Self::new(ids.to_vec(), 1, ids.len())
    }

    pub fn dims(&self) -> [usize; 2] {
        [self.batch, self.seq]
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The positions `span` of every sequence (`[batch, span.len()]`).
    pub fn columns(&self, span: Range<usize>) -> Tokens {
        assert!(span.start <= span.end && span.end <= self.seq, "columns {span:?} out of range for {} positions", self.seq);
        if span.len() == self.seq {
            return self.clone();
        }
        let ids = self.ids.chunks(self.seq).flat_map(|row| &row[span.clone()]).copied().collect();
        Tokens::new(ids, self.batch, span.len())
    }
}

/// Language-modelling sample: inputs and next-token targets of equal shape.
/// Targets that do not count towards the loss (prompts of fine-tuning
/// examples, padding) are [`IGNORE_TARGET`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Batch {
    pub inputs: Tokens,
    pub targets: Tokens,
}

impl Batch {
    /// Stack `seq + 1`-token windows into a batch of shifted pairs.
    pub fn from_windows(windows: &[Vec<u32>]) -> Self {
        let seq = windows.first().map_or(0, |w| w.len().saturating_sub(1));
        let mut inputs = Vec::with_capacity(windows.len() * seq);
        let mut targets = Vec::with_capacity(windows.len() * seq);
        for w in windows {
            assert_eq!(w.len(), seq + 1, "all windows must have the same length");
            inputs.extend_from_slice(&w[..seq]);
            targets.extend_from_slice(&w[1..]);
        }
        let b = windows.len();
        Self { inputs: Tokens::new(inputs, b, seq), targets: Tokens::new(targets, b, seq) }
    }

    /// Stack fine-tuning examples into a batch of shifted pairs whose
    /// prompt targets are [`IGNORE_TARGET`]. Shorter examples are padded on
    /// the right ([`PAD_INPUT`] inputs, ignored targets): causal attention
    /// keeps padding from changing the positions before it.
    pub fn from_examples(examples: &[Example]) -> Self {
        let seq = examples.iter().map(|e| e.ids.len().saturating_sub(1)).max().unwrap_or(0);
        let mut inputs = Vec::with_capacity(examples.len() * seq);
        let mut targets = Vec::with_capacity(examples.len() * seq);
        for e in examples {
            let row_end = inputs.len() + seq;
            inputs.extend_from_slice(e.inputs());
            inputs.resize(row_end, PAD_INPUT);
            targets.extend(e.targets());
            targets.resize(row_end, IGNORE_TARGET);
        }
        let b = examples.len();
        Self { inputs: Tokens::new(inputs, b, seq), targets: Tokens::new(targets, b, seq) }
    }

    /// Targets that count towards the loss (all but [`IGNORE_TARGET`]).
    pub fn num_tokens(&self) -> usize {
        self.targets.ids.iter().filter(|&&t| t != IGNORE_TARGET).count()
    }

    /// Positions from the first to the last target that counts, over all
    /// sequences; `None` if no target counts. Logits are only needed there.
    pub fn supervised_span(&self) -> Option<Range<usize>> {
        let counted = |t: &u32| *t != IGNORE_TARGET;
        let seq = self.targets.seq;
        if seq == 0 {
            return None;
        }
        self.targets
            .ids
            .chunks(seq)
            .filter_map(|row| Some(row.iter().position(counted)?..row.iter().rposition(counted)? + 1))
            .reduce(|a, b| a.start.min(b.start)..a.end.max(b.end))
    }
}

/// Random-access collection of samples.
pub trait Dataset: Send + Sync {
    type Item;

    fn len(&self) -> usize;

    fn get(&self, index: usize) -> Self::Item;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Combine samples into a batch.
pub trait Collate<T> {
    type Output;

    fn collate(items: Vec<T>) -> Self::Output;
}

impl Collate<Vec<u32>> for Batch {
    type Output = Batch;

    fn collate(items: Vec<Vec<u32>>) -> Batch {
        Batch::from_windows(&items)
    }
}

impl Collate<Example> for Batch {
    type Output = Batch;

    fn collate(items: Vec<Example>) -> Batch {
        Batch::from_examples(&items)
    }
}

/// Iterates a dataset in (optionally shuffled) mini-batches, epoch after epoch.
pub struct DataLoader<D: Dataset> {
    dataset: D,
    batch_size: usize,
    shuffle: bool,
    drop_last: bool,
    seed: u64,
    order: Vec<usize>,
    cursor: usize,
    epoch: usize,
}

impl<D: Dataset> DataLoader<D> {
    pub fn new(dataset: D, batch_size: usize) -> Self {
        assert!(batch_size > 0, "batch size must be positive");
        let order = (0..dataset.len()).collect();
        Self { dataset, batch_size, shuffle: false, drop_last: true, seed: 0, order, cursor: 0, epoch: 0 }
    }

    /// Shuffle every epoch with a reproducible seed.
    pub fn shuffle(mut self, seed: u64) -> Self {
        self.shuffle = true;
        self.seed = seed;
        self.reshuffle();
        self
    }

    pub fn drop_last(mut self, drop_last: bool) -> Self {
        self.drop_last = drop_last;
        self
    }

    pub fn dataset(&self) -> &D {
        &self.dataset
    }

    pub fn epoch(&self) -> usize {
        self.epoch
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Batches per epoch.
    pub fn len(&self) -> usize {
        let n = self.dataset.len();
        if self.drop_last {
            n / self.batch_size
        } else {
            n.div_ceil(self.batch_size)
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Order the samples of the current epoch: with a shuffle, the dataset
    /// order shuffled by a seed of the epoch's own, [`derive_seed`]`(seed,
    /// epoch)` (`seed` itself for the first epoch), so that the order of
    /// any epoch is found without those of the epochs before it.
    fn reshuffle(&mut self) {
        if self.shuffle {
            self.order.iter_mut().enumerate().for_each(|(i, o)| *o = i);
            self.order.shuffle(&mut StdRng::seed_from_u64(derive_seed(self.seed, self.epoch)));
        }
    }

    /// Next batch of the current epoch, or `None` at the epoch boundary.
    pub fn next_in_epoch<B: Collate<D::Item>>(&mut self) -> Option<B::Output> {
        let remaining = self.order.len() - self.cursor;
        if remaining == 0 || (self.drop_last && remaining < self.batch_size) {
            return None;
        }
        let end = (self.cursor + self.batch_size).min(self.order.len());
        let items = self.order[self.cursor..end].iter().map(|&i| self.dataset.get(i)).collect();
        self.cursor = end;
        Some(B::collate(items))
    }

    /// Next batch, starting a new epoch transparently when needed.
    pub fn next_batch<B: Collate<D::Item>>(&mut self) -> Option<B::Output> {
        if let Some(b) = self.next_in_epoch::<B>() {
            return Some(b);
        }
        if self.is_empty() {
            return None;
        }
        // Wrapping: a resumed position may start the count anywhere.
        self.epoch = self.epoch.wrapping_add(1);
        self.cursor = 0;
        self.reshuffle();
        self.next_in_epoch::<B>()
    }

    /// Restart from the beginning of the dataset.
    pub fn reset(&mut self) {
        self.cursor = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Numbers(usize);

    impl Dataset for Numbers {
        type Item = Vec<u32>;

        fn len(&self) -> usize {
            self.0
        }

        fn get(&self, i: usize) -> Vec<u32> {
            vec![i as u32, i as u32 + 1]
        }
    }

    #[test]
    fn loader_epochs_and_shuffle() {
        let mut dl = DataLoader::new(Numbers(5), 2).shuffle(1);
        assert_eq!(dl.len(), 2);
        let mut seen = Vec::new();
        while let Some(b) = dl.next_in_epoch::<Batch>() {
            assert_eq!(b.inputs.dims(), [2, 1]);
            assert_eq!(b.targets.ids.iter().zip(&b.inputs.ids).filter(|(t, i)| **t != **i + 1).count(), 0);
            seen.extend(b.inputs.ids);
        }
        assert_eq!(seen.len(), 4);
        assert!(dl.next_batch::<Batch>().is_some());
        assert_eq!(dl.epoch(), 1);
    }

    #[test]
    fn keep_last_partial_batch() {
        let mut dl = DataLoader::new(Numbers(5), 2).drop_last(false);
        assert_eq!(dl.len(), 3);
        let sizes: Vec<usize> = std::iter::from_fn(|| dl.next_in_epoch::<Batch>()).map(|b| b.inputs.batch).collect();
        assert_eq!(sizes, vec![2, 2, 1]);
    }
}
