//! Datasets and batching (`torch.utils.data` analogue).

mod position;
mod tokens;

pub use position::DataPosition;
pub use tokens::{write_token_file, TokenDataset};

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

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
}

/// Language-modelling sample: inputs and next-token targets of equal shape.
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

    pub fn num_tokens(&self) -> usize {
        self.targets.len()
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

/// Iterates a dataset in (optionally shuffled) mini-batches, epoch after epoch.
pub struct DataLoader<D: Dataset> {
    dataset: D,
    batch_size: usize,
    shuffle: bool,
    drop_last: bool,
    seed: u64,
    rng: StdRng,
    order: Vec<usize>,
    cursor: usize,
    epoch: usize,
}

impl<D: Dataset> DataLoader<D> {
    pub fn new(dataset: D, batch_size: usize) -> Self {
        assert!(batch_size > 0, "batch size must be positive");
        let order = (0..dataset.len()).collect();
        Self { dataset, batch_size, shuffle: false, drop_last: true, seed: 0, rng: StdRng::seed_from_u64(0), order, cursor: 0, epoch: 0 }
    }

    /// Shuffle every epoch with a reproducible seed.
    pub fn shuffle(mut self, seed: u64) -> Self {
        self.shuffle = true;
        self.seed = seed;
        self.rng = StdRng::seed_from_u64(seed);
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

    fn reshuffle(&mut self) {
        if self.shuffle {
            self.order.shuffle(&mut self.rng);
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
        self.epoch += 1;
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
