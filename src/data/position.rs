//! Where a [`DataLoader`] stands in its stream of epochs, so that an
//! interrupted training run continues with the batches it has not seen yet.

use serde::{Deserialize, Serialize};

use super::{DataLoader, Dataset};
use crate::{bail, Result};

/// Position of a [`DataLoader`], saved with training checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataPosition {
    /// Shuffle seed (`None`: samples in dataset order).
    pub seed: Option<u64>,
    /// Samples per epoch, which identifies the data the position refers to.
    pub samples: usize,
    /// Batch size of the run that saved the position (a resumed run may differ).
    pub batch_size: usize,
    /// Epoch, counted from 0.
    pub epoch: usize,
    /// Samples already taken from the current epoch.
    pub cursor: usize,
}

impl<D: Dataset> DataLoader<D> {
    /// The current position (see [`Self::seek`]).
    pub fn position(&self) -> DataPosition {
        DataPosition {
            seed: self.shuffle.then_some(self.seed),
            samples: self.order.len(),
            batch_size: self.batch_size,
            epoch: self.epoch,
            cursor: self.cursor,
        }
    }

    /// Continue from `pos`, the position of a loader over the same samples
    /// with the same shuffle seed: the next batches are the ones that loader
    /// would have produced (with this loader's batch size).
    pub fn seek(&mut self, pos: &DataPosition) -> Result<()> {
        let samples = self.order.len();
        if pos.samples != samples {
            bail!(Config, "the saved data position is for {} samples per epoch, but the data has {samples}", pos.samples);
        }
        let seed = self.shuffle.then_some(self.seed);
        if pos.seed != seed {
            bail!(Config, "the saved data position is for data {}, but the data is {}", order(pos.seed), order(seed));
        }
        if pos.cursor > samples {
            bail!(Config, "the saved data position {} is past the end of its epoch ({samples} samples)", pos.cursor);
        }
        // The order of an epoch depends on the seed and the epoch alone, so
        // that a position in any epoch is reached at once.
        self.epoch = pos.epoch;
        self.reshuffle();
        self.cursor = pos.cursor;
        Ok(())
    }
}

/// How samples are ordered with a shuffle seed.
fn order(seed: Option<u64>) -> String {
    match seed {
        Some(seed) => format!("shuffled with seed {seed}"),
        None => "in dataset order".into(),
    }
}

#[cfg(test)]
mod tests {
    use crate::data::{Batch, DataLoader, DataPosition, TokenDataset};

    fn loader(seed: Option<u64>, batch: usize) -> DataLoader<TokenDataset> {
        let dl = DataLoader::new(TokenDataset::from_tokens((0..200).collect(), 4), batch);
        match seed {
            Some(s) => dl.shuffle(s),
            None => dl,
        }
    }

    fn next_ids(dl: &mut DataLoader<TokenDataset>, n: usize) -> Vec<Vec<u32>> {
        (0..n).map(|_| dl.next_batch::<Batch>().unwrap().inputs.ids).collect()
    }

    #[test]
    fn seek_continues_the_stream_across_epochs() {
        for seed in [Some(7), None] {
            // 49 windows in batches of 4: 12 batches per epoch, so 30 batches
            // end in the third epoch.
            let mut original = loader(seed, 4);
            next_ids(&mut original, 30);
            let pos = original.position();
            assert_eq!((pos.epoch, pos.cursor, pos.samples), (2, 24, 49));
            let expected = next_ids(&mut original, 20);

            let mut resumed = loader(seed, 4);
            resumed.seek(&pos).unwrap();
            assert_eq!(resumed.position(), pos);
            assert_eq!(next_ids(&mut resumed, 20), expected);
        }
    }

    /// The order of an epoch is found from the seed and the epoch alone: a
    /// position in epoch 10^15, as a crafted checkpoint may claim, is
    /// reached at once (seeking replayed the shuffles of every epoch before
    /// it, which never ended), and one in a near epoch as stepping through
    /// the epochs before it reaches it.
    #[test]
    fn seek_takes_no_longer_in_later_epochs() {
        let mut far = loader(Some(7), 4);
        let pos = DataPosition { epoch: 1_000_000_000_000_000, cursor: 8, ..far.position() };
        let start = std::time::Instant::now();
        far.seek(&pos).unwrap();
        assert!(start.elapsed() < std::time::Duration::from_secs(1), "{:?}", start.elapsed());
        assert_eq!(far.position(), pos);
        assert_eq!(next_ids(&mut far, 2).len(), 2);

        // 12 batches per epoch: 62 batches end two into the sixth epoch.
        let mut stepped = loader(Some(7), 4);
        let first = next_ids(&mut stepped, 62);
        let pos = stepped.position();
        assert_eq!((pos.epoch, pos.cursor), (5, 8));
        let mut sought = loader(Some(7), 4);
        sought.seek(&pos).unwrap();
        assert_eq!(next_ids(&mut sought, 30), next_ids(&mut stepped, 30));
        // Every epoch has an order of its own.
        assert_ne!(first[..12], first[12..24]);
    }

    #[test]
    fn seek_rejects_other_data() {
        let pos = loader(Some(7), 4).position();
        let err = loader(Some(8), 4).seek(&pos).unwrap_err().to_string();
        assert!(err.ends_with("for data shuffled with seed 7, but the data is shuffled with seed 8"), "{err}");
        let err = loader(None, 4).seek(&pos).unwrap_err().to_string();
        assert!(err.ends_with("but the data is in dataset order"), "{err}");
        let mut longer = DataLoader::new(TokenDataset::from_tokens((0..400).collect(), 4), 4).shuffle(7);
        assert!(longer.seek(&pos).unwrap_err().to_string().contains("samples"));
        // Another batch size reads the same samples in other groupings.
        let mut wide = loader(Some(7), 8);
        wide.seek(&pos).unwrap();
        assert_eq!(wide.position().batch_size, 8);
    }
}
