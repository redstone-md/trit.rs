//! Training and validation batches of `trit train` and `trit finetune`.

use std::path::Path;

use super::train::DataArgs;
use trit::data::{DataLoader, Dataset, SftDataset, SftEncoder, TokenDataset};
use trit::models::TransformerConfig;
use trit::{bail, Result};

/// Training and validation batches of one kind of sample.
pub struct Loaders<D: Dataset> {
    pub train: DataLoader<D>,
    pub val: DataLoader<D>,
    /// Longest input sequence of a batch.
    pub seq: usize,
    /// What the data is, for the log.
    pub summary: String,
}

impl Loaders<TokenDataset> {
    /// Windows of `--seq-len` tokens of a token stream.
    pub fn tokens(path: &Path, data: &DataArgs, cfg: &TransformerConfig) -> Result<Self> {
        let seq_len = data.seq_len.min(cfg.max_seq_len);
        let dataset = TokenDataset::open(path, seq_len)?;
        dataset.check_vocab(cfg.vocab_size)?;
        let (train_ds, val_ds) = dataset.split(data.val_fraction);
        let train = DataLoader::new(train_ds, data.batch_size).shuffle(data.seed);
        let val = DataLoader::new(val_ds, data.batch_size);
        if train.is_empty() {
            bail!(Config, "not enough tokens for one batch of {}×{}", data.batch_size, seq_len + 1);
        }
        let summary = format!("{} train / {} val sequences of {} tokens", train.dataset().len(), val.dataset().len(), seq_len);
        Ok(Self { train, val, seq: seq_len, summary })
    }
}

impl Loaders<SftDataset> {
    /// The examples of a fine-tuning file that fit in `--seq-len` inputs;
    /// every example is used once per epoch.
    pub fn sft(path: &Path, data: &DataArgs, cfg: &TransformerConfig, encoder: Option<&SftEncoder<'_>>) -> Result<Self> {
        let max_len = data.seq_len.min(cfg.max_seq_len) + 1;
        let mut dataset = SftDataset::open(path, encoder)?;
        let skipped = dataset.retain_max_len(max_len);
        if skipped > 0 {
            println!("skipped {skipped} examples of more than {max_len} tokens (see --seq-len)");
        }
        dataset.check_vocab(cfg.vocab_size)?;
        let longest = dataset.max_len();
        let (train_ds, val_ds) = dataset.split(data.val_fraction);
        if train_ds.is_empty() {
            bail!(Config, "{} holds no example to train on", path.display());
        }
        let (learnt, total) = (train_ds.num_supervised(), train_ds.num_tokens());
        let summary = format!(
            "{} train / {} val examples of up to {longest} tokens ({learnt} of {total} training tokens learnt)",
            train_ds.len(),
            val_ds.len()
        );
        let train = DataLoader::new(train_ds, data.batch_size).shuffle(data.seed).drop_last(false);
        let val = DataLoader::new(val_ds, data.batch_size).drop_last(false);
        Ok(Self { train, val, seq: longest.saturating_sub(1), summary })
    }
}
