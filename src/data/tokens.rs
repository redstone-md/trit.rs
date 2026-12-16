//! Memory-mapped token streams (`u32` little-endian files).

use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use super::Dataset;
use crate::storage::{write_atomic, MappedFile};
use crate::{bail, Result};

/// Bytes per stored token id.
const TOKEN_BYTES: usize = std::mem::size_of::<u32>();

#[derive(Clone)]
enum Source {
    Mapped(Arc<Mmap>),
    Owned(Arc<Vec<u32>>),
}

/// Sliding `seq_len + 1` windows over a token stream.
#[derive(Clone)]
pub struct TokenDataset {
    source: Source,
    offset: usize,
    count: usize,
    seq_len: usize,
    stride: usize,
}

impl TokenDataset {
    /// Memory-map a token file produced by [`write_token_file`].
    pub fn open(path: impl AsRef<Path>, seq_len: usize) -> Result<Self> {
        if seq_len == 0 {
            bail!(Config, "sequence length must be at least 1");
        }
        let file = MappedFile::open(path)?;
        if !file.len().is_multiple_of(TOKEN_BYTES) {
            return Err(file.error(format!("token file size is not a multiple of {TOKEN_BYTES}")));
        }
        let count = file.len() / TOKEN_BYTES;
        Ok(Self { source: Source::Mapped(file.map().clone()), offset: 0, count, seq_len, stride: seq_len })
    }

    pub fn from_tokens(tokens: Vec<u32>, seq_len: usize) -> Self {
        assert!(seq_len > 0, "sequence length must be positive");
        let count = tokens.len();
        Self { source: Source::Owned(Arc::new(tokens)), offset: 0, count, seq_len, stride: seq_len }
    }

    /// Distance between consecutive windows (defaults to `seq_len`).
    pub fn with_stride(mut self, stride: usize) -> Self {
        assert!(stride > 0, "stride must be positive");
        self.stride = stride;
        self
    }

    /// Split into a training head and a validation tail.
    pub fn split(&self, val_fraction: f32) -> (Self, Self) {
        let val = ((self.count as f32) * val_fraction.clamp(0.0, 1.0)) as usize;
        let train = self.count - val;
        let mut a = self.clone();
        a.count = train;
        let mut b = self.clone();
        b.offset = self.offset + train;
        b.count = val;
        (a, b)
    }

    pub fn num_tokens(&self) -> usize {
        self.count
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[inline]
    pub fn token(&self, i: usize) -> u32 {
        let i = self.offset + i;
        match &self.source {
            Source::Owned(v) => v[i],
            Source::Mapped(m) => u32::from_le_bytes(m[TOKEN_BYTES * i..TOKEN_BYTES * (i + 1)].try_into().expect("4 bytes")),
        }
    }

    /// Largest token id (scans the stream).
    pub fn max_token(&self) -> Option<u32> {
        (0..self.count).map(|i| self.token(i)).max()
    }

    /// Fails when a token id is outside a vocabulary of `vocab_size` entries
    /// (scans the stream).
    pub fn check_vocab(&self, vocab_size: usize) -> Result<()> {
        match self.max_token() {
            Some(max) if max as usize >= vocab_size => bail!(
                Config,
                "data contains token {max} but the vocabulary has {vocab_size} entries (was it tokenized with another tokenizer?)"
            ),
            _ => Ok(()),
        }
    }
}

impl Dataset for TokenDataset {
    type Item = Vec<u32>;

    fn len(&self) -> usize {
        if self.count <= self.seq_len {
            0
        } else {
            (self.count - self.seq_len - 1) / self.stride + 1
        }
    }

    fn get(&self, index: usize) -> Vec<u32> {
        let start = index * self.stride;
        (start..start + self.seq_len + 1).map(|i| self.token(i)).collect()
    }
}

/// Write tokens as a little-endian `u32` stream.
pub fn write_token_file(path: impl AsRef<Path>, tokens: &[u32]) -> Result<()> {
    write_atomic(path, |w| {
        for t in tokens {
            w.write_all(&t.to_le_bytes())?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_and_split() {
        let ds = TokenDataset::from_tokens((0..11).collect(), 4);
        assert_eq!(ds.len(), 2);
        assert_eq!(ds.get(1), vec![4, 5, 6, 7, 8]);
        let ds = ds.with_stride(2);
        assert_eq!(ds.len(), 4);
        let (train, val) = TokenDataset::from_tokens((0..100).collect(), 4).split(0.1);
        assert_eq!((train.num_tokens(), val.num_tokens()), (90, 10));
        assert_eq!(val.token(0), 90);
    }

    #[test]
    fn file_roundtrip() {
        let dir = crate::testing::TempDir::new("tokens");
        let path = dir.file("t.bin");
        write_token_file(&path, &[7, 8, 9, 70000]).unwrap();
        let ds = TokenDataset::open(&path, 2).unwrap();
        assert_eq!(ds.get(0), vec![7, 8, 9]);
        assert_eq!(ds.max_token(), Some(70000));
        ds.check_vocab(70001).unwrap();
        let err = ds.check_vocab(70000).unwrap_err().to_string();
        assert!(err.contains("data contains token 70000 but the vocabulary has 70000 entries"), "{err}");
    }
}
