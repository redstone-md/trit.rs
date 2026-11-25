//! Memory-mapped token streams (`u32` little-endian files).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use super::Dataset;
use crate::{Result, TritError};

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
        let file = File::open(path.as_ref())?;
        // SAFETY: the file is opened read-only and not expected to change while mapped.
        let map = unsafe { Mmap::map(&file)? };
        if map.len() % 4 != 0 {
            return Err(TritError::format(format!("{}: token file size is not a multiple of 4", path.as_ref().display())));
        }
        let count = map.len() / 4;
        Ok(Self { source: Source::Mapped(Arc::new(map)), offset: 0, count, seq_len, stride: seq_len })
    }

    pub fn from_tokens(tokens: Vec<u32>, seq_len: usize) -> Self {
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
            Source::Mapped(m) => u32::from_le_bytes([m[4 * i], m[4 * i + 1], m[4 * i + 2], m[4 * i + 3]]),
        }
    }

    /// Largest token id (scans the stream).
    pub fn max_token(&self) -> Option<u32> {
        (0..self.count).map(|i| self.token(i)).max()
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
    let mut w = BufWriter::new(File::create(path)?);
    for t in tokens {
        w.write_all(&t.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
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
        let dir = std::env::temp_dir().join(format!("trit-tokens-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.bin");
        write_token_file(&path, &[7, 8, 9, 70000]).unwrap();
        let ds = TokenDataset::open(&path, 2).unwrap();
        assert_eq!(ds.get(0), vec![7, 8, 9]);
        assert_eq!(ds.max_token(), Some(70000));
        std::fs::remove_dir_all(dir).ok();
    }
}
