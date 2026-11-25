//! Byte storage (owned or memory-mapped) and shared file helpers.

use std::fmt::Display;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::ops::{Deref, Range};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;

use crate::{Result, TritError};

/// Immutable bytes, either heap-owned or a zero-copy window into an `mmap`.
#[derive(Clone)]
pub enum ByteStorage {
    Owned(Arc<Vec<u8>>),
    Mapped { map: Arc<Mmap>, range: Range<usize> },
}

impl ByteStorage {
    pub fn owned(bytes: Vec<u8>) -> Self {
        Self::Owned(Arc::new(bytes))
    }

    pub fn mapped(map: Arc<Mmap>, range: Range<usize>) -> Self {
        Self::Mapped { map, range }
    }

    pub fn is_mapped(&self) -> bool {
        matches!(self, Self::Mapped { .. })
    }
}

impl Deref for ByteStorage {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v,
            Self::Mapped { map, range } => &map[range.clone()],
        }
    }
}

impl std::fmt::Debug for ByteStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = if self.is_mapped() { "mapped" } else { "owned" };
        write!(f, "ByteStorage({kind}, {} bytes)", self.len())
    }
}

/// A read-only memory-mapped file whose errors name the file.
pub struct MappedFile {
    map: Arc<Mmap>,
    path: PathBuf,
}

impl MappedFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        // SAFETY: the mapping is read-only and files are not modified while open.
        let map = unsafe { Mmap::map(&file)? };
        Ok(Self { map: Arc::new(map), path })
    }

    pub fn map(&self) -> &Arc<Mmap> {
        &self.map
    }

    pub fn bytes(&self) -> &[u8] {
        &self.map
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Format error prefixed with the file path.
    pub fn error(&self, msg: impl Display) -> TritError {
        TritError::format_at(&self.path, msg)
    }

    /// `[start, end)` of a block whose `u64` little-endian length is stored at `len_at`.
    pub fn length_prefixed(&self, len_at: usize) -> Result<Range<usize>> {
        let start = len_at + 8;
        let raw = self.map.get(len_at..start).ok_or_else(|| self.error("file too small"))?;
        let len = u64::from_le_bytes(raw.try_into().expect("8 bytes")) as usize;
        let end = start.checked_add(len).filter(|&e| e <= self.len()).ok_or_else(|| self.error("header exceeds file"))?;
        Ok(start..end)
    }

    /// Zero-copy storage of a byte range.
    pub fn storage(&self, range: Range<usize>) -> ByteStorage {
        ByteStorage::mapped(self.map.clone(), range)
    }
}

/// Write a file through a temporary sibling and rename it into place, so a
/// crash never leaves a truncated file behind.
pub fn write_atomic(path: impl AsRef<Path>, write: impl FnOnce(&mut BufWriter<File>) -> Result<()>) -> Result<()> {
    let path = path.as_ref();
    let mut name = path.file_name().ok_or_else(|| TritError::config(format!("{} is not a file path", path.display())))?.to_os_string();
    name.push(format!(".{}.tmp", std::process::id()));
    let tmp = path.with_file_name(name);
    let result = (|| -> Result<()> {
        let mut w = BufWriter::new(File::create(&tmp)?);
        write(&mut w)?;
        w.flush()?;
        drop(w);
        std::fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        std::fs::remove_file(&tmp).ok();
    }
    result
}
