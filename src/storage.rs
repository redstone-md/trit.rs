//! Byte storage that is either owned or borrowed from a memory-mapped file.

use std::ops::{Deref, Range};
use std::sync::Arc;

use memmap2::Mmap;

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
