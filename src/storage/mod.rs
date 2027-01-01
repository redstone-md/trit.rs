//! Byte storage (owned or memory-mapped) and shared file helpers.

mod resident;

use std::fmt::Display;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::ops::{Deref, Range};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;
use rayon::prelude::*;

use resident::{Block, DirectFile, Loading};

use crate::memory::MemoryBudget;
use crate::{bail, Result, TritError};

/// A read-only `mmap` of a file.
pub struct Mapping {
    map: Mmap,
    /// The file, with those opened together with it, was larger than the
    /// memory available when it was opened, so its bytes will be read from
    /// the disk again and again.
    outgrows_memory: bool,
    /// The same file for reads past the page cache, if it outgrows memory.
    direct: Option<DirectFile>,
}

impl Mapping {
    /// Have the operating system start to read `range`, without waiting.
    #[cfg(unix)]
    fn read_ahead(&self, range: Range<usize>) {
        for start in range.clone().step_by(READ_AHEAD) {
            // Only a hint: what it fails for is read when it is used.
            if self.map.advise_range(memmap2::Advice::WillNeed, start, READ_AHEAD.min(range.end - start)).is_err() {
                return;
            }
        }
    }

    #[cfg(not(unix))]
    fn read_ahead(&self, _: Range<usize>) {}
}

impl Deref for Mapping {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.map
    }
}

/// Bytes asked for at once by [`ByteStorage::read_ahead`]: Linux cuts longer
/// requests short at the read-ahead size of the device, 128 KiB by default.
#[cfg(unix)]
const READ_AHEAD: usize = 128 << 10;

/// Bytes copied at once by [`ByteStorage::into_memory`].
const COPY_CHUNK: usize = 1 << 20;

/// Immutable bytes, either heap-owned or a zero-copy window into an `mmap`.
#[derive(Clone)]
pub enum ByteStorage {
    Owned(Arc<Vec<u8>>),
    Mapped {
        map: Arc<Mapping>,
        range: Range<usize>,
    },
    /// A copy in memory of a window into a larger file.
    Resident(Arc<Block>),
}

impl ByteStorage {
    pub fn owned(bytes: Vec<u8>) -> Self {
        Self::Owned(Arc::new(bytes))
    }

    pub fn mapped(map: Arc<Mapping>, range: Range<usize>) -> Self {
        Self::Mapped { map, range }
    }

    pub fn is_mapped(&self) -> bool {
        matches!(self, Self::Mapped { .. })
    }

    /// Whether these are bytes of a file larger than the available memory,
    /// for which [`ByteStorage::read_ahead`] pays off.
    pub fn outgrows_memory(&self) -> bool {
        matches!(self, Self::Mapped { map, .. } if map.outgrows_memory)
    }

    /// Start to load what will be used soon of files that do not fit in
    /// memory, the first of `wanted` first. All are parts of one model.
    /// The copies in the most demand are kept for later loads.
    pub fn load<'a>(wanted: &[&'a Self]) -> Vec<Load<'a>> {
        Self::start(wanted, true)
    }

    /// Whether it pays to [foresee](Self::foresee) the use of such bytes:
    /// they are of a file that does not fit in memory, and often read.
    pub fn is_worth_foreseeing(&self) -> bool {
        matches!(self, Self::Mapped { map, .. } if map.outgrows_memory && map.direct.as_ref().is_none_or(DirectFile::is_often_read))
    }

    /// Start to read what will probably be [loaded](Self::load) next, and
    /// need not wait for it then.
    pub fn foresee(wanted: &[&Self]) {
        Self::start(wanted, false);
    }

    fn start<'a>(wanted: &[&'a Self], used: bool) -> Vec<Load<'a>> {
        let direct = |storage: &'a Self| match storage {
            Self::Mapped { map, range } => map.direct.as_ref().map(|file| (file, range.clone())),
            _ => None,
        };
        let places: Vec<_> = wanted.iter().map(|w| direct(w)).collect();
        // Only with some to read: waking rayon's threads for nothing took a
        // tenth of the time of a token, twice per layer.
        let mapped: Vec<_> = wanted.iter().zip(&places).filter(|(_, place)| place.is_none()).map(|(w, _)| w).collect();
        if !mapped.is_empty() {
            mapped.par_iter().for_each(|w| w.read_ahead());
        }
        let mut loading = DirectFile::load(&places.iter().flatten().cloned().collect::<Vec<_>>(), used).into_iter();
        let mut next = |place: &Option<_>| place.as_ref().and_then(|_| loading.next());
        wanted.iter().zip(&places).map(|(source, place)| Load { source, loading: next(place) }).collect()
    }

    /// The bytes in memory of their own if their file does not fit there:
    /// those used all the time must not be read again and again.
    pub fn into_memory(self) -> Self {
        if !self.outgrows_memory() {
            return self;
        }
        self.read_ahead();
        let mut bytes = vec![0; self.len()];
        bytes.par_chunks_mut(COPY_CHUNK).zip(self.par_chunks(COPY_CHUNK)).for_each(|(to, from)| to.copy_from_slice(from));
        Self::owned(bytes)
    }

    /// Have the operating system start to read the bytes `part` of a file,
    /// whether or not it fits in memory.
    pub fn advise(&self, part: Range<usize>) {
        if let Self::Mapped { map, range } = self {
            map.read_ahead(range.start + part.start..range.start + part.end);
        }
    }

    /// Have the operating system start to read bytes that will be used soon,
    /// if their file does not fit in memory. An SSD delivers many large
    /// reads at once much faster than the page faults of a few threads, each
    /// of which waits for a little.
    pub fn read_ahead(&self) {
        if let Self::Mapped { map, range } = self {
            if map.outgrows_memory {
                map.read_ahead(range.clone());
            }
        }
    }
}

/// Bytes on their way into memory (see [`ByteStorage::load`]).
pub struct Load<'a> {
    source: &'a ByteStorage,
    loading: Option<Loading>,
}

impl<'a> Load<'a> {
    /// Bytes that are used where they are.
    pub fn in_place(source: &'a ByteStorage) -> Self {
        Self { source, loading: None }
    }

    /// Whether [`Self::wait`] returns at once.
    pub fn is_done(&self) -> bool {
        self.loading.as_ref().is_none_or(Loading::is_done)
    }

    /// The bytes, once they are there. What cannot be read past the page
    /// cache is left to it.
    pub fn wait(self) -> ByteStorage {
        self.loading.and_then(Loading::wait).map_or_else(|| self.source.clone(), ByteStorage::Resident)
    }
}

impl Deref for ByteStorage {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v,
            Self::Mapped { map, range } => &map[range.clone()],
            Self::Resident(block) => block,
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
    map: Arc<Mapping>,
    path: PathBuf,
}

impl MappedFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Ok(Self::open_all(&[path])?.remove(0))
    }

    /// Open files that are used together, as the parts of one model.
    pub fn open_all(paths: &[impl AsRef<Path>]) -> Result<Vec<Self>> {
        let map = |path: &Path| {
            let at = |e| TritError::io_at(path, e);
            let file = File::open(path).map_err(at)?;
            // SAFETY: the mapping is read-only and files are not modified while open.
            unsafe { Mmap::map(&file) }.map_err(at)
        };
        let maps = paths.iter().map(|path| map(path.as_ref())).collect::<Result<Vec<_>>>()?;
        let outgrows_memory = maps.iter().map(|map| map.len() as u64).sum::<u64>() > MemoryBudget::detect().available;
        let mut direct = outgrows_memory.then(|| DirectFile::open_all(paths)).flatten().unwrap_or_default().into_iter();
        let file = |(map, path): (Mmap, &_)| {
            let map = Arc::new(Mapping { map, outgrows_memory, direct: direct.next() });
            Self { map, path: AsRef::<Path>::as_ref(path).to_path_buf() }
        };
        Ok(maps.into_iter().zip(paths).map(file).collect())
    }

    pub fn map(&self) -> &Arc<Mapping> {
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
    let tmp = temp_sibling(path)?;
    let at = |e| TritError::io_at(path, e);
    let result = (|| -> Result<()> {
        let mut w = BufWriter::new(File::create(&tmp).map_err(at)?);
        write(&mut w).map_err(|e| match e {
            TritError::Io(e) => at(e),
            e => e,
        })?;
        w.flush().map_err(at)?;
        drop(w);
        std::fs::rename(&tmp, path).map_err(at)?;
        Ok(())
    })();
    if result.is_err() {
        std::fs::remove_file(&tmp).ok();
    }
    result
}

/// Read a whole file; errors name it.
pub fn read_file(path: impl AsRef<Path>) -> Result<Vec<u8>> {
    let path = path.as_ref();
    std::fs::read(path).map_err(|e| TritError::io_at(path, e))
}

/// Read a UTF-8 text file; errors name it.
pub fn read_text(path: impl AsRef<Path>) -> Result<String> {
    let path = path.as_ref();
    std::fs::read_to_string(path).map_err(|e| TritError::io_at(path, e))
}

/// Parse a JSON file; errors name it.
pub fn read_json<T: serde::de::DeserializeOwned>(path: impl AsRef<Path>) -> Result<T> {
    let path = path.as_ref();
    serde_json::from_str(&read_text(path)?).map_err(|e| TritError::from(e).at(path))
}

/// Write `value` as pretty-printed JSON through [`write_atomic`]; errors name `path`.
pub fn write_json<T: serde::Serialize + ?Sized>(path: impl AsRef<Path>, value: &T) -> Result<()> {
    let path = path.as_ref();
    // `write_atomic` names the path of I/O errors itself.
    write_atomic(path, |w| serde_json::to_writer_pretty(w, value).map_err(|e| TritError::from(e).at(path)))
}

/// Check, before a long computation whose result goes to `path`, that
/// [`write_atomic`] will be able to write it there: `path` is not a
/// directory and a file can be created beside it (one is created and
/// removed). Errors name `path`.
pub fn check_writable(path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    if path.is_dir() {
        bail!(Config, "cannot write {}: it is a directory", path.display());
    }
    let tmp = temp_sibling(path)?;
    File::create(&tmp).and_then(|_| std::fs::remove_file(&tmp)).map_err(|e| TritError::io_at(path, e))
}

/// The sibling of `path` that [`write_atomic`] writes before renaming it.
fn temp_sibling(path: &Path) -> Result<PathBuf> {
    let mut name = path.file_name().ok_or_else(|| TritError::config(format!("{} is not a file path", path.display())))?.to_os_string();
    name.push(format!(".{}.tmp", std::process::id()));
    Ok(path.with_file_name(name))
}

const CRC_POLY: u32 = 0xEDB8_8320;

const fn crc_tables() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { CRC_POLY ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut s = 1;
    while s < 8 {
        let mut i = 0;
        while i < 256 {
            t[s][i] = (t[s - 1][i] >> 8) ^ t[0][(t[s - 1][i] & 0xFF) as usize];
            i += 1;
        }
        s += 1;
    }
    t
}

static CRC_TABLES: [[u32; 256]; 8] = crc_tables();

/// 64-bit FNV-1a: a hash that, unlike [`std::hash::DefaultHasher`], stays
/// the same across Rust releases, for keys of files written to disk.
pub struct Fnv64(u64);

impl Default for Fnv64 {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl std::hash::Hasher for Fnv64 {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

/// CRC-32 (IEEE 802.3), slicing-by-8.
pub fn crc32(data: &[u8]) -> u32 {
    let t = &CRC_TABLES;
    let mut crc = !0u32;
    let (chunks, rest) = data.as_chunks::<8>();
    for &[b0, b1, b2, b3, b4, b5, b6, b7] in chunks {
        let lo = crc ^ u32::from_le_bytes([b0, b1, b2, b3]);
        crc = t[7][(lo & 0xFF) as usize]
            ^ t[6][((lo >> 8) & 0xFF) as usize]
            ^ t[5][((lo >> 16) & 0xFF) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][b4 as usize]
            ^ t[2][b5 as usize]
            ^ t[1][b6 as usize]
            ^ t[0][b7 as usize];
    }
    for &b in rest {
        crc = t[0][((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_known_values() {
        assert_eq!(crc32(b""), 0);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        let long: Vec<u8> = (0..1000u32).map(|i| (i * 31) as u8).collect();
        let bytewise = long.iter().fold(!0u32, |c, &b| CRC_TABLES[0][((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8));
        assert_eq!(crc32(&long), !bytewise);
    }

    #[test]
    fn files_larger_than_the_memory_are_read_ahead() {
        let dir = crate::testing::TempDir::new("storage-ahead");
        let bytes: Vec<u8> = (0..300_000u32).map(|i| i as u8).collect();
        std::fs::write(dir.file("w.bin"), &bytes).unwrap();
        for (available, outgrows) in [(bytes.len() as u64 - 1, true), (bytes.len() as u64, false)] {
            // SAFETY: nothing changes the file.
            let map = unsafe { Mmap::map(&File::open(dir.file("w.bin")).unwrap()).unwrap() };
            // Neither end of the range is that of a page or of a request.
            let s =
                ByteStorage::mapped(Arc::new(Mapping { outgrows_memory: map.len() as u64 > available, map, direct: None }), 5000..299_999);
            s.read_ahead();
            assert_eq!((s.outgrows_memory(), &s[..]), (outgrows, &bytes[5000..299_999]));
            let s = s.into_memory();
            assert_eq!((s.is_mapped(), &s[..]), (!outgrows, &bytes[5000..299_999]));
        }
        assert!(!ByteStorage::owned(bytes).outgrows_memory());
    }

    #[test]
    fn loaded_bytes_equal_those_of_the_file() {
        let dir = crate::testing::TempDir::new("storage-load");
        let path = dir.file("model.bin");
        let bytes: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let direct = |on: bool| on.then(|| DirectFile::open_all(&[&path])).flatten().map(|mut files| files.remove(0));
        // Past the page cache, where the system can, and through it.
        for direct in [direct(true), direct(false)] {
            // SAFETY: the file is not modified while mapped.
            let map = unsafe { Mmap::map(&File::open(&path).unwrap()).unwrap() };
            let resident = direct.is_some();
            let map = Arc::new(Mapping { map, outgrows_memory: true, direct });
            let parts = [5000..60_001, 60_001..100_000].map(|range| ByteStorage::mapped(map.clone(), range));
            let loads = ByteStorage::load(&parts.iter().collect::<Vec<_>>());
            while !loads[1].is_done() {
                std::thread::yield_now();
            }
            let loaded: Vec<ByteStorage> = loads.into_iter().map(Load::wait).collect();
            assert!(loaded.iter().all(|part| matches!(part, ByteStorage::Resident(_)) == resident));
            assert_eq!(loaded.iter().map(|part| &part[..]).collect::<Vec<_>>(), [&bytes[5000..60_001], &bytes[60_001..]]);
        }
    }

    #[test]
    fn writability_is_checked_without_leaving_files_behind() {
        let dir = crate::testing::TempDir::new("storage-writable");
        check_writable(dir.file("out.json")).unwrap();
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        // An existing file stays as it is.
        std::fs::write(dir.file("old.bin"), b"kept").unwrap();
        check_writable(dir.file("old.bin")).unwrap();
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
        assert_eq!(std::fs::read(dir.file("old.bin")).unwrap(), b"kept");
        let missing = dir.file("no-such-dir").join("out.json");
        let err = check_writable(&missing).unwrap_err().to_string();
        assert!(err.contains(&format!("{}: ", missing.display())), "{err}");
        let err = check_writable(dir.path()).unwrap_err().to_string();
        assert!(err.contains("is a directory"), "{err}");
        assert!(check_writable("").is_err());
    }
}
