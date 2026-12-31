//! Copies in memory of the parts of a model file that does not fit there.
//!
//! The page cache of the operating system serves such a file poorly: it is
//! filled 4 KiB at a time, and keeps what was read last rather than what is
//! read often. A [`ResidentCache`] reads whole matrices past it, many large
//! requests at a time on threads of its own, so that the threads that compute
//! never wait for more than the matrices they need next, and keeps those in
//! the most demand.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io;
use std::ops::{Deref, Range};
use std::path::Path;
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use crate::memory::MemoryBudget;

/// Alignment of direct reads: of their place in the file, length and memory.
const PAGE: usize = 4096;
/// Matrices read at once: an SSD is fastest with several large requests.
const READERS: usize = 8;
/// Memory left to the system, the other programs and the rest of this one.
const RESERVE: u64 = 2 << 30;
/// Loads after which a use counts half as much as a new one. There is one per
/// layer and token: a text keeps to its experts for some ten tokens.
const HALF_LIFE: f64 = 512.0;

#[derive(Clone)]
#[repr(C, align(4096))]
struct Page([u8; PAGE]);

/// Page-aligned bytes read from a file, of which `range` was asked for.
pub struct Block {
    pages: Vec<Page>,
    range: Range<usize>,
}

impl Deref for Block {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: a `Page` is `PAGE` initialised bytes without padding.
        let bytes = unsafe { std::slice::from_raw_parts(self.pages.as_ptr().cast::<u8>(), self.pages.len() * PAGE) };
        &bytes[self.range.clone()]
    }
}

/// The matrix at some place of some file.
type Key = (usize, usize);

/// How often a matrix is used, older uses counting less: the logarithm of
/// the uses at load 0 that would count as much. All demands fade alike, so
/// their order only changes with new uses.
#[derive(Clone, Copy, PartialEq)]
struct Demand(f64);

impl Demand {
    /// The demand after a use at load `now` of a matrix that had `before`.
    fn after_use(before: Option<Self>, now: u64) -> Self {
        let now = now as f64 / HALF_LIFE;
        Self((before.map_or(0.0, |d| (d.0 - now).exp2()) + 1.0).log2() + now)
    }
}

impl Eq for Demand {}

impl PartialOrd for Demand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Demand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

#[derive(Default)]
struct State {
    blocks: HashMap<Key, Arc<Block>>,
    /// The keys of `blocks`, those in the least demand first.
    order: BTreeSet<(Demand, Key)>,
    /// Demand of every matrix ever loaded, in memory or not.
    demand: HashMap<Key, Demand>,
    /// Bytes of `blocks`.
    bytes: usize,
    /// Loads so far.
    now: u64,
}

impl State {
    /// Count a load of the matrices `keys` and return those in memory.
    fn request(&mut self, keys: impl Iterator<Item = Key>) -> Vec<Option<Arc<Block>>> {
        self.now += 1;
        let now = self.now;
        keys.map(|key| {
            let before = self.demand.get(&key).copied();
            let demand = Demand::after_use(before, now);
            self.demand.insert(key, demand);
            let block = self.blocks.get(&key).cloned();
            if let (Some(_), Some(before)) = (&block, before) {
                self.order.remove(&(before, key));
                self.order.insert((demand, key));
            }
            block
        })
        .collect()
    }

    fn insert(&mut self, key: Key, block: Arc<Block>) {
        self.bytes += block.pages.len() * PAGE;
        self.order.insert((self.demand[&key], key));
        if let Some(old) = self.blocks.insert(key, block) {
            self.bytes -= old.pages.len() * PAGE;
        }
    }

    /// Drop the blocks in the least demand until `need` more bytes fit in
    /// `limit`, and return their memory for new ones.
    fn make_room(&mut self, need: usize, limit: usize) -> Vec<Vec<Page>> {
        let mut spare = Vec::new();
        while self.bytes + need > limit {
            let Some((_, key)) = self.order.pop_first() else { break };
            let block = self.blocks.remove(&key).expect("every key in order has a block");
            self.bytes -= block.pages.len() * PAGE;
            spare.extend(Arc::into_inner(block).map(|b| b.pages));
        }
        spare
    }
}

/// A file opened for reads past the page cache.
pub(super) struct DirectFile {
    file: Arc<File>,
    /// Which file of the cache's.
    id: usize,
    cache: Arc<ResidentCache>,
}

impl DirectFile {
    /// Files read through one cache, or none where the system or the file
    /// system has no such reads.
    pub(super) fn open_all(paths: &[impl AsRef<Path>]) -> Option<Vec<Self>> {
        let files = paths.iter().map(|path| open_direct(path.as_ref()).ok()).collect::<Option<Vec<_>>>()?;
        let cache = Arc::new(ResidentCache::new());
        Some(files.into_iter().enumerate().map(|(id, file)| Self { file: Arc::new(file), id, cache: cache.clone() }).collect())
    }
}

/// Blocks in memory and the demand for them, of all files of a model.
pub(super) struct ResidentCache {
    state: Mutex<State>,
    requests: Sender<Request>,
    /// Most bytes to hold, settled by the first load: by then the rest of
    /// the model is in memory.
    limit: OnceLock<usize>,
}

impl ResidentCache {
    /// An empty cache with its readers, which end when it is dropped.
    fn new() -> Self {
        let (requests, queue) = channel::<Request>();
        let queue = Arc::new(Mutex::new(queue));
        for _ in 0..READERS {
            let queue = queue.clone();
            std::thread::spawn(move || loop {
                let next = queue.lock().unwrap_or_else(PoisonError::into_inner).recv();
                match next {
                    Ok(request) => request.run(),
                    Err(_) => return,
                }
            });
        }
        Self { state: Mutex::default(), requests, limit: OnceLock::new() }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// One matrix to read, and where to send it.
struct Request {
    file: Arc<File>,
    /// Place of the pages in the file.
    start: usize,
    /// Memory for them, if there is some to reuse.
    pages: Vec<Page>,
    range: Range<usize>,
    done: Sender<io::Result<Block>>,
}

impl Request {
    fn run(mut self) {
        // Here, since new memory costs the thread that first writes to it.
        self.pages.resize(pages_of(&self.range), Page([0; PAGE]));
        let result = read_pages(&self.file, self.start, &mut self.pages, self.range.end);
        // Nobody waits for it any more if this fails.
        let _ = self.done.send(result.map(|()| Block { pages: self.pages, range: self.range }));
    }
}

/// A matrix that is in memory or being read.
pub(super) enum Loading<'a> {
    Ready(Arc<Block>),
    Reading { from: &'a DirectFile, key: Key, done: Receiver<io::Result<Block>> },
    Failed,
}

impl DirectFile {
    /// Start to load the ranges `wanted` of files that share a cache, the
    /// first ones first.
    pub(super) fn load<'a>(wanted: &[(&'a Self, Range<usize>)]) -> Vec<Loading<'a>> {
        let Some((first, _)) = wanted.first() else { return Vec::new() };
        let cache = &first.cache;
        let limit = *cache.limit.get_or_init(|| MemoryBudget::detect().available.saturating_sub(RESERVE) as usize);
        let mut state = cache.state();
        let held = state.request(wanted.iter().map(|(file, range)| (file.id, range.start)));
        let need = held.iter().zip(wanted).filter(|(held, _)| held.is_none()).map(|(_, (_, range))| pages_of(range) * PAGE).sum();
        let mut spare = state.make_room(need, limit);
        drop(state);
        let load = |(held, (file, range)): (Option<Arc<Block>>, &(&'a Self, Range<usize>))| match held {
            Some(block) => Loading::Ready(block),
            None => file.read(range, &mut spare),
        };
        held.into_iter().zip(wanted).map(load).collect()
    }

    /// Keep a block that was read for later loads.
    fn keep(&self, key: Key, block: Block) -> Arc<Block> {
        let block = Arc::new(block);
        self.cache.state().insert(key, block.clone());
        block
    }

    /// Have `range` read, into memory of `spare` if there is some of its size.
    fn read(&self, range: &Range<usize>, spare: &mut Vec<Vec<Page>>) -> Loading<'_> {
        let pages = pages_of(range);
        let pages = spare.iter().position(|p| p.len() == pages).map(|i| spare.swap_remove(i)).unwrap_or_default();
        let (done, receiver) = channel();
        let start = range.start / PAGE * PAGE;
        let request = Request { file: self.file.clone(), start, pages, range: range.start - start..range.end - start, done };
        // The readers only end with the cache.
        self.cache.requests.send(request).expect("the readers are waiting");
        Loading::Reading { from: self, key: (self.id, range.start), done: receiver }
    }
}

impl Loading<'_> {
    /// Whether [`Self::wait`] returns at once.
    pub(super) fn is_done(&mut self) -> bool {
        let Self::Reading { from, key, done } = self else { return true };
        let block = match done.try_recv() {
            Ok(result) => result.ok().map(|block| from.keep(*key, block)),
            Err(TryRecvError::Disconnected) => None,
            Err(TryRecvError::Empty) => return false,
        };
        *self = block.map_or(Self::Failed, Self::Ready);
        true
    }

    /// The matrix once it is in memory, or none if it could not be read.
    pub(super) fn wait(self) -> Option<Arc<Block>> {
        match self {
            Self::Ready(block) => Some(block),
            Self::Reading { from, key, done } => Some(from.keep(key, done.recv().ok()?.ok()?)),
            Self::Failed => None,
        }
    }
}

/// Pages for `range`, wherever in a page it starts: so matrices of one size
/// fit in each other's memory.
fn pages_of(range: &Range<usize>) -> usize {
    range.len().div_ceil(PAGE) + 1
}

/// Fill `pages` with the bytes of `file` from `start` on, at least `needed`
/// of them: the last page may extend beyond the end of the file.
#[cfg(target_os = "linux")]
fn read_pages(file: &File, start: usize, pages: &mut [Page], needed: usize) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    // SAFETY: a `Page` is `PAGE` bytes without padding, any of them valid.
    let bytes = unsafe { std::slice::from_raw_parts_mut(pages.as_mut_ptr().cast::<u8>(), pages.len() * PAGE) };
    let mut filled = 0;
    while filled < needed {
        match file.read_at(&mut bytes[filled..], (start + filled) as u64) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn read_pages(_: &File, _: usize, _: &mut [Page], _: usize) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

/// Open a file for reads past the page cache.
#[cfg(target_os = "linux")]
fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    // `O_DIRECT` of the C library, whose value differs between architectures.
    const DIRECT: i32 = if cfg!(any(target_arch = "aarch64", target_arch = "arm")) { 0o200_000 } else { 0o40_000 };
    let file = File::options().read(true).custom_flags(DIRECT).open(path)?;
    // Some file systems accept the flag and refuse the reads.
    read_pages(&file, 0, &mut [Page([0; PAGE])], 1)?;
    Ok(file)
}

#[cfg(not(target_os = "linux"))]
fn open_direct(_: &Path) -> io::Result<File> {
    Err(io::ErrorKind::Unsupported.into())
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::testing::TempDir;

    const MATRIX: usize = 3 * PAGE + 100;

    /// Three files' worth of matrices that start anywhere in a page.
    fn bytes(file: usize) -> Vec<u8> {
        (0..10 * MATRIX).map(|i| ((i * 7 + i / 251 + file * 13) % 256) as u8).collect()
    }

    fn range(i: usize) -> Range<usize> {
        i * MATRIX..(i + 1) * MATRIX
    }

    /// The files, unless the system's directory for temporary ones does not
    /// support direct reads.
    fn open(dir: &TempDir) -> Option<Vec<DirectFile>> {
        let paths: Vec<_> = (0..2).map(|f| dir.file(&format!("{f}.bin"))).collect();
        paths.iter().enumerate().for_each(|(f, path)| std::fs::write(path, bytes(f)).unwrap());
        DirectFile::open_all(&paths)
    }

    #[test]
    fn matrices_are_read_exactly_and_those_in_demand_are_kept() {
        let dir = TempDir::new("resident");
        let Some(files) = open(&dir) else { return };
        // Room for three matrices.
        files[0].cache.limit.set(3 * pages_of(&range(0)) * PAGE).unwrap();
        let load = |wanted: &[(usize, usize)]| {
            let loads = DirectFile::load(&wanted.iter().map(|&(f, i)| (&files[f], range(i))).collect::<Vec<_>>());
            let ready: Vec<bool> = loads.iter().map(|l| matches!(l, Loading::Ready(_))).collect();
            for (load, &(f, i)) in loads.into_iter().zip(wanted) {
                assert_eq!(load.wait().unwrap()[..], bytes(f)[range(i)], "matrix {i} of file {f}");
            }
            ready
        };
        assert_eq!(load(&[(0, 0), (1, 0)]), [false, false]);
        assert_eq!(load(&[(0, 0), (1, 9)]), [true, false]);
        // The matrix used twice stays, those used once make room.
        assert_eq!(load(&[(0, 9), (1, 5)]), [false, false]);
        assert_eq!(load(&[(0, 0)]), [true]);
        assert_eq!(files[0].cache.state().blocks.len(), 3);
        // More at once than there is room for.
        assert_eq!(load(&[(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]), [true, false, false, false, false]);
        assert_eq!(load(&[(0, 0)]), [false]);
        assert_eq!(files[0].cache.state().blocks.len(), 3);
    }

    #[test]
    fn a_matrix_beyond_the_end_of_the_file_is_an_error() {
        let dir = TempDir::new("resident-end");
        let Some(files) = open(&dir) else { return };
        assert!(DirectFile::load(&[(&files[0], range(10))]).remove(0).wait().is_none());
    }

    #[test]
    fn demand_fades() {
        let used = |at: &[u64]| at.iter().fold(None, |before, &now| Some(Demand::after_use(before, now))).unwrap();
        let life = HALF_LIFE as u64;
        // Three uses count less than one after two half-lives, and more before.
        assert!(used(&[0, 0, 0]) > used(&[life]));
        assert!(used(&[0, 0, 0]) < used(&[2 * life]));
        assert!((used(&[0, life]).0 - (1.5f64.log2() + 1.0)).abs() < 1e-9);
    }
}
