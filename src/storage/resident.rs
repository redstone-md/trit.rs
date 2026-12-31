//! Copies in memory of the parts of a model file that does not fit there.
//!
//! The page cache of the operating system serves such a file poorly: it is
//! filled 4 KiB at a time, and keeps what was read last rather than what is
//! read often. A [`ResidentCache`] reads whole matrices past it, many large
//! requests at a time on threads of its own, so that the threads that compute
//! never wait for more than the matrices they need next, and keeps those in
//! the most demand.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fs::File;
use std::io;
use std::ops::{Deref, Range};
use std::path::Path;
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use crate::memory::MemoryBudget;

/// Alignment of direct reads: of their place in the file, length and memory.
const PAGE: usize = 4096;
/// Matrices read at once: an SSD is fastest with several large requests.
const READERS: usize = 8;
/// Memory left to the system, the other programs and the rest of this one.
const RESERVE: u64 = 2 << 30;
/// Dropped matrices whose memory is kept for new ones of their size: fresh
/// memory has to be cleared, and every thread waits when some is returned.
const SPARES: usize = 64;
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
    /// That of a matrix not used yet, at load `now`: half a use.
    fn none(now: u64) -> Self {
        Self(now as f64 / HALF_LIFE - 1.0)
    }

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

/// A matrix being read, set once it is there or has failed to be read.
type Arrival = Arc<OnceLock<Option<Arc<Block>>>>;

#[derive(Default)]
struct State {
    blocks: HashMap<Key, Arc<Block>>,
    reading: HashMap<Key, Arrival>,
    /// The keys of `blocks`, those in the least demand first.
    order: BTreeSet<(Demand, Key)>,
    /// Demand of every matrix ever loaded, in memory or not.
    demand: HashMap<Key, Demand>,
    /// Memory of dropped blocks for new ones, the oldest first.
    spare: VecDeque<Vec<Page>>,
    /// Bytes of `blocks`, of what is `reading` and of `spare`.
    bytes: usize,
    /// Loads so far.
    now: u64,
}

impl State {
    /// Count a use of the matrices `keys`.
    fn count(&mut self, keys: impl Iterator<Item = Key>) {
        self.now += 1;
        for key in keys {
            let before = self.demand.get(&key).copied();
            let demand = Demand::after_use(before, self.now);
            self.demand.insert(key, demand);
            if let (true, Some(before)) = (self.blocks.contains_key(&key), before) {
                self.order.remove(&(before, key));
                self.order.insert((demand, key));
            }
        }
    }

    /// The matrix `key` if it is in memory or on its way there.
    fn find(&self, key: Key) -> Option<Loading> {
        let ready = self.blocks.get(&key).cloned().map(Loading::Ready);
        ready.or_else(|| self.reading.get(&key).cloned().map(Loading::Reading))
    }

    /// Note that the matrix `key` is being read.
    fn start(&mut self, key: Key) -> Arrival {
        self.demand.entry(key).or_insert(Demand::none(self.now));
        self.reading.entry(key).or_default().clone()
    }

    /// Keep the matrix `key`, of `bytes`, if it could be read.
    fn finish(&mut self, key: Key, bytes: usize, block: Option<Arc<Block>>) {
        self.reading.remove(&key);
        match block {
            Some(block) => {
                self.order.insert((self.demand[&key], key));
                self.blocks.insert(key, block);
            }
            None => self.bytes -= bytes,
        }
    }

    /// Drop the block in the least demand, if there is one, and return its
    /// memory unless it is still in use.
    fn evict(&mut self) -> Option<Option<Vec<Page>>> {
        let (_, key) = self.order.pop_first()?;
        let block = self.blocks.remove(&key).expect("every key in order has a block");
        let size = block.pages.len() * PAGE;
        let pages = Arc::into_inner(block).map(|b| b.pages);
        if pages.is_none() {
            self.bytes -= size;
        }
        Some(pages)
    }

    /// Memory for a block of `pages`, empty if it is not reused, in place of
    /// the blocks in the least demand if there is no room in `limit`.
    fn room(&mut self, pages: usize, limit: usize) -> Vec<Page> {
        let size = pages * PAGE;
        while self.bytes > limit {
            let Some(dropped) = self.evict() else { break };
            self.bytes -= dropped.map_or(0, |p| p.len() * PAGE);
        }
        loop {
            if let Some(spare) = self.spare.iter().position(|p| p.len() == pages).and_then(|i| self.spare.remove(i)) {
                return spare;
            }
            if self.bytes + size <= limit {
                break;
            }
            let evicted = if self.spare.len() < SPARES { self.evict() } else { None };
            match evicted {
                Some(dropped) => self.spare.extend(dropped),
                None => match self.spare.pop_front() {
                    Some(oldest) => self.bytes -= oldest.len() * PAGE,
                    None => break,
                },
            }
        }
        self.bytes += size;
        Vec::new()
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

/// One matrix to read.
struct Request {
    file: Arc<File>,
    /// Place of the pages in the file.
    start: usize,
    /// Memory for them, if there is some to reuse.
    pages: Vec<Page>,
    range: Range<usize>,
    /// Where it is kept, as what, and who waits for it.
    cache: Arc<ResidentCache>,
    key: Key,
    arrival: Arrival,
}

impl Request {
    fn run(mut self) {
        let pages = pages_of(&self.range);
        // Here, since new memory costs the thread that first writes to it.
        self.pages.resize(pages, Page([0; PAGE]));
        let result = read_pages(&self.file, self.start, &mut self.pages, self.range.end);
        let block = result.ok().map(|()| Arc::new(Block { pages: self.pages, range: self.range }));
        self.cache.state().finish(self.key, pages * PAGE, block.clone());
        // Nothing else sets it.
        let _ = self.arrival.set(block);
    }
}

/// A matrix that is in memory or being read.
pub(super) enum Loading {
    Ready(Arc<Block>),
    Reading(Arrival),
}

impl DirectFile {
    /// Start to load the ranges `wanted` of files that share a cache, the
    /// first ones first. Only those that are `used` for certain count for
    /// what is kept.
    pub(super) fn load(wanted: &[(&Self, Range<usize>)], used: bool) -> Vec<Loading> {
        let Some((first, _)) = wanted.first() else { return Vec::new() };
        let cache = &first.cache;
        let limit = *cache.limit.get_or_init(|| MemoryBudget::detect().available.saturating_sub(RESERVE) as usize);
        let key = |(file, range): &(&Self, Range<usize>)| (file.id, range.start);
        let mut state = cache.state();
        if used {
            state.count(wanted.iter().map(key));
        }
        let found: Vec<_> = wanted.iter().map(|place| state.find(key(place))).collect();
        let load = |(found, place): (Option<Loading>, &(&Self, Range<usize>))| {
            found.unwrap_or_else(|| place.0.read(key(place), &place.1, &mut state, limit))
        };
        found.into_iter().zip(wanted).map(load).collect()
    }

    /// Have `range`, the matrix `key`, read into memory that `state` finds
    /// within `limit`.
    fn read(&self, key: Key, range: &Range<usize>, state: &mut State, limit: usize) -> Loading {
        let count = pages_of(range);
        let pages = state.room(count, limit);
        let start = range.start / PAGE * PAGE;
        let arrival = state.start(key);
        let (file, cache) = (self.file.clone(), self.cache.clone());
        let range = range.start - start..range.end - start;
        let request = Request { file, start, pages, range, cache, key, arrival: arrival.clone() };
        // The readers only end with the cache.
        self.cache.requests.send(request).expect("the readers are waiting");
        Loading::Reading(arrival)
    }
}

impl Loading {
    /// Whether [`Self::wait`] returns at once.
    pub(super) fn is_done(&self) -> bool {
        match self {
            Self::Ready(_) => true,
            Self::Reading(arrival) => arrival.get().is_some(),
        }
    }

    /// The matrix once it is in memory, or none if it could not be read.
    pub(super) fn wait(self) -> Option<Arc<Block>> {
        match self {
            Self::Ready(block) => Some(block),
            Self::Reading(arrival) => arrival.wait().clone(),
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
            let loads = DirectFile::load(&wanted.iter().map(|&(f, i)| (&files[f], range(i))).collect::<Vec<_>>(), true);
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
    fn foreseen_matrices_are_read_once_and_kept_only_if_used() {
        let dir = TempDir::new("resident-foreseen");
        let Some(files) = open(&dir) else { return };
        files[0].cache.limit.set(3 * pages_of(&range(0)) * PAGE).unwrap();
        let load = |wanted: &[usize], used| DirectFile::load(&wanted.iter().map(|&i| (&files[0], range(i))).collect::<Vec<_>>(), used);
        let held = |i: usize| files[0].cache.state().blocks.contains_key(&(0, range(i).start));
        let foreseen = load(&[1, 2], false);
        let used = load(&[1, 3], true);
        // Both wait for one and the same read.
        let [a, b] = [foreseen, used].map(|loads| loads.into_iter().map(|l| l.wait().unwrap()).collect::<Vec<_>>());
        assert!(Arc::ptr_eq(&a[0], &b[0]));
        assert_eq!(b[1][..], bytes(0)[range(3)]);
        load(&[4], true).remove(0).wait().unwrap();
        assert_eq!([1, 2, 3, 4].map(held), [true, false, true, true]);
    }

    #[test]
    fn the_memory_of_dropped_matrices_is_used_again() {
        let mut state = State::default();
        let mut read = |start: usize, pages: usize| {
            let memory = state.room(pages, 4 * PAGE);
            let reused = memory.len() == pages;
            state.start((0, start));
            state.finish((0, start), pages * PAGE, Some(Arc::new(Block { pages: vec![Page([0; PAGE]); pages], range: 0..1 })));
            (reused, state.bytes / PAGE)
        };
        assert_eq!([read(0, 2), read(1, 2)], [(false, 2), (false, 4)]);
        assert_eq!(read(2, 2), (true, 4));
        // Memory of another size is given back.
        assert_eq!(read(3, 3), (false, 3));
    }

    #[test]
    fn a_matrix_beyond_the_end_of_the_file_is_an_error() {
        let dir = TempDir::new("resident-end");
        let Some(files) = open(&dir) else { return };
        assert!(DirectFile::load(&[(&files[0], range(10))], true).remove(0).wait().is_none());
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
