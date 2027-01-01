//! Copies in memory of the parts of a model file that does not fit there.
//!
//! The page cache of the operating system serves such a file poorly: it is
//! filled 4 KiB at a time, and keeps what was read last rather than what is
//! read often. A [`ResidentCache`] reads whole matrices past it, many large
//! requests at a time on threads of its own, so that the threads that compute
//! never wait for more than the matrices they need next, and keeps those in
//! the most demand.

mod state;

use std::alloc::{alloc_zeroed, handle_alloc_error, Layout};
use std::fs::File;
use std::io;
use std::ops::{Deref, Range};
use std::path::Path;
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use crate::memory::MemoryBudget;

use state::{Arrival, Key, State};

/// Alignment of direct reads: of their place in the file, length and memory.
const PAGE: usize = 4096;
/// Matrices read at once: an SSD is fastest with several large requests.
const READERS: usize = 8;
/// Memory left to the system, the other programs and the rest of this one.
const RESERVE: u64 = 2 << 30;
/// Share of the matrices used that are read from the file, above which it
/// pays to foresee them: that costs about as much as a layer's connections.
const FORESEE_ABOVE: f64 = 0.1;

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
        // Here, since new memory costs the thread that first uses it.
        if self.pages.len() != pages {
            self.pages = zeroed(pages);
        }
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
        let loads = found.into_iter().zip(wanted).map(load).collect();
        if used {
            state.note_missing(wanted.len());
        }
        loads
    }

    /// Whether many of the matrices used have to be read.
    pub(super) fn is_often_read(&self) -> bool {
        self.cache.state().missing > FORESEE_ABOVE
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

/// `count` new pages, which the system clears: to do it again would take as
/// much of the memory's bandwidth as the read.
fn zeroed(count: usize) -> Vec<Page> {
    let layout = Layout::array::<Page>(count).expect("a matrix of the file");
    assert!(layout.size() > 0, "a matrix has pages");
    // SAFETY: the layout is not empty, and is that of a `Vec` of `count`
    // pages; a page of zeros is a valid one.
    unsafe {
        let pages = alloc_zeroed(layout).cast::<Page>();
        if pages.is_null() {
            handle_alloc_error(layout);
        }
        Vec::from_raw_parts(pages, count, count)
    }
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
    use super::state::HALF_LIFE;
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
    fn matrices_that_stay_in_memory_need_not_be_foreseen() {
        let dir = TempDir::new("resident-often");
        let Some(files) = open(&dir) else { return };
        files[0].cache.limit.set(3 * pages_of(&range(0)) * PAGE).unwrap();
        let load = |i: usize| drop(DirectFile::load(&[(&files[0], range(i))], true).remove(0).wait().unwrap());
        assert!(files[0].is_often_read());
        (0..3 * HALF_LIFE as usize).for_each(|i| load(i % 2));
        assert!(!files[0].is_often_read());
        (0..HALF_LIFE as usize).for_each(|i| load(i % 5));
        assert!(files[0].is_often_read());
    }

    #[test]
    fn a_matrix_beyond_the_end_of_the_file_is_an_error() {
        let dir = TempDir::new("resident-end");
        let Some(files) = open(&dir) else { return };
        assert!(DirectFile::load(&[(&files[0], range(10))], true).remove(0).wait().is_none());
    }
}
