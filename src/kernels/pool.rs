//! Spinning worker pool for latency-bound parallel loops.
//!
//! Batch-1 decoding issues a hundred or so short parallel loops per token
//! (one per projection group and per attention call), each worth a few tens of
//! microseconds of work. Rayon parks idle workers on a futex, so every loop
//! pays for waking them, which costs as much as the loop itself on virtualised
//! hosts. The workers here keep spinning for a short while after each job
//! (then yield, then sleep), so back-to-back loops start in well under a
//! microsecond, as with llama.cpp's thread pool.
//!
//! The caller takes part in the work. Tasks are claimed from a shared counter,
//! so uneven tasks balance themselves. When the pool is already busy (another
//! thread is running a job) or the caller is itself a pool worker, loops fall
//! back to rayon or run inline, so nesting and concurrent callers stay correct.
//! The pool matches rayon's global pool in size (`--threads`); loops started
//! inside a differently sized `ThreadPool::install` run on that rayon pool.

use std::cell::Cell;
use std::marker::PhantomData;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, TryLockError};
use std::time::{Duration, Instant};

use rayon::prelude::*;

/// Busy-wait this long for the next job before yielding the CPU.
const SPIN_FOR: Duration = Duration::from_micros(50);
/// Stop yielding and sleep once idle for this long.
const SLEEP_AFTER: Duration = Duration::from_millis(2);
/// Spin iterations between clock reads.
const SPINS_PER_CHECK: u32 = 64;

thread_local! {
    static IS_WORKER: Cell<bool> = const { Cell::new(false) };
}

type Task<'a> = dyn Fn(usize) + Sync + 'a;

/// One parallel loop: tasks `0..tasks` of `f`.
struct Job {
    /// Lifetime-erased; only dereferenced for claimed indices `< tasks`, and the
    /// submitting call does not return before every claimed task has finished.
    f: *const Task<'static>,
    tasks: usize,
    next: AtomicUsize,
    done: AtomicUsize,
    panicked: AtomicBool,
}

// SAFETY: `f` points to a `Sync` closure that outlives every call through it
// (see `Pool::run`); the remaining fields are atomics.
unsafe impl Send for Job {}
// SAFETY: as for `Send`; the shared closure is `Sync`.
unsafe impl Sync for Job {}

impl Job {
    /// Claim and run tasks until none are left.
    fn work(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.tasks {
                return;
            }
            // SAFETY: `i < tasks` was claimed, so the submitter is still waiting
            // for this task and the closure is alive.
            let f = unsafe { &*self.f };
            if catch_unwind(AssertUnwindSafe(|| f(i))).is_err() {
                self.panicked.store(true, Ordering::Relaxed);
            }
            self.done.fetch_add(1, Ordering::Release);
        }
    }

    fn finished(&self) -> bool {
        self.done.load(Ordering::Acquire) == self.tasks
    }
}

struct Pool {
    /// Worker threads started (the caller makes one more).
    workers: AtomicUsize,
    /// Bumped once per submitted job.
    generation: AtomicU64,
    job: Mutex<Option<Arc<Job>>>,
    /// Held by the thread whose job is running.
    submit: Mutex<()>,
    sleep: Mutex<()>,
    wake: Condvar,
    sleepers: AtomicUsize,
}

impl Pool {
    fn global() -> &'static Arc<Pool> {
        static POOL: OnceLock<Arc<Pool>> = OnceLock::new();
        POOL.get_or_init(|| {
            // Size of rayon's global pool, even when first called from inside
            // a pool installed with a different size.
            let threads = std::thread::spawn(rayon::current_num_threads).join().unwrap_or(1);
            let pool = Arc::new(Pool {
                workers: AtomicUsize::new(0),
                generation: AtomicU64::new(0),
                job: Mutex::new(None),
                submit: Mutex::new(()),
                sleep: Mutex::new(()),
                wake: Condvar::new(),
                sleepers: AtomicUsize::new(0),
            });
            // A spawn failure (thread limits) just leaves a smaller pool.
            let started = (0..threads.saturating_sub(1))
                .take_while(|i| {
                    let pool = pool.clone();
                    std::thread::Builder::new().name(format!("trit-worker-{i}")).spawn(move || pool.worker()).is_ok()
                })
                .count();
            pool.workers.store(started, Ordering::Relaxed);
            pool
        })
    }

    fn worker(&self) {
        IS_WORKER.with(|w| w.set(true));
        let mut seen = 0;
        loop {
            seen = self.wait_for_job(seen);
            let job = self.job.lock().unwrap_or_else(|e| e.into_inner()).clone();
            if let Some(job) = job {
                job.work();
            }
        }
    }

    /// Wait until the generation moves past `seen`: spin, then yield, then sleep.
    fn wait_for_job(&self, seen: u64) -> u64 {
        let start = Instant::now();
        let mut spins = 0u32;
        loop {
            let generation = self.generation.load(Ordering::Acquire);
            if generation != seen {
                return generation;
            }
            spins = spins.wrapping_add(1);
            if !spins.is_multiple_of(SPINS_PER_CHECK) {
                std::hint::spin_loop();
                continue;
            }
            let idle = start.elapsed();
            if idle >= SLEEP_AFTER {
                break;
            }
            if idle >= SPIN_FOR {
                std::thread::yield_now();
            }
        }
        let mut guard = self.sleep.lock().unwrap_or_else(|e| e.into_inner());
        self.sleepers.fetch_add(1, Ordering::SeqCst);
        loop {
            let generation = self.generation.load(Ordering::SeqCst);
            if generation != seen {
                self.sleepers.fetch_sub(1, Ordering::SeqCst);
                return generation;
            }
            guard = self.wake.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Run `f(0..tasks)` with the workers; `false` if another job is running.
    fn try_run(&self, tasks: usize, f: &Task<'_>) -> bool {
        let _turn = match self.submit.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return false,
        };
        // SAFETY: only the lifetime is erased; this call waits below until all
        // claimed tasks are done, and unclaimed indices never reach `f`.
        let f: *const Task<'static> = unsafe { std::mem::transmute::<*const Task<'_>, *const Task<'static>>(f) };
        let job = Arc::new(Job { f, tasks, next: AtomicUsize::new(0), done: AtomicUsize::new(0), panicked: AtomicBool::new(false) });
        *self.job.lock().unwrap_or_else(|e| e.into_inner()) = Some(job.clone());
        self.generation.fetch_add(1, Ordering::SeqCst);
        if self.sleepers.load(Ordering::SeqCst) > 0 {
            let _guard = self.sleep.lock().unwrap_or_else(|e| e.into_inner());
            self.wake.notify_all();
        }
        job.work();
        while !job.finished() {
            std::hint::spin_loop();
        }
        if job.panicked.load(Ordering::Relaxed) {
            resume_unwind(Box::new("a parallel task panicked"));
        }
        true
    }
}

/// Run `f(i)` for every `i < tasks` in parallel. Short loops start without
/// waking sleeping threads; see the module docs for the fallbacks.
pub fn run(tasks: usize, f: impl Fn(usize) + Sync) {
    if tasks <= 1 || IS_WORKER.with(Cell::get) {
        (0..tasks).for_each(f);
        return;
    }
    let pool = Pool::global();
    let workers = pool.workers.load(Ordering::Relaxed);
    // Inside a rayon pool other than the global one (`ThreadPool::install`),
    // honour that pool's size.
    let foreign = rayon::current_thread_index().is_some() && rayon::current_num_threads() != workers + 1;
    if foreign {
        (0..tasks).into_par_iter().for_each(&f);
    } else if workers == 0 {
        (0..tasks).for_each(f);
    } else if !pool.try_run(tasks, &f) {
        (0..tasks).into_par_iter().for_each(&f);
    }
}

/// Split `out` into consecutive chunks of `chunk` elements (the last may be
/// shorter) and run `f(index, chunk)` for each in parallel.
pub fn for_each_chunk<T: Send>(out: &mut [T], chunk: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let chunk = chunk.max(1);
    let len = out.len();
    let base = SendPtr(out.as_mut_ptr());
    run(len.div_ceil(chunk), |i| {
        let start = i * chunk;
        let n = chunk.min(len - start);
        // SAFETY: chunk `i` covers `start..start + n`, disjoint from every other
        // index, and `out` is exclusively borrowed for the duration of `run`.
        f(i, unsafe { std::slice::from_raw_parts_mut(base.get().add(start), n) });
    });
}

/// Like [`for_each_chunk`] over two buffers split into the same number of
/// chunks (`a` by `ca`, `b` by `cb` elements): `f(index, a_chunk, b_chunk)`.
pub fn for_each_chunk_pair<T: Send, U: Send>(a: &mut [T], ca: usize, b: &mut [U], cb: usize, f: impl Fn(usize, &mut [T], &mut [U]) + Sync) {
    let (ca, cb) = (ca.max(1), cb.max(1));
    let chunks = a.len().div_ceil(ca);
    assert_eq!(chunks, b.len().div_ceil(cb), "buffers split into different numbers of chunks");
    let (la, lb) = (a.len(), b.len());
    let (pa, pb) = (SendPtr(a.as_mut_ptr()), SendPtr(b.as_mut_ptr()));
    run(chunks, |i| {
        let (sa, sb) = (i * ca, i * cb);
        // SAFETY: as in `for_each_chunk`, for each buffer separately.
        let (x, y) = unsafe {
            (
                std::slice::from_raw_parts_mut(pa.get().add(sa), ca.min(la - sa)),
                std::slice::from_raw_parts_mut(pb.get().add(sb), cb.min(lb - sb)),
            )
        };
        f(i, x, y);
    });
}

/// Split the rows of `out` (`width` elements each) into tiles of `rows` rows
/// by `cols` elements and run `f(row, column, tile)` for each in parallel, one
/// column of tiles after the other; `row` and `column` are the tile's place in
/// the grid of tiles.
pub fn for_each_tile<T: Send>(out: &mut [T], width: usize, rows: usize, cols: usize, f: impl Fn(usize, usize, TileMut<T>) + Sync) {
    if out.is_empty() {
        return;
    }
    assert!(rows > 0 && cols > 0, "empty tiles");
    assert!(width.is_multiple_of(cols) && out.len().is_multiple_of(width), "tiles must cover whole rows");
    let height = out.len() / width;
    let down = height.div_ceil(rows);
    let base = SendPtr(out.as_mut_ptr());
    run(down * (width / cols), |i| {
        let (r, c) = (i % down, i / down);
        // SAFETY: the tile starts at row `r * rows < height`, column
        // `c * cols < width`, within `out`.
        let ptr = unsafe { base.get().add(r * rows * width + c * cols) };
        f(r, c, TileMut { ptr, rows: rows.min(height - r * rows), cols, stride: width, out: PhantomData });
    });
}

/// One tile of [`for_each_tile`]: `rows` runs of `cols` elements, `stride`
/// apart, that no other tile overlaps.
pub struct TileMut<'a, T> {
    ptr: *mut T,
    rows: usize,
    cols: usize,
    stride: usize,
    out: PhantomData<&'a mut [T]>,
}

impl<T> TileMut<'_, T> {
    /// The rows of the tile, `cols` elements each.
    pub fn rows_mut(&mut self) -> impl Iterator<Item = &mut [T]> {
        let (ptr, cols, stride) = (self.ptr, self.cols, self.stride);
        // SAFETY: `for_each_tile` placed `rows` runs of `cols ≤ stride`
        // elements inside a buffer it borrows exclusively, apart from those of
        // every other tile; the tile stays borrowed while the runs are in use.
        (0..self.rows).map(move |r| unsafe { std::slice::from_raw_parts_mut(ptr.add(r * stride), cols) })
    }
}

/// Raw pointer that may cross threads (the caller guarantees disjoint access).
struct SendPtr<T>(*mut T);

impl<T> SendPtr<T> {
    fn get(&self) -> *mut T {
        self.0
    }
}

// SAFETY: threads reach only disjoint elements through the pointer (see its
// users), so sharing it moves each `T: Send` to one thread at a time.
unsafe impl<T: Send> Send for SendPtr<T> {}
// SAFETY: as for `Send`; `&SendPtr` gives no access beyond the pointer itself.
unsafe impl<T: Send> Sync for SendPtr<T> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_task_runs_once() {
        for tasks in [0, 1, 2, 7, 100, 1000] {
            let hits: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
            run(tasks, |i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "{tasks} tasks");
        }
    }

    #[test]
    fn chunks_are_disjoint_and_complete() {
        let mut out = vec![0usize; 1003];
        for_each_chunk(&mut out, 10, |c, chunk| {
            for (k, v) in chunk.iter_mut().enumerate() {
                *v = c * 10 + k;
            }
        });
        assert!(out.iter().enumerate().all(|(i, &v)| i == v));
    }

    #[test]
    fn tiles_are_disjoint_and_complete() {
        for (height, width, rows, cols) in [(1, 6, 16, 2), (16, 6, 16, 6), (37, 12, 5, 3), (0, 4, 2, 2)] {
            let mut out = vec![usize::MAX; height * width];
            for_each_tile(&mut out, width, rows, cols, |r, c, mut tile| {
                for (i, row) in tile.rows_mut().enumerate() {
                    assert_eq!(row.len(), cols);
                    for (j, v) in row.iter_mut().enumerate() {
                        assert_eq!(*v, usize::MAX);
                        *v = (r * rows + i) * width + c * cols + j;
                    }
                }
            });
            assert!(out.iter().enumerate().all(|(i, &v)| i == v), "{height}×{width} in {rows}×{cols}");
        }
    }

    #[test]
    fn nested_and_concurrent_calls_complete() {
        let total = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..50 {
                        run(8, |_| run(4, |_| _ = total.fetch_add(1, Ordering::Relaxed)));
                    }
                });
            }
        });
        assert_eq!(total.load(Ordering::Relaxed), 4 * 50 * 8 * 4);
    }

    #[test]
    fn installed_rayon_pools_are_honoured() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let threads = std::sync::Mutex::new(std::collections::HashSet::new());
        pool.install(|| {
            run(64, |_| {
                threads.lock().unwrap().insert(std::thread::current().id());
            })
        });
        assert_eq!(threads.lock().unwrap().len(), 1);
    }

    #[test]
    fn task_panics_reach_the_caller() {
        let result = catch_unwind(|| run(16, |i| assert_ne!(i, 11)));
        assert!(result.is_err());
        // The pool keeps working afterwards.
        let n = AtomicUsize::new(0);
        run(16, |_| _ = n.fetch_add(1, Ordering::Relaxed));
        assert_eq!(n.load(Ordering::Relaxed), 16);
    }
}
