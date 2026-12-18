//! Activation buffers recycled within a forward pass.
//!
//! A pass over a long prompt allocates every activation of every layer
//! afresh: megabytes per layer, which the allocator maps from the operating
//! system, zero-fills and hands back when the layer's tensors drop. The pages
//! then fault in again on first write, several threads at a time when a
//! parallel kernel writes neighbouring rows, and unmapping them is serial
//! work between the layers. Inside a [`Recycling`] scope the storage of
//! large tensors dropped on this thread is kept instead and handed out again
//! by [`output`], so the layers of a pass reuse the same few buffers, already
//! mapped. Outside a scope [`output`] allocates as before.
//!
//! Buffers from [`output`] hold unspecified values (zeros or a dropped
//! tensor's data): every caller overwrites all of them before reading.

use std::cell::RefCell;
use std::marker::PhantomData;

/// Elements below which buffers are left to the allocator: glibc's mmap
/// threshold starts at 128 KiB, and smaller blocks come from its free lists.
/// Unit tests recycle every buffer, poisoned, so that a kernel reading an
/// output element it did not write fails them.
const MIN_ELEMS: usize = if cfg!(test) { 1 } else { 1 << 15 };
/// Buffers kept at most: a pass's layers need about a dozen at a time.
const MAX_BUFFERS: usize = 32;

/// The buffers of this thread's open scopes.
struct Recycler {
    /// Open [`Recycling`] scopes on this thread.
    depth: usize,
    free: Vec<Vec<f32>>,
    /// Buffers kept at most ([`MAX_BUFFERS`]; 0 keeps none).
    limit: usize,
}

impl Recycler {
    const fn new() -> Self {
        Self { depth: 0, free: Vec::new(), limit: MAX_BUFFERS }
    }

    /// The kept buffer of the smallest capacity holding `len` elements,
    /// resized to `len`.
    fn take(&mut self, len: usize) -> Option<Vec<f32>> {
        let best = self.free.iter().enumerate().filter(|(_, b)| b.capacity() >= len).min_by_key(|(_, b)| b.capacity())?.0;
        let mut buf = self.free.swap_remove(best);
        // Shrinking keeps the old values; only growth within the capacity writes.
        buf.resize(len, 0.0);
        Some(buf)
    }

    fn keep(&mut self, mut buf: Vec<f32>) {
        if self.depth > 0 && buf.capacity() >= MIN_ELEMS && self.free.len() < self.limit {
            if cfg!(test) {
                buf.fill(f32::NAN);
            }
            self.free.push(buf);
        }
    }
}

thread_local! {
    static RECYCLER: RefCell<Recycler> = const { RefCell::new(Recycler::new()) };
}

/// While alive, large tensors dropped on this thread keep their storage for
/// [`output`]. Scopes nest; the kept buffers are freed when the outermost
/// one ends.
pub struct Recycling {
    /// Bound to the thread whose recycler it counts in.
    _thread: PhantomData<*const ()>,
}

impl Recycling {
    pub fn enter() -> Self {
        RECYCLER.with_borrow_mut(|r| r.depth += 1);
        Self { _thread: PhantomData }
    }
}

impl Drop for Recycling {
    fn drop(&mut self) {
        let freed = RECYCLER.with_borrow_mut(|r| {
            r.depth -= 1;
            if r.depth == 0 {
                std::mem::take(&mut r.free)
            } else {
                Vec::new()
            }
        });
        drop(freed);
    }
}

/// Whether a [`Recycling`] scope is open on this thread.
pub fn recycling() -> bool {
    RECYCLER.try_with(|r| r.try_borrow().is_ok_and(|r| r.depth > 0)).unwrap_or(false)
}

/// Keep `buf` for [`output`] if a scope is open and it is large enough;
/// otherwise free it.
pub fn recycle(buf: Vec<f32>) {
    // Once the thread's recycler is gone (at thread exit) `buf` is just freed.
    _ = RECYCLER.try_with(|r| {
        if let Ok(mut r) = r.try_borrow_mut() {
            r.keep(buf);
        }
    });
}

/// A buffer of `len` elements with unspecified values, which the caller
/// overwrites: a kept one inside a [`Recycling`] scope, else a new one.
pub fn output(len: usize) -> Vec<f32> {
    if len >= MIN_ELEMS {
        if let Some(buf) = RECYCLER.try_with(|r| r.try_borrow_mut().ok().and_then(|mut r| r.take(len))).ok().flatten() {
            return buf;
        }
    }
    vec![0.0; len]
}

/// `f` with nothing kept on this thread, so that every [`output`] is a new
/// buffer: the reference that recycling must not change.
#[cfg(test)]
pub(crate) fn unrecycled<R>(f: impl FnOnce() -> R) -> R {
    let (limit, free) = RECYCLER.with_borrow_mut(|r| (std::mem::replace(&mut r.limit, 0), std::mem::take(&mut r.free)));
    let out = f();
    RECYCLER.with_borrow_mut(|r| (r.limit, r.free) = (limit, free));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffers_are_reused_only_inside_a_scope() {
        let outside = output(100);
        assert_eq!(outside, vec![0.0; 100]);
        recycle(outside);
        assert_eq!(output(100), vec![0.0; 100], "no scope: nothing is kept");

        let scope = Recycling::enter();
        let (small, large) = (vec![1.0; 50], vec![2.0; 200]);
        let (small_at, large_at) = (small.as_ptr(), large.as_ptr());
        recycle(large);
        recycle(small);
        // The smallest buffer that fits, with its length set.
        let a = output(40);
        assert_eq!((a.as_ptr(), a.len()), (small_at, 40));
        let b = output(150);
        assert_eq!((b.as_ptr(), b.len()), (large_at, 150));
        // Nothing left that fits: a new, zeroed buffer.
        assert_eq!(output(150), vec![0.0; 150]);
        recycle(b);
        {
            let _inner = Recycling::enter();
        }
        let c = output(150);
        assert_eq!(c.as_ptr(), large_at, "an inner scope's end keeps the outer one's buffers");
        recycle(a);
        drop(scope);
        assert!(!recycling());
        assert!(RECYCLER.with_borrow(|r| r.free.is_empty()), "the outermost scope's end frees them");
    }

    #[test]
    fn dropped_tensors_leave_their_storage_to_the_scope() {
        let _scope = Recycling::enter();
        let t = crate::tensor::Tensor::from_vec(vec![1.0; 64], [8, 8]);
        let (view, at) = (t.reshape([64]), t.data().as_ptr());
        drop(t);
        assert!(RECYCLER.with_borrow(|r| r.free.is_empty()), "the view still holds the storage");
        drop(view);
        let reused = output(64);
        assert_eq!(reused.as_ptr(), at);
    }

    #[test]
    fn kept_buffers_are_bounded() {
        let _scope = Recycling::enter();
        for _ in 0..MAX_BUFFERS + 5 {
            recycle(vec![0.0; 8]);
        }
        assert_eq!(RECYCLER.with_borrow(|r| r.free.len()), MAX_BUFFERS);
        let kept = unrecycled(|| {
            recycle(vec![0.0; 8]);
            output(8)
        });
        assert_eq!(kept, vec![0.0; 8], "unrecycled: a new buffer");
    }
}
