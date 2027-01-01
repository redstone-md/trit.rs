//! Which matrices a [`ResidentCache`](super::ResidentCache) keeps: those in
//! the most demand.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, OnceLock};

use super::{Block, Loading, Page, PAGE};

/// Dropped matrices whose memory is kept for new ones of their size: fresh
/// memory has to be cleared, and every thread waits when some is returned.
const SPARES: usize = 64;
/// Loads after which a use counts half as much as a new one. There is one per
/// layer and token: a text keeps to its experts for some ten tokens.
pub(super) const HALF_LIFE: f64 = 512.0;

/// The matrix at some place of some file.
pub(super) type Key = (usize, usize);

/// How often a matrix is used, older uses counting less: the logarithm of
/// the uses at load 0 that would count as much. All demands fade alike, so
/// their order only changes with new uses.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Demand(f64);

impl Demand {
    /// That of a matrix not used yet, at load `now`: half a use.
    pub(super) fn none(now: u64) -> Self {
        Self(now as f64 / HALF_LIFE - 1.0)
    }

    /// The demand after a use at load `now` of a matrix that had `before`.
    pub(super) fn after_use(before: Option<Self>, now: u64) -> Self {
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
pub(super) type Arrival = Arc<OnceLock<Option<Arc<Block>>>>;

pub(super) struct State {
    pub(super) blocks: HashMap<Key, Arc<Block>>,
    pub(super) reading: HashMap<Key, Arrival>,
    /// The keys of `blocks` by their demand when they were put here, which is
    /// put right only once it seems the least: most uses change no decision.
    pub(super) order: BTreeSet<(Demand, Key)>,
    /// Demand of every matrix ever loaded, in memory or not.
    pub(super) demand: HashMap<Key, Demand>,
    /// Memory of dropped blocks for new ones, the oldest first.
    pub(super) spare: VecDeque<Vec<Page>>,
    /// Bytes of `blocks`, of what is `reading` and of `spare`.
    pub(super) bytes: usize,
    /// Loads so far.
    pub(super) now: u64,
    /// Reads started since the last load of matrices for use.
    pub(super) started: usize,
    /// Reads per matrix used, over the last loads.
    pub(super) missing: f64,
}

impl Default for State {
    fn default() -> Self {
        Self {
            blocks: HashMap::new(),
            reading: HashMap::new(),
            order: BTreeSet::new(),
            demand: HashMap::new(),
            spare: VecDeque::new(),
            bytes: 0,
            now: 0,
            started: 0,
            // Nothing is in memory yet.
            missing: 1.0,
        }
    }
}

impl State {
    /// Count a use of the matrices `keys`.
    pub(super) fn count(&mut self, keys: impl Iterator<Item = Key>) {
        self.now += 1;
        for key in keys {
            let now = self.now;
            let used = |before| Demand::after_use(before, now);
            self.demand.entry(key).and_modify(|d| *d = used(Some(*d))).or_insert_with(|| used(None));
        }
    }

    /// The matrix `key` if it is in memory or on its way there.
    pub(super) fn find(&self, key: Key) -> Option<Loading> {
        let ready = self.blocks.get(&key).cloned().map(Loading::Ready);
        ready.or_else(|| self.reading.get(&key).cloned().map(Loading::Reading))
    }

    /// Count the reads that were started for a use of `wanted` matrices.
    pub(super) fn note_missing(&mut self, wanted: usize) {
        let share = std::mem::take(&mut self.started) as f64 / wanted as f64;
        self.missing += (share - self.missing) / HALF_LIFE;
    }

    /// Note that the matrix `key` is being read.
    pub(super) fn start(&mut self, key: Key) -> Arrival {
        self.started += 1;
        self.demand.entry(key).or_insert(Demand::none(self.now));
        self.reading.entry(key).or_default().clone()
    }

    /// Keep the matrix `key`, of `bytes`, if it could be read.
    pub(super) fn finish(&mut self, key: Key, bytes: usize, block: Option<Arc<Block>>) {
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
    pub(super) fn evict(&mut self) -> Option<Option<Vec<Page>>> {
        let key = loop {
            let (seemed, key) = self.order.pop_first()?;
            let demand = self.demand[&key];
            if demand == seemed {
                break key;
            }
            self.order.insert((demand, key));
        };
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
    pub(super) fn room(&mut self, pages: usize, limit: usize) -> Vec<Page> {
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn demand_fades() {
        let used = |at: &[u64]| at.iter().fold(None, |before, &now| Some(Demand::after_use(before, now))).unwrap();
        let life = HALF_LIFE as u64;
        // Three uses count less than one after two half-lives, and more before.
        assert!(used(&[0, 0, 0]) > used(&[life]));
        assert!(used(&[0, 0, 0]) < used(&[2 * life]));
        assert!((used(&[0, life]).0 - (1.5f64.log2() + 1.0)).abs() < 1e-9);
    }
}
