//! Helpers shared by the word-based (BPE) tokenizers.

use std::collections::HashMap;
use std::sync::RwLock;

use rayon::prelude::*;

/// Most words a [`WordCache`] remembers.
const CACHE_LIMIT: usize = 1 << 16;
/// Inputs with more words than this are encoded in parallel.
const PARALLEL_WORDS: usize = 4096;

/// Thread-safe memo of encoded words. Cloning yields an empty cache.
#[derive(Default)]
pub(crate) struct WordCache(RwLock<HashMap<String, Vec<u32>>>);

impl Clone for WordCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl WordCache {
    /// Cached ids of `word`, computing them with `encode` on a miss.
    pub fn get_or_encode(&self, word: &str, encode: impl FnOnce(&str) -> Vec<u32>) -> Vec<u32> {
        if let Some(hit) = self.0.read().expect("cache poisoned").get(word) {
            return hit.clone();
        }
        let ids = encode(word);
        let mut cache = self.0.write().expect("cache poisoned");
        if cache.len() < CACHE_LIMIT {
            cache.insert(word.to_string(), ids.clone());
        }
        ids
    }
}

/// Concatenated ids of pre-tokenised `words`, in parallel for long inputs.
pub(crate) fn encode_words(words: &[&str], encode: impl Fn(&str) -> Vec<u32> + Sync) -> Vec<u32> {
    if words.len() > PARALLEL_WORDS {
        words.par_iter().flat_map_iter(|w| encode(w)).collect()
    } else {
        words.iter().flat_map(|w| encode(w)).collect()
    }
}
