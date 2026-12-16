//! Saved contexts on disk, surviving restarts.
//!
//! Files live in a subdirectory per model fingerprint and cache type, are
//! named by a hash of their tokens and images, and are written in the
//! background (one at a time, atomically: a temporary file renamed into
//! place). A context is saved after a request when it is at least
//! [`DiskConfig::min_tokens`] long, the files can restore all but less
//! than as many of its tokens and it fits the budget; files it can restore
//! all of are then deleted (it holds their tokens and, for recurrent
//! layers, a checkpoint where they end). The least recently used files go
//! first when the directory outgrows its budget.

use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;
use std::time::{Instant, SystemTime};

use super::context::{restores_all, SavedContext};
use super::file::{self, ContextFile, ModelKey, Record, EXTENSION};
use crate::inference::{Generator, ImageSpan};
use crate::memory::format_bytes;
use crate::storage::Fnv64;
use crate::{Result, TritError};

/// Settings of the disk cache.
#[derive(Debug, Clone)]
pub struct DiskConfig {
    /// Directory of the files (a subdirectory per model is created in it).
    pub dir: PathBuf,
    /// Most bytes of files kept.
    pub max_bytes: u64,
    /// Shortest context saved, and the least it must add to a saved prefix.
    pub min_tokens: usize,
}

impl DiskConfig {
    pub const DEFAULT_MAX_BYTES: u64 = 8 << 30;
    pub const DEFAULT_MIN_TOKENS: usize = 512;
}

/// A saved context file.
struct Entry {
    path: PathBuf,
    record: Record,
    images: Vec<ImageSpan>,
    bytes: u64,
    used: SystemTime,
}

impl Entry {
    fn open(path: PathBuf, model: &ModelKey) -> Result<Self> {
        let record = ContextFile::open(&path)?.record;
        if !record.matches(model) {
            crate::bail!(Format, "{} was saved by another model or with another cache type", path.display());
        }
        let meta = std::fs::metadata(&path)?;
        Ok(Self { images: record.images(), record, bytes: meta.len(), used: meta.modified()?, path })
    }

    fn len(&self) -> usize {
        self.record.tokens.len()
    }

    /// Whether this file restores all of `other` (see [`SavedContext::restores`]).
    fn restores(&self, other: &Entry) -> bool {
        restores_all(|ids, images| self.record.reusable(ids, images), &other.record.tokens, &other.images)
    }
}

/// The saved contexts of one model in a directory.
pub(super) struct DiskCache {
    config: DiskConfig,
    /// The model, then its draft (if any).
    models: Vec<ModelKey>,
    entries: Vec<Entry>,
    /// The file being written, and the seconds it took once written.
    writing: Option<JoinHandle<Result<(Entry, f64)>>>,
    /// Whether a context too large for the budget was refused (it is told once).
    refused: bool,
}

impl DiskCache {
    /// Open (creating it if needed) the directory of `models` in
    /// `config.dir`, index its files and delete broken and foreign ones.
    pub fn open(mut config: DiskConfig, models: Vec<ModelKey>) -> Result<Self> {
        config.dir = config.dir.join(format!("{:016x}-{}", models[0].fingerprint, models[0].shape.dtype));
        let at = |e| TritError::io_at(&config.dir, e);
        std::fs::create_dir_all(&config.dir).map_err(at)?;
        let mut entries = Vec::new();
        for path in std::fs::read_dir(&config.dir).map_err(at)?.map(|e| e.map(|e| e.path())) {
            let path = path?;
            if path.extension().is_some_and(|e| e == EXTENSION) {
                match Entry::open(path.clone(), &models[0]) {
                    Ok(e) => entries.push(e),
                    Err(e) => forget(&path, &e.to_string()),
                }
            } else if path.extension().is_some_and(|e| e == "tmp") {
                // Left behind by an interrupted write.
                forget(&path, "unfinished");
            }
        }
        let mut cache = Self { config, models, entries, writing: None, refused: false };
        cache.evict();
        Ok(cache)
    }

    pub fn dir(&self) -> &Path {
        &self.config.dir
    }

    pub fn config(&self) -> &DiskConfig {
        &self.config
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.bytes).sum()
    }

    /// The longest prefix of a prompt `ids` with `images` a file holds, and the file.
    pub fn find(&mut self, ids: &[u32], images: &[ImageSpan]) -> Option<(usize, usize)> {
        self.settle(false);
        self.entries.iter().enumerate().map(|(i, e)| (e.record.reusable(ids, images), i)).filter(|&(n, _)| n > 0).max()
    }

    /// Read what file `i` holds of a prompt `ids` with `images` (see
    /// [`ContextFile::read`]); a file that fails is deleted.
    pub fn load(&mut self, i: usize, ids: &[u32], images: &[ImageSpan]) -> Result<SavedContext> {
        let e = &mut self.entries[i];
        match ContextFile::open(&e.path).and_then(|f| f.read(ids, images, &self.models)) {
            Ok(ctx) => {
                e.used = SystemTime::now();
                // Best effort: the time only orders evictions.
                if let Ok(f) = std::fs::File::options().write(true).open(&e.path) {
                    f.set_modified(e.used).ok();
                }
                Ok(ctx)
            }
            Err(err) => {
                let e = self.entries.remove(i);
                forget(&e.path, &err.to_string());
                Err(err)
            }
        }
    }

    /// Save the context of `g` in the background if it is long enough, adds
    /// enough to the longest saved prefix of it and fits the budget (unless
    /// a file is still being written).
    pub fn offer(&mut self, g: &Generator<'_>) {
        self.settle(false);
        let len = g.saved_len();
        if self.writing.is_some() || len < self.config.min_tokens {
            return;
        }
        // What the files could restore of the context (the whole history, as
        // restoring always leaves a token to feed).
        let (history, images) = (g.history(), g.vision.history());
        let covered = self.entries.iter().map(|e| e.record.reusable(history, images)).max().unwrap_or(0);
        if len < covered + self.config.min_tokens {
            return;
        }
        // Written, it would be evicted right away, along with older files.
        let bytes = g.saved_bytes();
        if bytes > self.config.max_bytes {
            if !std::mem::replace(&mut self.refused, true) {
                let budget = format_bytes(self.config.max_bytes);
                eprintln!(
                    "prompt cache: not saving a context of {len} tokens ({}): larger than the disk budget of {budget}",
                    format_bytes(bytes)
                );
            }
            return;
        }
        let ctx = g.save_context();
        let path = self.config.dir.join(format!("{:016x}.{EXTENSION}", key(&ctx)));
        let models = self.models.clone();
        self.writing = Some(std::thread::spawn(move || {
            let t0 = Instant::now();
            file::write(&path, &ctx, &models)?;
            Ok((Entry::open(path, &models[0])?, t0.elapsed().as_secs_f64()))
        }));
    }

    /// Wait for the file being written, if any.
    pub fn flush(&mut self) {
        self.settle(true);
    }

    /// Index a finished write (waiting for it with `wait`), delete the
    /// files it restores all of and keep within the budget.
    fn settle(&mut self, wait: bool) {
        let Some(writing) = self.writing.take_if(|w| wait || w.is_finished()) else { return };
        match writing.join() {
            Ok(Ok((new, secs))) => {
                eprintln!("prompt cache: saved {} tokens to {} ({}) in {secs:.2}s", new.len(), new.path.display(), format_bytes(new.bytes));
                let (replaced, kept) = std::mem::take(&mut self.entries).into_iter().partition(|e| e.path == new.path || new.restores(e));
                self.entries = kept;
                for e in replaced.into_iter().filter(|e| e.path != new.path) {
                    forget(&e.path, "");
                }
                self.entries.push(new);
            }
            Ok(Err(e)) => eprintln!("prompt cache: saving a context failed: {e}"),
            Err(_) => eprintln!("prompt cache: saving a context failed"),
        }
        self.evict();
    }

    /// Delete the least recently used files beyond the budget.
    fn evict(&mut self) {
        while self.bytes() > self.config.max_bytes {
            let oldest = self.entries.iter().enumerate().min_by_key(|(_, e)| e.used).map(|(i, _)| i).expect("files over budget");
            let e = self.entries.remove(oldest);
            forget(&e.path, "");
        }
    }
}

/// Name of the file of `ctx`: a hash of its tokens and images.
fn key(ctx: &SavedContext) -> u64 {
    let mut h = Fnv64::default();
    ctx.tokens.hash(&mut h);
    ctx.images.iter().for_each(|s| (s.start, s.patches.hash).hash(&mut h));
    h.finish()
}

/// Delete a file of the cache directory, telling why unless `why` is empty.
fn forget(path: &Path, why: &str) {
    if !why.is_empty() {
        eprintln!("prompt cache: removing {} ({why})", path.display());
    }
    std::fs::remove_file(path).ok();
}
