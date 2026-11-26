//! The file of a saved context (`.ctx`).
//!
//! ```text
//! 0       4  magic "TCTX"
//! 4       4  version (u32 LE) = 1
//! 8       …  blocks: keys and values of up to 256 positions each, then the
//!            recurrent states of each checkpoint; then the same for the
//!            draft model's context, if any
//! …       N  JSON header: per model (the model, then its draft) its
//!            fingerprint, the tokens, images, cache layout and the offset,
//!            size and CRC-32 of every block
//! end-24  8  header offset (u64 LE)
//! end-16  8  header length (u64 LE)
//! end-8   4  CRC-32 of the header
//! end-4   4  magic "TCTX"
//! ```
//!
//! The header comes last, so that blocks stream to disk as they are
//! produced. Restoring a prefix reads and checks only the blocks it needs:
//! those of its positions, and of two checkpoints (the first one, the end
//! of the shared system prompt, and the one it resumes from).

use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::context::SavedContext;
use crate::image::ImagePatches;
use crate::inference::multimodal::reusable_prefix;
use crate::inference::ImageSpan;
use crate::models::{CacheShape, CacheState, StateLayout};
use crate::storage::{crc32, write_atomic, MappedFile};
use crate::{bail, Result};

/// Extension of context files.
pub(super) const EXTENSION: &str = "ctx";
const MAGIC: &[u8; 4] = b"TCTX";
const VERSION: u32 = 1;
const PREAMBLE: usize = 8;
const FOOTER: usize = 24;
/// Positions per block of keys and values.
const ROWS_PER_BLOCK: usize = 256;

/// Where a block is and its checksum.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Block {
    offset: u64,
    len: u64,
    crc32: u32,
}

/// An image of a saved context (its pixels are not needed again).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ImageRecord {
    start: usize,
    grid_h: usize,
    grid_w: usize,
    merge: usize,
    hash: u64,
}

/// The model a context was computed by, as far as a saved context must match it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ModelKey {
    /// [`crate::models::Transformer::fingerprint`].
    pub fingerprint: u64,
    pub shape: CacheShape,
}

/// The header's record of one model's saved context.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Record {
    model: u64,
    pub tokens: Vec<u32>,
    images: Vec<ImageRecord>,
    layout: StateLayout,
    rows: Vec<Block>,
    checkpoints: Vec<Block>,
    draft: Option<Box<Record>>,
}

impl Record {
    pub fn matches(&self, model: &ModelKey) -> bool {
        self.model == model.fingerprint && self.layout.shape == model.shape
    }

    /// Whether the parts agree with each other (for the draft part too).
    fn is_consistent(&self) -> bool {
        let l = &self.layout;
        self.tokens.len() == l.len
            && self.rows.len() == l.len.div_ceil(ROWS_PER_BLOCK)
            && self.checkpoints.len() == l.checkpoints.len()
            && l.checkpoints.windows(2).all(|w| w[0] < w[1])
            && l.checkpoints.last().is_none_or(|&at| at <= l.len)
            && self.images.iter().all(|i| i.merge > 0 && i.start + i.grid_h * i.grid_w / (i.merge * i.merge) <= l.len)
            && self.draft.as_ref().is_none_or(|d| d.is_consistent())
    }

    /// The images, as spans of the tokens.
    pub fn images(&self) -> Vec<ImageSpan> {
        self.images
            .iter()
            .map(|i| ImageSpan {
                start: i.start,
                patches: Arc::new(ImagePatches { pixels: Vec::new(), grid_h: i.grid_h, grid_w: i.grid_w, merge: i.merge, hash: i.hash }),
            })
            .collect()
    }

    /// See [`SavedContext::reusable`].
    pub fn reusable(&self, ids: &[u32], images: &[ImageSpan]) -> usize {
        reusable_prefix(&self.tokens, &self.images(), ids, images, |n| self.layout.reachable(n))
    }
}

/// Write `ctx` (computed by `models[0]`, its draft part by `models[1]`) to
/// `path` through a temporary file, returning the header's record.
pub(super) fn write(path: &Path, ctx: &SavedContext, models: &[ModelKey]) -> Result<Record> {
    let mut record = None;
    write_atomic(path, |w| {
        w.write_all(MAGIC)?;
        w.write_all(&VERSION.to_le_bytes())?;
        let mut at = PREAMBLE as u64;
        let mut block = |w: &mut dyn Write, bytes: &[u8]| -> Result<Block> {
            w.write_all(bytes)?;
            let b = Block { offset: at, len: bytes.len() as u64, crc32: crc32(bytes) };
            at += b.len;
            Ok(b)
        };
        let r = write_record(w, &mut block, ctx, models)?;
        let header = serde_json::to_vec(&r)?;
        w.write_all(&header)?;
        w.write_all(&at.to_le_bytes())?;
        w.write_all(&(header.len() as u64).to_le_bytes())?;
        w.write_all(&crc32(&header).to_le_bytes())?;
        w.write_all(MAGIC)?;
        record = Some(r);
        Ok(())
    })?;
    Ok(record.expect("written"))
}

fn write_record(
    w: &mut dyn Write,
    block: &mut impl FnMut(&mut dyn Write, &[u8]) -> Result<Block>,
    ctx: &SavedContext,
    models: &[ModelKey],
) -> Result<Record> {
    let cache = &ctx.cache;
    let rows = (0..cache.len()).step_by(ROWS_PER_BLOCK).map(|s| block(w, &cache.rows(s..(s + ROWS_PER_BLOCK).min(cache.len()))));
    let rows = rows.collect::<Result<Vec<_>>>()?;
    let checkpoints = (0..cache.checkpoints().count()).map(|i| block(w, &cache.checkpoint_bytes(i))).collect::<Result<Vec<_>>>()?;
    let draft = match (&ctx.draft, models.get(1)) {
        (Some(d), Some(_)) => Some(Box::new(write_record(w, block, d, &models[1..])?)),
        _ => None,
    };
    let images = ctx.images.iter().map(|s| {
        let p = &s.patches;
        ImageRecord { start: s.start, grid_h: p.grid_h, grid_w: p.grid_w, merge: p.merge, hash: p.hash }
    });
    Ok(Record {
        model: models[0].fingerprint,
        tokens: ctx.tokens.clone(),
        images: images.collect(),
        layout: cache.layout(),
        rows,
        checkpoints,
        draft,
    })
}

/// An opened context file whose header was checked.
pub(super) struct ContextFile {
    file: MappedFile,
    pub record: Record,
}

impl ContextFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = MappedFile::open(path)?;
        let map = file.bytes();
        if map.len() < PREAMBLE + FOOTER || &map[..4] != MAGIC || &map[map.len() - 4..] != MAGIC {
            return Err(file.error("not a saved context"));
        }
        let version = u32::from_le_bytes(map[4..8].try_into().expect("4 bytes"));
        if version != VERSION {
            return Err(file.error(format!("unsupported version {version} (expected {VERSION})")));
        }
        let footer = &map[map.len() - FOOTER..];
        let word = |i: usize| u64::from_le_bytes(footer[8 * i..8 * i + 8].try_into().expect("8 bytes")) as usize;
        let (offset, len) = (word(0), word(1));
        let crc = u32::from_le_bytes(footer[16..20].try_into().expect("4 bytes"));
        let header = offset.checked_add(len).filter(|&end| end <= map.len() - FOOTER).map(|end| &map[offset..end]);
        let header = header.ok_or_else(|| file.error("header out of bounds"))?;
        if crc32(header) != crc {
            return Err(file.error("header checksum mismatch"));
        }
        let record: Record = serde_json::from_slice(header)?;
        if !record.is_consistent() {
            return Err(file.error("inconsistent header"));
        }
        Ok(Self { file, record })
    }

    /// The longest prefix of a prompt `ids` with `images` the file holds
    /// for `models` (the model, then its draft, whose part is left out
    /// unless it matches). Fails on a checksum mismatch, or when the
    /// context was saved for another model or cache type.
    pub fn read(&self, ids: &[u32], images: &[ImageSpan], models: &[ModelKey]) -> Result<SavedContext> {
        self.read_record(&self.record, ids, images, models)
    }

    fn read_record(&self, record: &Record, ids: &[u32], images: &[ImageSpan], models: &[ModelKey]) -> Result<SavedContext> {
        if !record.matches(&models[0]) {
            return Err(self.file.error("saved by another model or with another cache type"));
        }
        let (layout, keep) = (&record.layout, record.reusable(ids, images));
        let mut cache = CacheState::empty(layout.shape.clone());
        for (b, block) in record.rows.iter().enumerate().take(keep.div_ceil(ROWS_PER_BLOCK)) {
            let start = b * ROWS_PER_BLOCK;
            let count = ROWS_PER_BLOCK.min(layout.len - start);
            cache.push_rows(self.block(block)?, count, count.min(keep - start))?;
        }
        // Recurrent states: of the first checkpoint and of the one resumed
        // from; empty for attention-only models, which keep them all.
        let linear = layout.shape.linear_layers > 0;
        for (i, &at) in layout.checkpoints.iter().enumerate() {
            if at <= keep && (!linear || i == 0 || at == keep) {
                cache.push_checkpoint(at, self.block(&record.checkpoints[i])?)?;
            }
        }
        cache.set_rope_marks(layout.rope_marks.iter().copied().filter(|&(at, _)| at <= keep).collect());
        let draft = match (&record.draft, models.get(1)) {
            // The draft model reads no images.
            (Some(d), Some(m)) if d.matches(m) => Some(Box::new(self.read_record(d, ids, &[], &models[1..])?)),
            _ => None,
        };
        let images = record.images().into_iter().filter(|s| s.end() <= keep).collect();
        Ok(SavedContext { tokens: record.tokens[..keep].to_vec(), images, cache, draft })
    }

    /// The bytes of `block`, checked.
    fn block(&self, block: &Block) -> Result<&[u8]> {
        let (start, len) = (block.offset as usize, block.len as usize);
        let Some(bytes) = start.checked_add(len).and_then(|end| self.file.bytes().get(start..end)) else {
            bail!(Format, "a block of {len} bytes at {start} is out of bounds");
        };
        if crc32(bytes) != block.crc32 {
            return Err(self.file.error(format!("checksum mismatch in the block at {start}")));
        }
        Ok(bytes)
    }
}
