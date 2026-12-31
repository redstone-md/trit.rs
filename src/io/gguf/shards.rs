//! The files of a GGUF model: one, or several as llama.cpp's `gguf-split`
//! writes them (`<name>-00001-of-00004.gguf`, …). The metadata is in the
//! first; every file lists the tensors it holds.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::meta::{Cursor, MetaValue};
use super::tensor::{settle_q2_blocks, TensorInfo};
use super::MAGIC;
use crate::storage::MappedFile;
use crate::Result;

const DEFAULT_ALIGNMENT: usize = 32;
/// Most files of one model: `gguf-split` numbers them with five digits.
const MAX_SHARDS: usize = 99_999;

/// One file and where the data of its tensors starts.
pub(super) struct Shard {
    pub(super) file: MappedFile,
    pub(super) data_start: usize,
}

/// What the header of a file holds, and where its data starts.
type Header = (BTreeMap<String, MetaValue>, BTreeMap<String, TensorInfo>, usize);

/// The files of a model with the metadata of the first and the tensors of all.
pub(super) struct Shards {
    pub(super) files: Vec<Shard>,
    pub(super) metadata: BTreeMap<String, MetaValue>,
    pub(super) tensors: BTreeMap<String, TensorInfo>,
}

impl Shards {
    pub(super) fn open(path: &Path) -> Result<Self> {
        let first = MappedFile::open(path)?;
        let (metadata, mut tensors, data_start) = read_header(&first, 0)?;
        let split = |key: &str| metadata.get(key).and_then(MetaValue::as_u64).map(|n| n as usize);
        let count = split("split.count").unwrap_or(1).max(1);
        if count == 1 {
            return Ok(Self { files: vec![Shard { file: first, data_start }], metadata, tensors });
        }
        let paths = (count <= MAX_SHARDS && split("split.no") == Some(0)).then(|| shard_paths(path, count)).flatten();
        let paths = paths.ok_or_else(|| {
            first.error(format!(
                "one of the {count} files of a split model; open the first, named '…-00001-of-{count:05}.gguf', beside the others"
            ))
        })?;
        let mut files = Vec::with_capacity(count);
        for (i, file) in MappedFile::open_all(&paths)?.into_iter().enumerate() {
            if i == 0 {
                files.push(Shard { file, data_start });
                continue;
            }
            let (own, more, data_start) = read_header(&file, i)?;
            let number = |key: &str| own.get(key).and_then(MetaValue::as_u64);
            if (number("split.no"), number("split.count")) != (Some(i as u64), Some(count as u64)) {
                return Err(file.error(format!("not file {} of {count} of the model at {}", i + 1, path.display())));
            }
            for (name, t) in more {
                if tensors.contains_key(&name) {
                    return Err(file.error(format!("tensor '{name}' is in another file of the model too")));
                }
                tensors.insert(name, t);
            }
            files.push(Shard { file, data_start });
        }
        if split("split.tensors.count").is_some_and(|n| n != tensors.len()) {
            return Err(files[0].file.error(format!("the {count} files hold {} tensors, not as many as they should", tensors.len())));
        }
        Ok(Self { files, metadata, tensors })
    }
}

/// The paths of all `count` files, given that of the first.
fn shard_paths(first: &Path, count: usize) -> Option<Vec<PathBuf>> {
    let stem = first.file_name()?.to_str()?.strip_suffix(&format!("-00001-of-{count:05}.gguf"))?;
    Some((1..=count).map(|i| first.with_file_name(format!("{stem}-{i:05}-of-{count:05}.gguf"))).collect())
}

/// The header of `file`, the `shard`-th of its model.
fn read_header(file: &MappedFile, shard: usize) -> Result<Header> {
    let mut c = Cursor::new(file);
    if c.take(4)? != MAGIC {
        return Err(file.error("not a GGUF file"));
    }
    let version = c.u32()?;
    if !(2..=3).contains(&version) {
        return Err(file.error(format!("unsupported GGUF version {version}")));
    }
    let tensor_count = c.u64()? as usize;
    let kv_count = c.u64()? as usize;
    let mut metadata = BTreeMap::new();
    for _ in 0..kv_count {
        let key = c.string()?;
        let ty = c.u32()?;
        metadata.insert(key, c.value(ty)?);
    }
    let mut tensors = BTreeMap::new();
    for _ in 0..tensor_count {
        let name = c.string()?;
        let nd = c.u32()? as usize;
        if nd == 0 || nd > 4 {
            return Err(file.error(format!("tensor '{name}' has invalid rank {nd}")));
        }
        let mut dims = Vec::with_capacity(nd);
        for _ in 0..nd {
            dims.push(c.u64()? as usize);
        }
        let ty = c.u32()?;
        let offset = c.u64()? as usize;
        tensors.insert(name, TensorInfo { dims, ty, offset, shard });
    }
    let alignment = metadata.get("general.alignment").and_then(MetaValue::as_u64).map_or(DEFAULT_ALIGNMENT, |x| x as usize);
    if alignment == 0 || alignment > 4096 {
        return Err(file.error(format!("invalid GGUF alignment {alignment}")));
    }
    let data_start = c.pos.next_multiple_of(alignment);
    settle_q2_blocks(&mut tensors, file.len().saturating_sub(data_start), alignment).map_err(|e| file.error(e))?;
    Ok((metadata, tensors, data_start))
}
