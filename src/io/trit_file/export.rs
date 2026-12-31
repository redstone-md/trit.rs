//! Streaming `.trit` writer: [`export_trit`] and its options.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use super::{version_of, Header, TensorRecord, ALIGN, BLOCK_SCALES_SUFFIX, MAGIC, PREAMBLE};
use crate::dtype::DType;
use crate::models::names::{EMBED_TOKENS, EMBED_TOKENS_PER_LAYER, LM_HEAD, MTP};
use crate::models::vision_names::{POS_EMBED, VISUAL};
use crate::models::Transformer;
use crate::nn::names::WEIGHT;
use crate::nn::{join_path, Buffer, Module, ParamKind};
use crate::quant::{PackedTernary, Q8Matrix, TernaryLayout};
use crate::storage::{crc32, write_atomic, ByteStorage};
use crate::tokenizer::AnyTokenizer;
use crate::{bail, Result};

/// Options for [`export_trit`].
#[derive(Debug, Clone)]
pub struct ExportOptions {
    /// Storage type of dense tensors (embeddings, norms, adapters).
    pub dense_dtype: DType,
    /// Bit layout of ternary tensors.
    pub ternary_layout: TernaryLayout,
    /// Storage of the token embedding tables, the output head and the
    /// matrices of a multi-token prediction head when they are dense: `None`
    /// keeps them like other dense tensors, `Some(DType::Q8)` stores 8-bit
    /// codes (half the memory traffic of `f16`).
    pub head_dtype: Option<DType>,
    /// Storage of the vision tower's weight matrices: `None` keeps them like
    /// other dense tensors, `Some(DType::Q8)` stores 8-bit codes (half the
    /// memory and bandwidth of `f16`).
    pub vision_dtype: Option<DType>,
    pub metadata: BTreeMap<String, String>,
}

impl ExportOptions {
    /// Dense tensors are stored as `f16` unless requested otherwise.
    pub const DEFAULT_DENSE_DTYPE: DType = DType::F16;

    /// Check that `dtype` can store dense tensors: f16, bf16 or f32.
    pub fn check_dense_dtype(dtype: DType) -> Result<()> {
        if dtype.float_size().is_none() {
            bail!(Config, "dense tensors must be stored as f16, bf16 or f32, not {dtype}");
        }
        Ok(())
    }
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            dense_dtype: Self::DEFAULT_DENSE_DTYPE,
            ternary_layout: TernaryLayout::COMPUTE,
            head_dtype: None,
            vision_dtype: None,
            metadata: BTreeMap::new(),
        }
    }
}

/// Statistics of an export.
#[derive(Debug, Clone, Default)]
pub struct ExportSummary {
    pub ternary_tensors: usize,
    pub dense_tensors: usize,
    pub ternary_params: usize,
    pub dense_params: usize,
    pub file_bytes: u64,
}

/// One tensor waiting to be written.
/// Whether `name` is stored as 8-bit codes: an embedding table (per-layer
/// inputs' included), output head
/// or prediction-head matrix with `head_dtype` q8, or a vision-tower weight
/// with `vision_dtype` q8.
fn q8_head(name: &str, opts: &ExportOptions) -> bool {
    let is_head = [EMBED_TOKENS, EMBED_TOKENS_PER_LAYER, LM_HEAD].iter().any(|h| name == join_path(h, WEIGHT))
        || name.starts_with(&format!("{MTP}."));
    let is_vision = name.starts_with(&format!("{VISUAL}.")) && name.ends_with(&format!(".{WEIGHT}")) && !name.contains(POS_EMBED);
    (is_head && opts.head_dtype == Some(DType::Q8)) || (is_vision && opts.vision_dtype == Some(DType::Q8))
}

/// One output tensor described analytically — everything except the CRC,
/// which the streaming writer fills in once the bytes exist.
struct Out {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    scale: Option<f32>,
    nbytes: u64,
}

impl Out {
    fn new(name: String, dtype: DType, shape: Vec<usize>, scale: Option<f32>, nbytes: usize) -> Self {
        Self { name, dtype, shape, scale, nbytes: nbytes as u64 }
    }
}

/// One encoding unit: outputs of a job encode together (the 8-bit codes and
/// their scales come out of one quantization), but file order and sizes are
/// fixed before any encoding starts.
struct Job {
    outs: Vec<Out>,
    encode: Box<dyn FnOnce() -> Result<Vec<ByteStorage>>>,
}

/// Write `model` as a packed `.trit` file. Latent ternary weights are
/// quantised as the forward pass quantises them, with one scale per tensor
/// ([`PackedTernary::from_latent`]), so that the file computes as the model
/// does; already packed weights are copied verbatim.
///
/// Streaming: tensor bytes are encoded and written one job at a time and
/// dropped immediately, so peak memory is the resident model plus the largest
/// single tensor rather than plus the whole output file. This is possible
/// because every record's size is a pure function of shape and dtype: offsets
/// are assigned analytically, the header reservation uses maximum-width CRC
/// placeholders, and the real header — never larger — is patched in
/// space-padded after the last payload lands.
pub fn export_trit(
    path: impl AsRef<Path>,
    model: &Transformer,
    tokenizer: Option<&AnyTokenizer>,
    opts: &ExportOptions,
) -> Result<ExportSummary> {
    ExportOptions::check_dense_dtype(opts.dense_dtype)?;
    if model.config().ngrams.is_some() {
        bail!(
            Config,
            "the table of n-gram embeddings is read from the model file itself and .trit files do not hold it; run the GGUF itself"
        );
    }
    let mut summary = ExportSummary::default();
    let mut jobs: Vec<Job> = Vec::new();
    let dense_dtype = opts.dense_dtype;

    let packed_job = |name: String, packed: PackedTernary| -> Job {
        let mut outs = vec![Out::new(
            name.clone(),
            packed.layout().dtype(),
            vec![packed.rows(), packed.cols()],
            Some(packed.scale()),
            packed.storage().len(),
        )];
        if let Some(s) = packed.block_scales() {
            outs.push(Out::new(format!("{name}{BLOCK_SCALES_SUFFIX}"), DType::F16, vec![packed.rows(), packed.blocks()], None, s.len()));
        }
        Job {
            outs,
            encode: Box::new(move || {
                let mut v = vec![packed.storage().clone()];
                if let Some(s) = packed.block_scales() {
                    v.push(s.clone());
                }
                Ok(v)
            }),
        }
    };
    let q8_outs = |name: &str, rows: usize, cols: usize| -> Vec<Out> {
        let blocks = Q8Matrix::blocks_of(cols);
        vec![
            Out::new(name.to_string(), DType::Q8, vec![rows, cols], None, rows * cols),
            Out::new(format!("{name}{BLOCK_SCALES_SUFFIX}"), DType::F16, vec![rows, blocks], None, rows * blocks * 2),
        ]
    };

    for p in model.named_params() {
        let t = p.tensor;
        match p.kind {
            ParamKind::Ternary => {
                summary.ternary_tensors += 1;
                summary.ternary_params += t.numel();
                let packed = PackedTernary::from_latent(&t, opts.ternary_layout).map_err(|e| e.at(p.name.as_ref()))?;
                jobs.push(packed_job(p.name, packed));
            }
            ParamKind::Dense => {
                summary.dense_tensors += 1;
                summary.dense_params += t.numel();
                let q8_head = t.ndim() == 2 && q8_head(&p.name, opts);
                if q8_head {
                    let (rows, cols) = (t.size(0), t.size(-1));
                    let outs = q8_outs(&p.name, rows, cols);
                    jobs.push(Job {
                        outs,
                        encode: Box::new(move || {
                            let data = t.data();
                            let q = Q8Matrix::quantize_rows(rows, cols, |r, out| out.copy_from_slice(&data[r * cols..(r + 1) * cols]));
                            Ok(vec![q.codes().clone(), q.scales().clone()])
                        }),
                    });
                    continue;
                }
                let nbytes = t.numel() * opts.dense_dtype.float_size().expect("a float type");
                jobs.push(Job {
                    outs: vec![Out::new(p.name, opts.dense_dtype, t.dims().to_vec(), None, nbytes)],
                    encode: Box::new(move || Ok(vec![ByteStorage::owned(dense_dtype.encode_f32(&t.data())?)])),
                });
            }
        }
    }
    for (name, buffer) in model.named_buffers() {
        let buffer = match buffer {
            // K-quants of 4 to 6 bits become 8-bit matrices.
            Buffer::Codebook(c) if c.codebook().is_linear() => {
                Buffer::Q8(Arc::new(Q8Matrix::quantize_rows(c.rows(), c.cols(), |r, out| c.row_f32(r, out))))
            }
            other => other,
        };
        match buffer {
            Buffer::Packed(packed) => {
                summary.ternary_tensors += 1;
                summary.ternary_params += packed.numel();
                jobs.push(packed_job(name, packed.to_layout(opts.ternary_layout)));
            }
            Buffer::Codebook(_) => bail!(
                Config,
                "'{name}' is stored in one of ggml's codebook encodings (iq2, iq3, iq4), which .trit files do not hold; run the GGUF itself"
            ),
            Buffer::Q8(q) => {
                summary.dense_tensors += 1;
                summary.dense_params += q.numel();
                match opts.head_dtype {
                    Some(DType::Q8) | None => {
                        let outs = q8_outs(&name, q.rows(), q.cols());
                        jobs.push(Job { outs, encode: Box::new(move || Ok(vec![q.codes().clone(), q.scales().clone()])) });
                    }
                    Some(dtype) if dtype.float_size().is_none() => bail!(Config, "{dtype} is not a storage type for '{name}'"),
                    Some(dtype) => {
                        let nbytes = q.numel() * dtype.float_size().unwrap();
                        jobs.push(Job {
                            outs: vec![Out::new(name, dtype, vec![q.rows(), q.cols()], None, nbytes)],
                            encode: Box::new(move || Ok(vec![ByteStorage::owned(dtype.encode_f32(&q.to_f32())?)])),
                        });
                    }
                }
            }
            Buffer::Half(h) => {
                summary.dense_tensors += 1;
                summary.dense_params += h.numel();
                if q8_head(&name, opts) {
                    let (rows, cols) = (h.rows(), h.cols());
                    let outs = q8_outs(&name, rows, cols);
                    jobs.push(Job {
                        outs,
                        encode: Box::new(move || {
                            let q = Q8Matrix::quantize_rows(rows, cols, |r, out| h.row_f32(r, out));
                            Ok(vec![q.codes().clone(), q.scales().clone()])
                        }),
                    });
                    continue;
                }
                let nbytes = h.numel() * opts.dense_dtype.float_size().expect("a float type");
                let passthrough = h.dtype() == opts.dense_dtype;
                jobs.push(Job {
                    outs: vec![Out::new(name, opts.dense_dtype, vec![h.rows(), h.cols()], None, nbytes)],
                    encode: Box::new(move || {
                        if passthrough {
                            Ok(vec![h.storage().clone()])
                        } else {
                            Ok(vec![ByteStorage::owned(dense_dtype.encode_f32(&h.to_f32())?)])
                        }
                    }),
                });
            }
        }
    }

    // ── offsets analytically, worst-case header reservation ─────────────
    let mut names = Vec::new();
    let mut records = Vec::new();
    let mut offset = 0u64;
    for job in &jobs {
        for out in &job.outs {
            names.push(out.name.clone());
            records.push(TensorRecord {
                dtype: out.dtype,
                shape: out.shape.clone(),
                offset,
                nbytes: out.nbytes,
                scale: out.scale,
                crc32: Some(u32::MAX),
            });
            offset = (offset + out.nbytes).next_multiple_of(ALIGN as u64);
        }
    }
    let tokenizer = tokenizer.map(serde_json::to_value).transpose()?;
    let header_json = |records: &[TensorRecord]| {
        serde_json::to_vec(&Header {
            config: model.config().clone(),
            tokenizer: tokenizer.clone(),
            tensors: names.iter().cloned().zip(records.iter().cloned()).collect(),
            metadata: opts.metadata.clone(),
        })
    };
    let header_cap = header_json(&records)?.len();

    // ── stream: encode one job, write it, drop the bytes ────────────────
    let mut written = 0usize;
    let mut write_err = None;
    let path = path.as_ref();
    write_atomic(path, |w| {
        let pad_block = |w: &mut BufWriter<File>, parts: &[&[u8]], written: &mut usize| -> Result<()> {
            for part in parts {
                w.write_all(part)?;
                *written += part.len();
            }
            let pad = written.next_multiple_of(ALIGN) - *written;
            w.write_all(&vec![0u8; pad])?;
            *written += pad;
            Ok(())
        };
        let reservation = vec![0u8; header_cap];
        pad_block(w, &[MAGIC, &version_of(model.config()).to_le_bytes(), &(header_cap as u64).to_le_bytes(), &reservation], &mut written)?;
        drop(reservation);
        let mut next = 0usize;
        for job in jobs {
            let encoded = match (job.encode)() {
                Ok(e) => e,
                Err(e) => {
                    write_err = Some(e);
                    return Ok(());
                }
            };
            assert_eq!(encoded.len(), job.outs.len(), "encoding produced a different number of payloads than analysis");
            for (bytes, out) in encoded.iter().zip(&job.outs) {
                assert_eq!(bytes.len() as u64, out.nbytes, "encoded size of '{}' differs from the analytic size", out.name);
                records[next].crc32 = Some(crc32(bytes));
                next += 1;
                if let Err(e) = pad_block(w, &[bytes], &mut written) {
                    write_err = Some(e);
                    return Ok(());
                }
            }
        }
        Ok(())
    })?;
    if let Some(e) = write_err {
        return Err(e);
    }
    // Patch the real header into the reservation with a fresh handle: mixing
    // seeks around a large BufWriter stream inside the closure is fragile, so
    // the atomic rename completes first and the patch lands on the final file.
    // Space padding is valid trailing JSON whitespace; the length prefix is
    // fixed, so the file layout never changes.
    let real = header_json(&records)?;
    assert!(real.len() <= header_cap, "header grew past its reservation");
    use std::io::{Seek, SeekFrom};
    let mut file = std::fs::OpenOptions::new().write(true).open(path)?;
    file.seek(SeekFrom::Start(PREAMBLE as u64))?;
    file.write_all(&real)?;
    file.write_all(&vec![b' '; header_cap - real.len()])?;
    file.flush()?;
    summary.file_bytes = written as u64;
    Ok(summary)
}
