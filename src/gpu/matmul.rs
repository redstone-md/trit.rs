//! W2A8 (2-bit ternary weights × int8 activations) matrix products of one
//! token or a batch, with the shader in `w2a8.wgsl`.
//!
//! Device operands, all in the CPU kernels' own layouts:
//! * weights — the `Planar2` bytes (rows of whole 32-byte blocks), uploaded
//!   once per matrix ([`Gpu::upload`]);
//! * weight scales — `f32` tensor × block scale of every (row, block), or the
//!   tensor scale alone for matrices without block scales;
//! * activations — the int8 levels of [`QuantizedRows`] as they are (four
//!   per word), then the block scales, offsets and level sums in one buffer.
//!
//! Every call uploads the activations (`tokens × padded cols` bytes plus
//! `2 × tokens × blocks` floats) and reads back `tokens × rows` floats, after
//! one submission and one wait for all the products of a group
//! ([`Gpu::matmul_many`]).

use std::ops::Range;
use std::sync::mpsc;
use std::time::Duration;

use super::context::{bytes_of, Gpu, ROWS, TILE};
use crate::kernels::ternary::{QuantizedRows, RowOperands};
use crate::quant::{ActQuant, PackedTernary, TernaryLayout, PLANAR_BLOCK};
use crate::{Result, TritError};

/// A packed ternary matrix uploaded to the device.
pub struct W2a8Matrix {
    weights: wgpu::Buffer,
    scales: wgpu::Buffer,
    rows: usize,
    cols: usize,
    blocks: usize,
    /// One weight scale per (row, block), else one for the matrix.
    block_scaled: bool,
}

impl W2a8Matrix {
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Device memory held, in bytes.
    pub fn device_bytes(&self) -> u64 {
        self.weights.size() + self.scales.size()
    }
}

/// The activations of a run of tokens on the device.
struct Activations {
    levels: wgpu::Buffer,
    aux: wgpu::Buffer,
    tokens: usize,
    stride: usize,
    scale_stride: usize,
}

/// One dispatch's output, read back into product `job`.
struct Pass {
    job: usize,
    readback: wgpu::Buffer,
    len: usize,
}

impl Gpu {
    /// Upload a packed ternary matrix (any layout; `Planar2` is what the
    /// shader reads, so others are converted first). Fails for matrices
    /// beyond the device's buffer or dispatch limits.
    pub fn upload(&self, w: &PackedTernary) -> Result<W2a8Matrix> {
        let planar;
        let w = if w.layout() == TernaryLayout::Planar2 {
            w
        } else {
            planar = w.to_layout(TernaryLayout::Planar2);
            &planar
        };
        let (rows, cols, blocks) = (w.rows(), w.cols(), w.blocks());
        if rows == 0 || cols == 0 || rows.div_ceil(ROWS) > self.max_groups() || w.bytes().len() as u64 > self.max_binding() {
            return Err(TritError::config(format!("gpu: a {rows}×{cols} matrix is beyond the device limits")));
        }
        let block_scaled = w.block_scales().is_some();
        let scales: Vec<f32> =
            if block_scaled { (0..rows).flat_map(|r| (0..blocks).map(move |b| w.scale_of(r, b))).collect() } else { vec![w.scale()] };
        let storage = wgpu::BufferUsages::STORAGE;
        self.checked(|| {
            Ok(W2a8Matrix {
                weights: self.buffer("w2a8 weights", w.bytes(), storage),
                scales: self.buffer("w2a8 weight scales", bytes_of(&scales), storage),
                rows,
                cols,
                blocks,
                block_scaled,
            })
        })
    }

    /// `x · Wᵀ` as `[tokens, rows]` for an uploaded matrix `W`.
    pub fn matmul(&self, matrix: &W2a8Matrix, x: &QuantizedRows) -> Result<Vec<f32>> {
        Ok(self.matmul_many(&[(matrix, x)])?.pop().expect("one output per product"))
    }

    /// [`Gpu::matmul`] of several products with one submission and one wait
    /// (the q/k/v projections of a layer, the experts of a MoE layer).
    /// Consecutive products of the same activations upload them once.
    ///
    /// Every token is computed by the same code in the same order whatever
    /// its batch, so a token's outputs equal those of a batch of one, bit
    /// for bit. With one activation scale per token and none per weight
    /// block, the row sums are exact integers scaled as on the CPU, so the
    /// outputs equal the CPU kernels' too; with block scales the per-block
    /// `f32` terms are added in another order than on the CPU.
    pub fn matmul_many(&self, jobs: &[(&W2a8Matrix, &QuantizedRows)]) -> Result<Vec<Vec<f32>>> {
        if let Some((m, x)) = jobs.iter().find(|(m, x)| x.width != m.cols) {
            return Err(TritError::config(format!("gpu: {} activation columns for a {}×{} matrix", x.width, m.rows, m.cols)));
        }
        // One token chunking for all, within every buffer and dispatch limit.
        let chunk = jobs.iter().map(|(m, x)| self.max_tokens(m, x)).min().unwrap_or(1);
        self.checked(|| {
            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("w2a8") });
            let mut passes = Vec::new();
            let mut uploaded: Option<(&QuantizedRows, Vec<Activations>)> = None;
            for (job, &(matrix, x)) in jobs.iter().enumerate() {
                if !uploaded.as_ref().is_some_and(|(prev, _)| std::ptr::eq(*prev, x)) {
                    uploaded = Some((x, token_chunks(x.tokens(), chunk).map(|r| self.activations(x.operands(r))).collect()));
                }
                let (_, acts) = uploaded.as_ref().expect("uploaded above");
                let integer = x.mode() == ActQuant::Token && !matrix.block_scaled;
                passes.extend(acts.iter().map(|act| self.encode(&mut encoder, job, matrix, act, integer)));
            }
            self.queue.submit([encoder.finish()]);
            self.read(jobs, &passes)
        })
    }

    /// Most tokens of `x` one dispatch against `m` may take.
    fn max_tokens(&self, m: &W2a8Matrix, x: &QuantizedRows) -> usize {
        let ops = x.operands(0..0);
        let per_token = [m.rows * 4, ops.stride, (2 * ops.scale_stride + 1) * 4];
        let fit = per_token.iter().map(|&bytes| (self.max_binding() / bytes.max(1) as u64) as usize).min().unwrap_or(usize::MAX);
        fit.min(self.max_groups() * TILE).max(1)
    }

    /// Upload the activations of a run of tokens.
    fn activations(&self, ops: RowOperands) -> Activations {
        let aux: Vec<u32> = ops.scales.iter().chain(ops.offsets).map(|v| v.to_bits()).chain(ops.sums.iter().map(|&s| s as u32)).collect();
        Activations {
            levels: self.buffer("w2a8 activations", bytes_of(ops.levels), wgpu::BufferUsages::STORAGE),
            aux: self.buffer("w2a8 activation scales", bytes_of(&aux), wgpu::BufferUsages::STORAGE),
            tokens: ops.sums.len(),
            stride: ops.stride,
            scale_stride: ops.scale_stride,
        }
    }

    /// Record the dispatch of `act` against `m` and the copy of its outputs.
    fn encode(&self, encoder: &mut wgpu::CommandEncoder, job: usize, m: &W2a8Matrix, act: &Activations, integer: bool) -> Pass {
        let len = act.tokens * m.rows;
        let size = (len * 4) as u64;
        let buffer = |label, usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let out = buffer("w2a8 outputs", wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let readback = buffer("w2a8 readback", wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let scales = act.tokens * act.scale_stride;
        let (wscale_row, wscale_block) = if m.block_scaled { (m.blocks, 1) } else { (0, 0) };
        // `Params` of the shader, padded to 16-byte multiples.
        let params = [
            m.rows,
            m.blocks,
            act.tokens,
            act.stride / 16,
            act.scale_stride,
            scales,
            2 * scales,
            wscale_row,
            wscale_block,
            integer.into(),
            0,
            0,
        ]
        .map(|v| v as u32);
        let params = self.buffer("w2a8 params", bytes_of(&params), wgpu::BufferUsages::UNIFORM);
        let buffers = [&m.weights, &m.scales, &act.levels, &act.aux, &out, &params];
        let entries: Vec<wgpu::BindGroupEntry> =
            buffers.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        let bind =
            self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("w2a8"), layout: &self.layout, entries: &entries });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("w2a8"), timestamp_writes: None });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(m.rows.div_ceil(ROWS) as u32, act.tokens.div_ceil(TILE) as u32, 1);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, size);
        Pass { job, readback, len }
    }

    /// Wait for the submitted passes and gather their outputs per product.
    fn read(&self, jobs: &[(&W2a8Matrix, &QuantizedRows)], passes: &[Pass]) -> Result<Vec<Vec<f32>>> {
        let (tx, rx) = mpsc::channel();
        for pass in passes {
            let tx = tx.clone();
            pass.readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                tx.send(r.is_ok()).ok();
            });
        }
        drop(tx);
        let poll = |kind: wgpu::PollType| self.device.poll(kind).map(drop).map_err(|e| TritError::config(format!("gpu: poll failed: {e}")));
        poll(wgpu::PollType::wait_indefinitely())?;
        // A thread polling the same device can take these mappings and run
        // their callbacks after this wait returns: wait for every callback.
        for _ in passes {
            loop {
                match rx.recv_timeout(MAP_RETRY) {
                    Ok(true) => break,
                    Err(mpsc::RecvTimeoutError::Timeout) => poll(wgpu::PollType::Poll)?,
                    Ok(false) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                        return Err(TritError::config("gpu: an output buffer could not be mapped"))
                    }
                }
            }
        }
        let mut outs: Vec<Vec<f32>> = jobs.iter().map(|(m, x)| Vec::with_capacity(x.tokens() * m.rows)).collect();
        for pass in passes {
            let data = pass.readback.slice(..).get_mapped_range().map_err(|e| TritError::config(format!("gpu: readback failed: {e}")))?;
            outs[pass.job].extend(data.as_chunks::<4>().0.iter().take(pass.len).map(|c| f32::from_le_bytes(*c)));
            drop(data);
            pass.readback.unmap();
        }
        Ok(outs)
    }
}

/// How long to wait for a mapping callback before polling the device again.
const MAP_RETRY: Duration = Duration::from_millis(5);

/// Runs of at most `chunk` of `tokens` tokens.
fn token_chunks(tokens: usize, chunk: usize) -> impl Iterator<Item = Range<usize>> {
    (0..tokens).step_by(chunk).map(move |t| t..tokens.min(t + chunk))
}

const _: () = assert!(PLANAR_BLOCK.is_multiple_of(16), "activation rows are whole vec4<u32> words");
