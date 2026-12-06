//! W2A8 (2-bit ternary weights × int8 activations) GEMV in WGSL.
//!
//! The shader reproduces the block-scaled CPU kernel exactly: every 128-wide
//! block of a row contributes `sw·(sx·Σ code·q − o)` where `code ∈ {0,1,2}`
//! is the packed `w+1` level and `o = sx·Σ q` folds away the `+1` offset of
//! the codes. Each workgroup computes one output row; its 64 invocations
//! split the row's blocks, accumulate the float contribution of whole blocks
//! (so no cross-block reduction ordering issues exist) and tree-reduce in
//! workgroup memory. Activations are uploaded widened to i32 — a few KiB per
//! token, not worth byte-packing tricks in v1 — while the weights, the only
//! bandwidth-critical operand, stay in their packed two-bit form.

use std::sync::Arc;

use wgpu::util::DeviceExt;

use crate::{Result, TritError};

const SHADER: &str = r"
struct Params {
    blocks: u32,
    row_stride_bytes: u32,
    scale_stride: u32,
    rows: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> wscales: array<f32>;
@group(0) @binding(2) var<storage, read> act: array<i32>;
@group(0) @binding(3) var<storage, read> ascales: array<f32>;
@group(0) @binding(4) var<storage, read> aoffsets: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
@group(0) @binding(6) var<uniform> params: Params;

var<workgroup> partial: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let row = wid.x;
    var acc = 0.0;
    var b = lid;
    loop {
        if b >= params.blocks { break; }
        var isum = 0;
        let row_base = row * params.row_stride_bytes;
        let block_byte = row_base + b * 32u;
        for (var j = 0u; j < 32u; j = j + 1u) {
            let byte_addr = block_byte + j;
            let word = weights[byte_addr / 4u];
            let byte = (word >> ((byte_addr % 4u) * 8u)) & 0xffu;
            for (var p = 0u; p < 4u; p = p + 1u) {
                let code = (byte >> (p * 2u)) & 3u;
                let idx = b * 128u + j + p * 32u;
                isum = isum + i32(code) * act[idx];
            }
        }
        acc = acc + wscales[row * params.scale_stride + b] * (ascales[b] * f32(isum) - aoffsets[b]);
        b = b + 64u;
    }
    partial[lid] = acc;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if stride == 0u { break; }
        if lid < stride {
            partial[lid] = partial[lid] + partial[lid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if lid == 0u {
        out[row] = partial[0];
    }
}
";

/// A shared GPU context: device, queue and the compiled W2A8 pipeline.
/// Construction is a few hundred milliseconds; make one per process
/// (or per model) and share it through `Arc`.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

/// A packed ternary matrix uploaded to the device: the `Planar2` bytes and
/// the per-block weight scales, in the same layout the CPU kernels use.
pub struct W2a8Matrix {
    weights: wgpu::Buffer,
    scales: wgpu::Buffer,
    rows: usize,
    blocks: usize,
    row_stride_bytes: usize,
}

impl Gpu {
    /// A GPU context over the first compute-capable adapter, or `None` on
    /// machines without one (the CPU kernels are the unconditional fallback).
    pub fn try_new() -> Option<Arc<Self>> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("w2a8"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let storage = |ty: wgpu::BufferBindingType, i: u32| wgpu::BindGroupLayoutEntry {
            binding: i,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("w2a8"),
            entries: &[
                storage(wgpu::BufferBindingType::Storage { read_only: true }, 0),
                storage(wgpu::BufferBindingType::Storage { read_only: true }, 1),
                storage(wgpu::BufferBindingType::Storage { read_only: true }, 2),
                storage(wgpu::BufferBindingType::Storage { read_only: true }, 3),
                storage(wgpu::BufferBindingType::Storage { read_only: true }, 4),
                storage(wgpu::BufferBindingType::Storage { read_only: false }, 5),
                storage(wgpu::BufferBindingType::Uniform, 6),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("w2a8"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("w2a8"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Some(Arc::new(Self { device, queue, pipeline, layout }))
    }

    /// Upload a packed matrix: `bytes` are the `Planar2` rows (padded to whole
    /// 32-byte blocks), `scales` the f16 weight scale of every (row, block) as
    /// stored in `.trit` files — decoded to f32 on upload, since the shader
    /// arithmetic is f32.
    pub fn upload(&self, bytes: &[u8], scales: &[u8], rows: usize, cols: usize) -> W2a8Matrix {
        let blocks = cols / 128;
        let row_stride_bytes = blocks * 32;
        debug_assert_eq!(bytes.len(), rows * row_stride_bytes);
        debug_assert_eq!(scales.len(), rows * blocks * 2);
        let scales_f32: Vec<f32> = scales
            .chunks_exact(2)
            .map(|c| crate::dtype::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        W2a8Matrix {
            weights: self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("w2a8 weights"),
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE,
            }),
            scales: self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("w2a8 weight scales"),
                contents: bytemuck_cast(&scales_f32),
                usage: wgpu::BufferUsages::STORAGE,
            }),
            rows,
            blocks,
            row_stride_bytes,
        }
    }

    /// `matrix × q` for the int8 levels `q` of one token with their per-block
    /// scales and offsets (see the module docs for the exact arithmetic).
    pub fn matvec(&self, matrix: &W2a8Matrix, q: &[i8], ascales: &[f32], aoffsets: &[f32]) -> Result<Vec<f32>> {
        let blocks = matrix.blocks;
        if q.len() < blocks * 128 || ascales.len() < blocks || aoffsets.len() < blocks {
            return Err(TritError::config(format!(
                "matvec operands too small: {} levels, {} scales, {} offsets for {blocks} blocks",
                q.len(),
                ascales.len(),
                aoffsets.len()
            )));
        }
        let act: Vec<i32> = q[..blocks * 128].iter().map(|&v| v as i32).collect();
        let act_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w2a8 activations"),
            contents: bytemuck_cast(&act),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ascale_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w2a8 act scales"),
            contents: bytemuck_cast(&ascales[..blocks]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let aoff_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w2a8 act offsets"),
            contents: bytemuck_cast(&aoffsets[..blocks]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_bytes = (matrix.rows * 4) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w2a8 out"),
            size: out_bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w2a8 readback"),
            size: out_bytes.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params: [u32; 4] = [blocks as u32, matrix.row_stride_bytes as u32, blocks as u32, matrix.rows as u32];
        let param_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w2a8 params"),
            contents: bytemuck_cast(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("w2a8"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: matrix.weights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: matrix.scales.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: act_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ascale_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: aoff_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: out_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: param_buf.as_entire_binding() },
            ],
        });
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("w2a8") });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("w2a8"), timestamp_writes: None });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(matrix.rows as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &readback, 0, out_bytes);
        self.queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| ());
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| TritError::config(format!("gpu poll failed: {e}")))?;
        let data = slice.get_mapped_range().map_err(|e| TritError::config(format!("gpu readback failed: {e}")))?;
        let out: Vec<f32> = data
            .chunks_exact(4)
            .take(matrix.rows)
            .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
            .collect();
        drop(data);
        readback.unmap();
        Ok(out)
    }
}

/// Reinterpret a `Vec` of plain data as bytes (the numerics types here are
/// all little-endian POD; avoids a bytemuck dependency for two call sites).
fn bytemuck_cast<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
