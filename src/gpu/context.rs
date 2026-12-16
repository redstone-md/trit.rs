//! The GPU context: the chosen adapter, its device and queue, the compiled
//! W2A8 pipeline, and the error handling around device work.

use std::sync::Arc;

use wgpu::util::DeviceExt;

use crate::{Result, TritError};

/// Rows per workgroup of the W2A8 shader.
pub(super) const ROWS: usize = 8;
/// Invocations sharing one row (each takes every `LANES`-th block).
pub(super) const LANES: usize = 8;
/// Tokens per workgroup: each decoded weight block is reused this many times.
pub(super) const TILE: usize = 8;

/// A shared GPU context: device, queue and the compiled W2A8 pipeline.
/// Construction is a few hundred milliseconds; make one per process
/// (or per model) and share it through `Arc`.
pub struct Gpu {
    pub(super) device: wgpu::Device,
    pub(super) queue: wgpu::Queue,
    pub(super) pipeline: wgpu::ComputePipeline,
    pub(super) layout: wgpu::BindGroupLayout,
    info: wgpu::AdapterInfo,
}

impl Gpu {
    /// A GPU context over the best compute-capable adapter — a discrete GPU
    /// before an integrated one, a software rasteriser (llvmpipe/lavapipe,
    /// WARP) only when there is nothing else — or `None` on machines without
    /// any (the CPU kernels are the unconditional fallback).
    pub fn try_new() -> Option<Arc<Self>> {
        Self::best(true)
    }

    /// [`Gpu::try_new`] without software rasterisers: they run the shader
    /// correctly but on the CPU, far slower than the native CPU kernels.
    pub fn hardware() -> Option<Arc<Self>> {
        Self::best(false)
    }

    fn best(software: bool) -> Option<Arc<Self>> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let rank = |t: wgpu::DeviceType| match t {
            wgpu::DeviceType::DiscreteGpu => 4,
            wgpu::DeviceType::IntegratedGpu => 3,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 1,
            wgpu::DeviceType::Cpu => 0,
        };
        let adapter = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()))
            .into_iter()
            .filter(|a| a.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS))
            .filter(|a| software || a.get_info().device_type != wgpu::DeviceType::Cpu)
            // Native APIs before OpenGL for adapters of the same kind.
            .max_by_key(|a| (rank(a.get_info().device_type), a.get_info().backend != wgpu::Backend::Gl))?;
        Self::on(&adapter).map(Arc::new)
    }

    /// A context on `adapter`, with the largest buffers it allows; `None`
    /// if the device or the pipeline cannot be created (a backend that
    /// cannot translate the shader leaves the products on the CPU).
    fn on(adapter: &wgpu::Adapter) -> Option<Self> {
        let descriptor = wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() };
        let (device, queue) = pollster::block_on(adapter.request_device(&descriptor)).ok()?;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let source = format!(
            "requires packed_4x8_integer_dot_product;\nconst ROWS: u32 = {ROWS}u;\nconst LANES: u32 = {LANES}u;\nconst TILE: u32 = {TILE}u;\n{}",
            include_str!("w2a8.wgsl")
        );
        let module = device
            .create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("w2a8"), source: wgpu::ShaderSource::Wgsl(source.into()) });
        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("w2a8"),
            entries: &[
                entry(0, read),
                entry(1, read),
                entry(2, read),
                entry(3, read),
                entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
                entry(5, wgpu::BufferBindingType::Uniform),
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
        if pollster::block_on(scope.pop()).is_some() {
            return None;
        }
        Some(Self { device, queue, pipeline, layout, info: adapter.get_info() })
    }

    /// The adapter's name, kind and backend, e.g. `llvmpipe (Cpu, Vulkan)`.
    pub fn describe(&self) -> String {
        format!("{} ({:?}, {:?})", self.info.name, self.info.device_type, self.info.backend)
    }

    /// Whether the adapter is a software rasteriser running on the CPU.
    pub fn is_software(&self) -> bool {
        self.info.device_type == wgpu::DeviceType::Cpu
    }

    /// Largest buffer a shader may bind, in bytes.
    pub(super) fn max_binding(&self) -> u64 {
        let limits = self.device.limits();
        limits.max_storage_buffer_binding_size.min(limits.max_buffer_size)
    }

    /// Largest workgroup count of one dispatch dimension.
    pub(super) fn max_groups(&self) -> usize {
        self.device.limits().max_compute_workgroups_per_dimension as usize
    }

    /// A buffer holding `contents` (at least 4 bytes: empty bindings are invalid).
    pub(super) fn buffer(&self, label: &str, contents: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let contents = if contents.is_empty() { &[0u8; 4][..] } else { contents };
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
    }

    /// Run `work` and turn the validation and out-of-memory errors it raises
    /// into `Err` (wgpu's default is to panic on them): a matrix that does
    /// not fit on the device then simply stays on the CPU.
    pub(super) fn checked<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> {
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = work();
        let errors = [pollster::block_on(validation.pop()), pollster::block_on(memory.pop())];
        match errors.into_iter().flatten().next() {
            Some(e) => Err(TritError::config(format!("gpu: {e}"))),
            None => result,
        }
    }
}

/// Plain number types: no padding, every bit pattern valid, and
/// little-endian on every target wgpu supports (as the shader reads them).
pub(super) trait Plain: Copy {}
impl Plain for f32 {}
impl Plain for u32 {}
impl Plain for i8 {}

/// The bytes of a slice of plain numbers (avoids a bytemuck dependency).
pub(super) fn bytes_of<T: Plain>(v: &[T]) -> &[u8] {
    // SAFETY: `T: Plain` has no padding, and the view covers exactly the slice.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}
