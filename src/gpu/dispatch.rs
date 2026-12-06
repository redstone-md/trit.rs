//! GPU dispatch of the decode-path projection matvecs.
//!
//! Decode is one token at a time (`M=1`) and memory-bound: the whole matrix
//! is streamed per token. When a GPU adapter exists, the packed weights are
//! uploaded once per matrix (cached by the allocation's identity) and every
//! further token is a dispatch plus a small readback. Without an adapter, or
//! for shapes the shader does not cover, the caller falls back to the CPU
//! kernels transparently.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use super::{Gpu, W2a8Matrix};
use crate::kernels::ternary::QuantizedRows;
use crate::quant::PackedTernary;

/// The process-wide GPU context, initialised on first use.
pub fn gpu() -> Option<Arc<Gpu>> {
    static GPU: OnceLock<Option<Arc<Gpu>>> = OnceLock::new();
    GPU.get_or_init(Gpu::try_new).clone()
}

struct Cache {
    gpu: Arc<Gpu>,
    matrices: HashMap<usize, (Weak<PackedTernary>, Arc<W2a8Matrix>)>,
}

fn cache() -> Option<&'static Mutex<Cache>> {
    static CACHE: OnceLock<Option<Mutex<Cache>>> = OnceLock::new();
    CACHE
        .get_or_init(|| gpu().map(|gpu| Mutex::new(Cache { gpu, matrices: HashMap::new() })))
        .as_ref()
}

/// `x · wᵀ` of one token on the GPU; `None` when the GPU path does not apply
/// (no adapter, no per-block weight scales, several tokens) or the upload or
/// dispatch failed — the caller then uses the CPU kernels.
pub fn matvec(x: &QuantizedRows, w: &Arc<PackedTernary>) -> Option<Vec<f32>> {
    if x.tokens() != 1 {
        return None;
    }
    w.block_scales()?;
    let key = Arc::as_ptr(w) as usize;
    let cache = cache()?;
    let mut cache = cache.lock().ok()?;
    let matrix = match cache.matrices.get(&key) {
        Some((weak, m)) if weak.upgrade().is_some() => m.clone(),
        _ => {
            let cols_padded = w.blocks() * 128;
            let m = Arc::new(cache.gpu.upload(w.bytes(), w.block_scales()?, w.rows(), cols_padded));
            cache.matrices.insert(key, (Arc::downgrade(w), m.clone()));
            m
        }
    };
    cache.gpu.matvec(&matrix, x.padded_row(0), x.scales_of(0), x.offsets_of(0)).ok()
}
