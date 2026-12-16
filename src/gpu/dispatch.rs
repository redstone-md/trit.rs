//! Which packed ternary projections run on the GPU, and the device copies
//! of their matrices.
//!
//! The decision is per matrix, never per batch: a matrix of at least
//! [`Dispatcher::MIN_WEIGHTS`] weights runs on the GPU for every token count
//! — decode, speculative verification, prefill chunks, expert batches —
//! and a smaller one stays on the CPU for all of them. The threshold is an
//! estimate, not a measurement on GPU hardware: the CPU kernels stream 1 MiB
//! of packed weights in some tens of microseconds, the order of one GPU round
//! trip (submit, wait, map), so smaller matrices cannot gain. Above it the
//! weight traffic, which a GPU has an order of magnitude more bandwidth for,
//! dominates; a batch adds its activations (`tokens × cols` bytes up) and
//! outputs (`tokens × rows` floats back) to the round trip, and work that
//! grows with the tokens on both devices. Keeping a matrix on one device for
//! all batch sizes also keeps speculative decoding exact: a verification
//! batch runs the per-token arithmetic of single-token passes (see
//! [`Gpu::matmul_many`]), as on the CPU.
//!
//! Matrices are uploaded on first use and cached by the identity of their
//! `Arc`; device copies of dropped matrices are freed with the next upload.
//! Without an adapter, for matrices beyond the device's limits, or after a
//! device error, products fall back to the CPU kernels transparently.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock, Weak};

use super::{Gpu, W2a8Matrix};
use crate::kernels::ternary::QuantizedRows;
use crate::quant::{PackedTernary, PLANAR_BLOCK};

/// The process-wide dispatcher (see [`Dispatcher::global`]).
static GLOBAL: OnceLock<Option<Dispatcher>> = OnceLock::new();

/// Routes packed ternary products to one GPU (see the module docs).
pub struct Dispatcher {
    gpu: Arc<Gpu>,
    min_weights: usize,
    /// Device copies by matrix address.
    matrices: Mutex<HashMap<usize, Resident>>,
    offloaded: AtomicUsize,
}

/// The device copy of a matrix, `None` when it does not fit on the device
/// (it then stays on the CPU without retrying), and the matrix it copies.
struct Resident {
    owner: Weak<PackedTernary>,
    matrix: Option<Arc<W2a8Matrix>>,
}

impl Dispatcher {
    /// Default size threshold, in weights (1 MiB of packed weights).
    pub const MIN_WEIGHTS: usize = 1 << 22;

    /// A dispatcher sending matrices of at least `min_weights` weights to `gpu`.
    pub fn new(gpu: Arc<Gpu>, min_weights: usize) -> Self {
        Self { gpu, min_weights, matrices: Mutex::new(HashMap::new()), offloaded: AtomicUsize::new(0) }
    }

    /// The process-wide dispatcher, created on first use from the
    /// environment: `TRIT_GPU=off` disables the GPU, `TRIT_GPU=any` also
    /// accepts software rasterisers (to test the GPU path without a GPU;
    /// otherwise only hardware adapters are used), and `TRIT_GPU_MIN_WEIGHTS`
    /// overrides [`Dispatcher::MIN_WEIGHTS`]. `None` without a usable adapter.
    pub fn global() -> Option<&'static Self> {
        GLOBAL
            .get_or_init(|| {
                let gpu = match std::env::var("TRIT_GPU").unwrap_or_default().to_ascii_lowercase().as_str() {
                    "off" | "0" | "none" => None,
                    "any" => Gpu::try_new(),
                    _ => Gpu::hardware(),
                }?;
                let min_weights = std::env::var("TRIT_GPU_MIN_WEIGHTS").ok().map_or(Self::MIN_WEIGHTS, |v| {
                    v.parse().unwrap_or_else(|_| {
                        eprintln!("warning: TRIT_GPU_MIN_WEIGHTS={v} is not a number; using {}", Self::MIN_WEIGHTS);
                        Self::MIN_WEIGHTS
                    })
                });
                Some(Self::new(gpu, min_weights))
            })
            .as_ref()
    }

    /// Make `dispatcher` the process-wide one instead of reading the
    /// environment; `false` (and no change) once [`Dispatcher::global`] has
    /// been set up.
    pub fn install(dispatcher: Self) -> bool {
        GLOBAL.set(Some(dispatcher)).is_ok()
    }

    pub fn gpu(&self) -> &Arc<Gpu> {
        &self.gpu
    }

    /// Whether products with `w` belong on the GPU (its weights counted with
    /// the padding to whole 128-column blocks, which the kernels process).
    pub fn takes(&self, w: &PackedTernary) -> bool {
        w.rows() * w.blocks() * PLANAR_BLOCK >= self.min_weights
    }

    /// Products computed on the GPU so far.
    pub fn offloaded(&self) -> usize {
        self.offloaded.load(Ordering::Relaxed)
    }

    /// Device memory held by the uploaded matrices, in bytes.
    pub fn resident_bytes(&self) -> u64 {
        self.matrices.lock().map_or(0, |m| m.values().filter_map(|r| r.matrix.as_ref()).map(|m| m.device_bytes()).sum())
    }

    /// `x · wᵀ` (`[tokens, rows]`) of every pair the GPU takes, in one
    /// submission; `None` for the pairs left to the CPU kernels.
    pub fn matmul_many(&self, pairs: &[(&QuantizedRows, &Arc<PackedTernary>)]) -> Vec<Option<Vec<f32>>> {
        let resident: Vec<Option<Arc<W2a8Matrix>>> = pairs.iter().map(|&(_, w)| self.resident(w)).collect();
        let jobs: Vec<(&W2a8Matrix, &QuantizedRows)> =
            resident.iter().zip(pairs).filter_map(|(m, &(x, _))| Some((m.as_deref()?, x))).collect();
        if jobs.is_empty() {
            return vec![None; pairs.len()];
        }
        let mut outs = match self.gpu.matmul_many(&jobs) {
            Ok(outs) => outs.into_iter(),
            Err(e) => {
                static WARNED: Once = Once::new();
                WARNED.call_once(|| eprintln!("warning: {e}; using the CPU kernels"));
                return vec![None; pairs.len()];
            }
        };
        self.offloaded.fetch_add(jobs.len(), Ordering::Relaxed);
        resident.iter().map(|m| m.as_ref().and_then(|_| outs.next())).collect()
    }

    /// The device copy of `w` if the GPU takes it, uploaded on first use.
    fn resident(&self, w: &Arc<PackedTernary>) -> Option<Arc<W2a8Matrix>> {
        if !self.takes(w) {
            return None;
        }
        let key = Arc::as_ptr(w) as usize;
        let mut matrices = self.matrices.lock().ok()?;
        // A live owner at this address is `w` itself.
        if let Some(resident) = matrices.get(&key).filter(|r| r.owner.strong_count() > 0) {
            debug_assert!(std::ptr::eq(resident.owner.as_ptr(), Arc::as_ptr(w)));
            return resident.matrix.clone();
        }
        matrices.retain(|_, r| r.owner.strong_count() > 0);
        let matrix = self.gpu.upload(w).ok().map(Arc::new);
        matrices.insert(key, Resident { owner: Arc::downgrade(w), matrix: matrix.clone() });
        matrix
    }
}
