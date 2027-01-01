//! # trit
//!
//! A ternary deep-learning framework and LLM engine for commodity CPUs.
//!
//! * [`tensor`] — `f32` tensors with reverse-mode autograd (PyTorch-like API).
//! * [`nn`] — modules (`Linear`, `BitLinear`, `Embedding`, `RMSNorm`, LoRA, …)
//!   and fused functional ops (attention, RoPE, cross-entropy, …).
//! * [`optim`] — AdamW, SGD, learning-rate schedules, gradient clipping.
//! * [`data`] / [`tokenizer`] — memory-mapped token datasets, loaders, char and
//!   byte-level BPE tokenizers.
//! * [`models`] — a Llama-style transformer whose projections are BitNet b1.58
//!   ternary layers, with a KV cache.
//! * [`quant`] / [`kernels`] — absmean ternarisation, 2-bit compute and 3-bit
//!   archival packing, fused AVX2 ternary GEMM, f16/bf16 dense kernels.
//! * [`io`] — safetensors, training checkpoints, packed `.trit` files and
//!   HuggingFace import.
//! * [`image`] — PNG/JPEG decoding and the image preprocessing of vision-language models.
//! * [`inference`] / [`train`] — text generation (also with images) and the training loop.
//! * [`improve`] — machine-checked task families and their evaluation (pass@k, maj@k).
//!
//! ```
//! use trit::prelude::*;
//!
//! let x = Tensor::randn([4, 3]);
//! let layer = BitLinear::new(3, 2, true);
//! let y = layer.forward(&x).relu().sum();
//! y.backward();
//! assert!(layer.weight().grad().is_some());
//! ```

pub mod agent;
mod container;
pub mod data;
pub mod dtype;
pub mod error;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod image;
pub mod improve;
pub mod inference;
pub mod io;
pub mod kernels;
pub mod memory;
pub mod models;
pub mod nn;
pub mod optim;
pub mod quant;
pub mod rng;
pub mod stats;
pub mod storage;
pub mod tensor;
#[doc(hidden)]
pub mod testing;
pub mod tokenizer;
pub mod train;

pub use error::{Result, TritError};
pub use rng::manual_seed;
pub use tensor::Tensor;

/// Everything needed for typical model code: `use trit::prelude::*;`.
pub mod prelude {
    pub use crate::data::{Batch, DataLoader, Dataset, TokenDataset, Tokens};
    pub use crate::inference::{GenerationConfig, Generator, SamplingConfig};
    pub use crate::io::{export_trit, load_model, Checkpoint, ExportOptions, LoadOptions, TritFile};
    pub use crate::models::{KvCache, Transformer, TransformerConfig};
    pub use crate::nn::functional as F;
    pub use crate::nn::{
        Activation, BitLinear, Dropout, Embedding, Forward, Linear, LoRA, LoraConfig, Module, PackedBitLinear, Projection, RMSNorm,
        Sequential,
    };
    pub use crate::optim::{AdamW, AdamWConfig, ConstantLr, CosineWithWarmup, LrScheduler, Optimizer, ParamGroup, Sgd, SgdConfig};
    pub use crate::rng::manual_seed;
    pub use crate::tensor::{no_grad, Shape, Tensor};
    pub use crate::tokenizer::{AnyTokenizer, BpeTokenizer, CharTokenizer, Tokenizer};
    pub use crate::train::{TrainEvent, Trainer, TrainerConfig};
    pub use crate::{Result, TritError};
}
