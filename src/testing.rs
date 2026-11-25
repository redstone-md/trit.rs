//! Helpers shared by unit tests, integration tests and examples.

use std::path::{Path, PathBuf};

use crate::rng;
use crate::tensor::Tensor;

/// A uniquely named temporary directory, removed on drop.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("trit-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }

    /// Path of a file inside the directory.
    pub fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

/// Seeded standard-normal values.
pub fn randn_vec(len: usize, seed: u64) -> Vec<f32> {
    rng::manual_seed(seed);
    rng::normal_vec(len, 0.0, 1.0)
}

/// Seeded standard-normal trainable tensor.
pub fn param(shape: &[usize], seed: u64) -> Tensor {
    rng::manual_seed(seed);
    Tensor::randn(shape).requires_grad_()
}

/// Reference `[m, k] · [k, n]` product.
pub fn naive_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            c[i * n + j] = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
        }
    }
    c
}

/// Assert element-wise `|a - b| <= tol · (1 + |b|)`.
#[track_caller]
pub fn assert_close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len(), "length mismatch");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol * (1.0 + y.abs()), "element {i}: {x} vs {y}");
    }
}
