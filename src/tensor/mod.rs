//! N-dimensional `f32` tensor with reverse-mode autograd.
//!
//! `Tensor` is a cheap reference-counted handle (like `torch.Tensor`). Tensors
//! are always contiguous and row-major; `reshape` and `detach` share storage,
//! every other operation produces new storage.

mod autograd;
mod ops;
mod overload;
mod shape;

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

pub use autograd::{gradcheck, is_grad_enabled, no_grad, set_grad_enabled, Backward, Ctx, NoGradGuard};
pub use shape::Shape;

pub(crate) use autograd::Node;
pub(crate) use ops::softmax_rows;
pub(crate) use shape::BroadcastMap;

use crate::rng;
use crate::{Result, TritError};

static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

type Storage = Arc<RwLock<Vec<f32>>>;

struct Inner {
    id: usize,
    shape: Shape,
    storage: Storage,
    grad: RwLock<Option<Vec<f32>>>,
    requires_grad: AtomicBool,
    node: Option<Node>,
}

/// Reference-counted handle to tensor data and its autograd metadata.
#[derive(Clone)]
pub struct Tensor(Arc<Inner>);

impl Tensor {
    fn build(storage: Storage, shape: Shape, node: Option<Node>, requires_grad: bool) -> Self {
        Self(Arc::new(Inner {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            shape,
            storage,
            grad: RwLock::new(None),
            requires_grad: AtomicBool::new(requires_grad),
            node,
        }))
    }

    // ── construction ────────────────────────────────────────────────────

    /// Tensor owning `data` with the given shape; fails on size mismatch.
    pub fn try_from_vec(data: Vec<f32>, shape: impl Into<Shape>) -> Result<Self> {
        let shape = shape.into();
        if data.len() != shape.numel() {
            return Err(TritError::shape(format!("{} values do not fit shape {shape}", data.len())));
        }
        Ok(Self::build(Arc::new(RwLock::new(data)), shape, None, false))
    }

    /// Tensor owning `data`; panics on size mismatch.
    pub fn from_vec(data: Vec<f32>, shape: impl Into<Shape>) -> Self {
        Self::try_from_vec(data, shape).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn from_slice(data: &[f32], shape: impl Into<Shape>) -> Self {
        Self::from_vec(data.to_vec(), shape)
    }

    pub fn scalar(v: f32) -> Self {
        Self::from_vec(vec![v], ())
    }

    pub fn full(shape: impl Into<Shape>, value: f32) -> Self {
        let shape = shape.into();
        Self::from_vec(vec![value; shape.numel()], shape)
    }

    pub fn zeros(shape: impl Into<Shape>) -> Self {
        Self::full(shape, 0.0)
    }

    pub fn ones(shape: impl Into<Shape>) -> Self {
        Self::full(shape, 1.0)
    }

    pub fn zeros_like(&self) -> Self {
        Self::zeros(self.shape())
    }

    pub fn ones_like(&self) -> Self {
        Self::ones(self.shape())
    }

    /// `[0, 1, ..., n-1]`.
    pub fn arange(n: usize) -> Self {
        Self::from_vec((0..n).map(|i| i as f32).collect(), n)
    }

    /// Normal samples with the given mean and standard deviation.
    pub fn normal(shape: impl Into<Shape>, mean: f32, std: f32) -> Self {
        let shape = shape.into();
        let mut data = vec![0.0; shape.numel()];
        rng::fill_normal(&mut data, mean, std);
        Self::from_vec(data, shape)
    }

    /// Standard normal samples (`torch.randn`).
    pub fn randn(shape: impl Into<Shape>) -> Self {
        Self::normal(shape, 0.0, 1.0)
    }

    /// Uniform samples in `[lo, hi)`.
    pub fn uniform(shape: impl Into<Shape>, lo: f32, hi: f32) -> Self {
        let shape = shape.into();
        let mut data = vec![0.0; shape.numel()];
        rng::fill_uniform(&mut data, lo, hi);
        Self::from_vec(data, shape)
    }

    /// Uniform samples in `[0, 1)` (`torch.rand`).
    pub fn rand(shape: impl Into<Shape>) -> Self {
        Self::uniform(shape, 0.0, 1.0)
    }

    /// Result of a differentiable operation. Records the graph edge only when
    /// gradients are enabled and some input requires them.
    pub(crate) fn from_op(data: Vec<f32>, shape: impl Into<Shape>, op: impl Backward + 'static, inputs: Vec<Tensor>) -> Self {
        let shape = shape.into();
        debug_assert_eq!(data.len(), shape.numel(), "{} produced wrong size", op.name());
        let node = Self::make_node(op, inputs);
        Self::build(Arc::new(RwLock::new(data)), shape, node, false)
    }

    /// A differentiable view sharing this tensor's storage.
    pub(crate) fn view_op(&self, shape: Shape, op: impl Backward + 'static) -> Self {
        let node = Self::make_node(op, vec![self.clone()]);
        Self::build(self.0.storage.clone(), shape, node, false)
    }

    fn make_node(op: impl Backward + 'static, inputs: Vec<Tensor>) -> Option<Node> {
        (is_grad_enabled() && inputs.iter().any(Tensor::requires_grad)).then(|| Node { op: Box::new(op), inputs })
    }

    // ── metadata ────────────────────────────────────────────────────────

    /// Unique identity of this handle's tensor (not of its storage).
    pub fn id(&self) -> usize {
        self.0.id
    }

    pub fn shape(&self) -> &Shape {
        &self.0.shape
    }

    pub fn dims(&self) -> &[usize] {
        self.0.shape.dims()
    }

    pub fn ndim(&self) -> usize {
        self.0.shape.ndim()
    }

    pub fn numel(&self) -> usize {
        self.0.shape.numel()
    }

    /// Size of one dimension (negative indices count from the end).
    pub fn size(&self, dim: isize) -> usize {
        self.0.shape.size(dim)
    }

    pub(crate) fn node(&self) -> Option<&Node> {
        self.0.node.as_ref()
    }

    /// Name of the operation that produced this tensor, if tracked.
    pub fn grad_fn_name(&self) -> Option<&'static str> {
        self.node().map(|n| n.op.name())
    }

    pub fn is_leaf(&self) -> bool {
        self.0.node.is_none()
    }

    pub fn requires_grad(&self) -> bool {
        self.0.node.is_some() || self.0.requires_grad.load(Ordering::Relaxed)
    }

    /// Mark a leaf tensor as trainable (or not).
    pub fn set_requires_grad(&self, requires_grad: bool) {
        assert!(self.is_leaf(), "requires_grad can only be changed on leaf tensors");
        self.0.requires_grad.store(requires_grad, Ordering::Relaxed);
    }

    /// Builder form of [`Tensor::set_requires_grad`]`(true)`.
    pub fn requires_grad_(self) -> Self {
        self.set_requires_grad(true);
        self
    }

    // ── data access ─────────────────────────────────────────────────────

    pub fn data(&self) -> RwLockReadGuard<'_, Vec<f32>> {
        self.0.storage.read().expect("tensor storage poisoned")
    }

    /// Mutable access to the data. Mutating tensors that are part of a live
    /// autograd graph invalidates its gradients, exactly as in PyTorch.
    pub fn data_mut(&self) -> RwLockWriteGuard<'_, Vec<f32>> {
        self.0.storage.write().expect("tensor storage poisoned")
    }

    pub fn to_vec(&self) -> Vec<f32> {
        self.data().clone()
    }

    /// Value of a single-element tensor.
    pub fn item(&self) -> f32 {
        assert_eq!(self.numel(), 1, "item() needs a single-element tensor, got {}", self.shape());
        self.data()[0]
    }

    /// Copy values from `src` (same number of elements) without recording history.
    pub fn copy_(&self, src: &Tensor) -> Result<()> {
        if src.numel() != self.numel() {
            return Err(TritError::shape(format!("copy_ from {} into {}", src.shape(), self.shape())));
        }
        if Arc::ptr_eq(&self.0.storage, &src.0.storage) {
            return Ok(());
        }
        let values = src.to_vec();
        self.data_mut().copy_from_slice(&values);
        Ok(())
    }

    /// Fill every element with `value` in place.
    pub fn fill_(&self, value: f32) {
        self.data_mut().fill(value);
    }

    /// New handle sharing storage but detached from the graph.
    pub fn detach(&self) -> Tensor {
        Self::build(self.0.storage.clone(), self.shape().clone(), None, false)
    }

    /// Deep copy without history.
    pub fn deep_clone(&self) -> Tensor {
        Self::from_vec(self.to_vec(), self.shape().clone())
    }

    // ── gradients ───────────────────────────────────────────────────────

    /// Accumulated gradient of a leaf tensor.
    pub fn grad(&self) -> Option<Tensor> {
        let g = self.0.grad.read().expect("grad poisoned");
        g.as_ref().map(|g| Tensor::from_vec(g.clone(), self.shape().clone()))
    }

    /// Run `f` on the raw gradient buffer, if any.
    pub fn with_grad<R>(&self, f: impl FnOnce(&[f32]) -> R) -> Option<R> {
        let g = self.0.grad.read().expect("grad poisoned");
        g.as_deref().map(f)
    }

    /// Run `f` on the mutable raw gradient buffer, if any.
    pub fn with_grad_mut<R>(&self, f: impl FnOnce(&mut [f32]) -> R) -> Option<R> {
        let mut g = self.0.grad.write().expect("grad poisoned");
        g.as_deref_mut().map(f)
    }

    pub fn set_grad(&self, grad: Option<Vec<f32>>) {
        if let Some(g) = &grad {
            assert_eq!(g.len(), self.numel(), "gradient size mismatch");
        }
        *self.0.grad.write().expect("grad poisoned") = grad;
    }

    pub fn zero_grad(&self) {
        self.set_grad(None);
    }

    pub(crate) fn accumulate_grad(&self, grad: &[f32]) {
        let mut g = self.0.grad.write().expect("grad poisoned");
        match g.as_mut() {
            Some(acc) => acc.iter_mut().zip(grad).for_each(|(a, b)| *a += b),
            None => *g = Some(grad.to_vec()),
        }
    }

    /// Back-propagate from a scalar tensor.
    pub fn backward(&self) {
        assert_eq!(self.numel(), 1, "backward() without a gradient needs a scalar, got {}", self.shape());
        self.backward_with(&Tensor::ones(self.shape().clone()));
    }

    /// Back-propagate with an explicit output gradient.
    pub fn backward_with(&self, grad: &Tensor) {
        assert!(self.requires_grad(), "tensor does not require grad");
        assert_eq!(grad.shape(), self.shape(), "gradient shape must match tensor shape");
        autograd::run_backward(self, grad.to_vec());
    }

    /// Element-wise closeness test (`torch.allclose`).
    pub fn allclose(&self, other: &Tensor, rtol: f32, atol: f32) -> bool {
        self.shape() == other.shape() && self.data().iter().zip(other.data().iter()).all(|(a, b)| (a - b).abs() <= atol + rtol * b.abs())
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let data = self.data();
        let preview: Vec<String> = data.iter().take(8).map(|v| format!("{v:.4}")).collect();
        let more = if data.len() > 8 { ", ..." } else { "" };
        write!(f, "Tensor(shape={}, data=[{}{more}]", self.shape(), preview.join(", "))?;
        if let Some(name) = self.grad_fn_name() {
            write!(f, ", grad_fn={name}")?;
        } else if self.requires_grad() {
            write!(f, ", requires_grad=true")?;
        }
        write!(f, ")")
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}
