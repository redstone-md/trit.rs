//! Differentiable tensor operations.

mod binary;
mod layout;
mod matmul;
mod reduce;
mod softmax;
#[cfg(test)]
mod tests;
mod unary;

pub(crate) use softmax::softmax_rows;
