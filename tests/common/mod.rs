//! Helpers shared by the integration test crates.
//!
//! Every test file is its own crate and uses only some of them.
#![allow(dead_code)]

pub mod adapters;
pub mod cli;
pub mod gguf;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod improve;
pub mod models;
pub mod server;
