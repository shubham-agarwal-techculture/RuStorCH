//! Automatic differentiation engine interfaces.
//!
//! The engine supports first-order gradients for its implemented built-in
//! operators. Higher-order graph construction is explicitly rejected through
//! `Tensor::backward_with_options(..., create_graph = true)` until backward
//! rules preserve graph history. There is no custom-function registration API.
#![forbid(unsafe_code)]

pub use rustorch_tensor::{
    enable_grad, grad_enabled, gradcheck, no_grad, CPUGenerator, GradNode, GradOp, Tensor,
};

/// Returns the current implementation status.
#[must_use]
pub fn status() -> rustorch_core::Status {
    rustorch_core::Status::Experimental
}
