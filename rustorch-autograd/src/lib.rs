//! Automatic differentiation engine interfaces.
#![forbid(unsafe_code)]

pub use rustorch_tensor::{
    enable_grad, grad_enabled, no_grad, CPUGenerator, GradNode, GradOp, Tensor,
};

/// Returns the current implementation status.
#[must_use]
pub fn status() -> rustorch_core::Status {
    rustorch_core::Status::Experimental
}
