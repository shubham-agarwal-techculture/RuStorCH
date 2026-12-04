//! Umbrella crate for `RuStorCH`.

#![forbid(unsafe_code)]

pub use rustorch_autograd as autograd;
pub use rustorch_core as core;
pub use rustorch_data as data;
pub use rustorch_nn as nn;
pub use rustorch_optim as optim;
pub use rustorch_tensor as tensor;

pub use rustorch_nn::{
    bce_with_logits_loss, l1_loss, mse_loss, Linear, Module, Parameter, ReLU, Sequential, Sigmoid,
};
pub use rustorch_optim::{Adam, AdamW, Optimizer, StepLR, SGD};

pub use rustorch_core::{DType, Device, Layout, Scalar, Shape, Strides, TensorOptions};
pub use rustorch_tensor::{CPUGenerator, CooTensor, CscTensor, CsrTensor, QuantizedTensor, Tensor};

#[cfg(feature = "compile")]
pub use rustorch_compile as compile;
#[cfg(feature = "cpu")]
pub use rustorch_cpu as cpu;
#[cfg(feature = "cuda")]
pub use rustorch_cuda as cuda;
#[cfg(feature = "distributed")]
pub use rustorch_distributed as distributed;
#[cfg(feature = "io")]
pub use rustorch_io as io;
#[cfg(feature = "mps")]
pub use rustorch_mps as mps;
#[cfg(feature = "profiling")]
pub use rustorch_profiling as profiling;
#[cfg(feature = "serialize")]
pub use rustorch_serialize as serialize;

/// Returns the current overall project status.
#[must_use]
pub fn status() -> rustorch_core::Status {
    rustorch_core::Status::Unstable
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn umbrella_reports_unstable() {
        assert_eq!(status(), rustorch_core::Status::Unstable);
    }
}
