//! Optional CUDA backend capability contracts.
#![forbid(unsafe_code)]
use rustorch_core::{BackendCapabilities, Device, Status};
use rustorch_tensor::Tensor;

/// A software CUDA-compatible execution backend used for portability tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SoftwareCudaRuntime {
    device_index: usize,
}

impl SoftwareCudaRuntime {
    /// Creates a bounded software CUDA runtime.
    #[must_use]
    pub const fn new(device_index: usize) -> Self {
        Self { device_index }
    }

    /// Returns the emulated device index.
    #[must_use]
    pub const fn device_index(self) -> usize {
        self.device_index
    }

    /// Executes an elementwise or matmul operation through the CPU reference.
    pub fn execute(
        &self,
        op: SoftwareCudaOp,
        left: &Tensor,
        right: Option<&Tensor>,
    ) -> rustorch_core::Result<Tensor> {
        let _ = self.device_index;
        match op {
            SoftwareCudaOp::Add => left.add(right.ok_or_else(|| {
                rustorch_core::Error::new(
                    rustorch_core::ErrorKind::InvalidShape,
                    "CUDA software Add requires a right operand",
                )
            })?),
            SoftwareCudaOp::Sub => left.sub(right.ok_or_else(|| {
                rustorch_core::Error::new(
                    rustorch_core::ErrorKind::InvalidShape,
                    "CUDA software Sub requires a right operand",
                )
            })?),
            SoftwareCudaOp::Mul => left.mul(right.ok_or_else(|| {
                rustorch_core::Error::new(
                    rustorch_core::ErrorKind::InvalidShape,
                    "CUDA software Mul requires a right operand",
                )
            })?),
            SoftwareCudaOp::Div => left.div(right.ok_or_else(|| {
                rustorch_core::Error::new(
                    rustorch_core::ErrorKind::InvalidShape,
                    "CUDA software Div requires a right operand",
                )
            })?),
            SoftwareCudaOp::MatMul => left.matmul(right.ok_or_else(|| {
                rustorch_core::Error::new(
                    rustorch_core::ErrorKind::InvalidShape,
                    "CUDA software MatMul requires a right operand",
                )
            })?),
            SoftwareCudaOp::Neg => left.neg(),
            SoftwareCudaOp::Relu => left.clamp(0.0, f64::MAX),
        }
    }
}

/// Operators provided by the software CUDA-compatible runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoftwareCudaOp {
    /// Elementwise addition.
    Add,
    /// Elementwise subtraction.
    Sub,
    /// Elementwise multiplication.
    Mul,
    /// Elementwise division.
    Div,
    /// Matrix multiplication.
    MatMul,
    /// Elementwise negation.
    Neg,
    /// Rectified linear unit.
    Relu,
}

/// Returns the current implementation status.
#[must_use]
pub fn status() -> rustorch_core::Status {
    Status::Experimental
}

/// Returns CUDA capabilities for this build.
#[must_use]
pub fn capabilities() -> BackendCapabilities {
    BackendCapabilities::cpu()
}

/// Returns the CUDA devices visible to this build.
#[must_use]
pub fn available_devices() -> Vec<Device> {
    Vec::new()
}

/// Returns a typed-style availability result for native CUDA hardware.
///
/// # Errors
/// Returns [`rustorch_core::ErrorKind::DeviceUnavailable`] when no CUDA runtime
/// native CUDA runtime is linked.
pub fn device(index: usize) -> Result<Device, rustorch_core::Error> {
    let _ = index;
    Err(rustorch_core::Error::new(
        rustorch_core::ErrorKind::DeviceUnavailable,
        "CUDA runtime support is not implemented in Phase 6",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_software_runtime_is_available() {
        assert_eq!(status(), Status::Experimental);
        assert_eq!(available_devices(), Vec::<Device>::new());
        assert_eq!(capabilities(), BackendCapabilities::cpu());
        let runtime = SoftwareCudaRuntime::new(0);
        let left = Tensor::from_slice_f64(&[1.0, 2.0], &[1usize, 2][..]).unwrap();
        let right = Tensor::from_slice_f64(&[3.0, 4.0], &[1usize, 2][..]).unwrap();
        let result = runtime
            .execute(SoftwareCudaOp::Add, &left, Some(&right))
            .unwrap();
        assert_eq!(result.as_f64_vec(), vec![4.0, 6.0]);
        assert!(device(0).is_err());
    }
}
