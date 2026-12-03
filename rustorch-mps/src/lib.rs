//! Optional Apple MPS backend capability contracts.
#![forbid(unsafe_code)]
use rustorch_core::{BackendCapabilities, Device, Status};
use rustorch_tensor::Tensor;

/// A software MPS-compatible execution backend used for portability tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SoftwareMpsRuntime {
    device_index: usize,
}

impl SoftwareMpsRuntime {
    /// Creates a bounded software MPS runtime.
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
        op: SoftwareMpsOp,
        left: &Tensor,
        right: Option<&Tensor>,
    ) -> rustorch_core::Result<Tensor> {
        let _ = self.device_index;
        match op {
            SoftwareMpsOp::Add => left.add(right.ok_or_else(|| {
                rustorch_core::Error::new(
                    rustorch_core::ErrorKind::InvalidShape,
                    "MPS software Add requires a right operand",
                )
            })?),
            SoftwareMpsOp::Sub => left.sub(right.ok_or_else(|| {
                rustorch_core::Error::new(
                    rustorch_core::ErrorKind::InvalidShape,
                    "MPS software Sub requires a right operand",
                )
            })?),
            SoftwareMpsOp::Mul => left.mul(right.ok_or_else(|| {
                rustorch_core::Error::new(
                    rustorch_core::ErrorKind::InvalidShape,
                    "MPS software Mul requires a right operand",
                )
            })?),
            SoftwareMpsOp::Div => left.div(right.ok_or_else(|| {
                rustorch_core::Error::new(
                    rustorch_core::ErrorKind::InvalidShape,
                    "MPS software Div requires a right operand",
                )
            })?),
            SoftwareMpsOp::MatMul => left.matmul(right.ok_or_else(|| {
                rustorch_core::Error::new(
                    rustorch_core::ErrorKind::InvalidShape,
                    "MPS software MatMul requires a right operand",
                )
            })?),
            SoftwareMpsOp::Neg => left.neg(),
            SoftwareMpsOp::Relu => left.clamp(0.0, f64::MAX),
        }
    }
}

/// Operators provided by the software MPS-compatible runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoftwareMpsOp {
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
pub fn status() -> Status {
    Status::Experimental
}

/// Returns software-emulation capabilities.
#[must_use]
pub fn capabilities() -> BackendCapabilities {
    BackendCapabilities::cpu()
}

/// Native Apple hardware is not enumerated without an MPS runtime.
#[must_use]
pub fn available_devices() -> Vec<Device> {
    Vec::new()
}

/// Returns a typed availability result for native MPS hardware.
///
/// # Errors
/// Returns `DeviceUnavailable` because native Apple hardware is not linked.
pub fn device(index: usize) -> Result<Device, rustorch_core::Error> {
    let _ = index;
    Err(rustorch_core::Error::new(
        rustorch_core::ErrorKind::DeviceUnavailable,
        "native MPS hardware support is not implemented",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mps_software_runtime_is_available() {
        assert_eq!(status(), Status::Experimental);
        let runtime = SoftwareMpsRuntime::new(0);
        let left = Tensor::from_slice_f64(&[1.0, 2.0], &[1usize, 2][..]).unwrap();
        let right = Tensor::from_slice_f64(&[3.0, 4.0], &[1usize, 2][..]).unwrap();
        let result = runtime
            .execute(SoftwareMpsOp::Mul, &left, Some(&right))
            .unwrap();
        assert_eq!(result.as_f64_vec(), vec![3.0, 8.0]);
        assert!(device(0).is_err());
    }
}
