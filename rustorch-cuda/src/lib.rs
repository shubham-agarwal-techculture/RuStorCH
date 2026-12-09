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
    BackendCapabilities::unavailable()
}

/// Returns CUDA devices visible to the native driver.
///
/// # Errors
/// Returns [`rustorch_core::ErrorKind::UnsupportedBackend`] when this crate
/// was built without the `cuda` feature, or
/// [`rustorch_core::ErrorKind::DeviceUnavailable`] when the native driver
/// cannot be queried.
#[cfg(feature = "cuda")]
pub fn available_devices() -> Result<Vec<Device>, rustorch_core::Error> {
    let count = native_device_count()?;
    let count = usize::try_from(count).map_err(|_| {
        rustorch_core::Error::new(
            rustorch_core::ErrorKind::InternalInvariant,
            "CUDA driver returned a negative device count",
        )
    })?;
    Ok((0..count).map(Device::Cuda).collect())
}

#[cfg(feature = "cuda")]
fn native_device_count() -> Result<i32, rustorch_core::Error> {
    // cudarc's fallback dynamic loader panics when the NVIDIA driver library
    // is absent, so contain that specific initialization boundary as an error.
    let result = std::panic::catch_unwind(cudarc::driver::CudaContext::device_count);
    match result {
        Ok(Ok(count)) => Ok(count),
        Ok(Err(error)) => Err(rustorch_core::Error::new(
            rustorch_core::ErrorKind::DeviceUnavailable,
            format!("failed to enumerate CUDA devices: {error}"),
        )),
        Err(payload) => {
            let detail = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("CUDA driver initialization failed");
            Err(rustorch_core::Error::new(
                rustorch_core::ErrorKind::DeviceUnavailable,
                format!("failed to initialize CUDA driver: {detail}"),
            ))
        }
    }
}

/// Returns an error because native CUDA support was not enabled at build time.
///
/// # Errors
/// Always returns [`rustorch_core::ErrorKind::UnsupportedBackend`].
#[cfg(not(feature = "cuda"))]
pub fn available_devices() -> Result<Vec<Device>, rustorch_core::Error> {
    Err(rustorch_core::Error::new(
        rustorch_core::ErrorKind::UnsupportedBackend,
        "native CUDA device discovery requires the `cuda` feature",
    ))
}

/// Returns the requested CUDA device after validating its ordinal.
///
/// # Errors
/// Returns [`rustorch_core::ErrorKind::UnsupportedBackend`] when this crate
/// was built without the `cuda` feature, or
/// [`rustorch_core::ErrorKind::DeviceUnavailable`] when the driver cannot be
/// queried or the requested ordinal is not visible.
pub fn device(index: usize) -> Result<Device, rustorch_core::Error> {
    available_devices()?.get(index).copied().ok_or_else(|| {
        rustorch_core::Error::new(
            rustorch_core::ErrorKind::DeviceUnavailable,
            format!("CUDA device ordinal {index} is not available"),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_software_runtime_is_available() {
        assert_eq!(status(), Status::Experimental);
        assert_eq!(capabilities(), BackendCapabilities::unavailable());
        let runtime = SoftwareCudaRuntime::new(0);
        let left = Tensor::from_slice_f64(&[1.0, 2.0], &[1usize, 2][..]).unwrap();
        let right = Tensor::from_slice_f64(&[3.0, 4.0], &[1usize, 2][..]).unwrap();
        let result = runtime
            .execute(SoftwareCudaOp::Add, &left, Some(&right))
            .unwrap();
        assert_eq!(result.as_f64_vec(), vec![4.0, 6.0]);
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn native_device_discovery_requires_cuda_feature() {
        let error = available_devices().unwrap_err();
        assert_eq!(error.kind(), rustorch_core::ErrorKind::UnsupportedBackend);
        assert_eq!(
            device(0).unwrap_err().kind(),
            rustorch_core::ErrorKind::UnsupportedBackend
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn native_device_discovery_reports_driver_state() {
        match available_devices() {
            Ok(devices) => {
                if devices.is_empty() {
                    assert_eq!(
                        device(0).unwrap_err().kind(),
                        rustorch_core::ErrorKind::DeviceUnavailable
                    );
                } else {
                    assert_eq!(device(0).unwrap(), Device::Cuda(0));
                }
            }
            Err(error) => {
                assert_eq!(error.kind(), rustorch_core::ErrorKind::DeviceUnavailable);
            }
        }
    }
}
