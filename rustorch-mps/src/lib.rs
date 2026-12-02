//! Optional Apple MPS backend capability contracts.
#![forbid(unsafe_code)]
use rustorch_core::{BackendCapabilities, Device, Status};

/// Returns the current implementation status.
#[must_use]
pub fn status() -> rustorch_core::Status {
    Status::Unsupported
}

/// Returns MPS capabilities for this build.
#[must_use]
pub fn capabilities() -> BackendCapabilities {
    BackendCapabilities::unavailable()
}

/// Returns the MPS devices visible to this build.
#[must_use]
pub fn available_devices() -> Vec<Device> {
    Vec::new()
}

/// Returns a typed-style availability result without hardware access.
///
/// # Errors
/// Returns [`rustorch_core::ErrorKind::DeviceUnavailable`] when no MPS runtime
/// is implemented by this build.
pub fn device(index: usize) -> Result<Device, rustorch_core::Error> {
    let _ = index;
    Err(rustorch_core::Error::new(
        rustorch_core::ErrorKind::DeviceUnavailable,
        "MPS runtime support is not implemented in this build",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mps_is_explicitly_unavailable() {
        assert_eq!(status(), Status::Unsupported);
        assert_eq!(available_devices(), Vec::<Device>::new());
        assert_eq!(capabilities(), BackendCapabilities::unavailable());
        assert!(device(0).is_err());
    }
}
