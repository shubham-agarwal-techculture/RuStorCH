//! Tensor public API. Tensor implementation begins in Phase 1.

#![forbid(unsafe_code)]

/// Placeholder API status for this crate.
#[must_use]
pub fn status() -> rustorch_core::Status {
    rustorch_core::Status::Unsupported
}
