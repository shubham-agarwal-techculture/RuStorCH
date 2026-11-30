//! Core contracts for `RuStorCH`.

#![forbid(unsafe_code)]

use std::fmt;

/// A machine-readable implementation status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// API behavior may change between patch releases.
    Unstable,
    /// API exists but is not guaranteed for production use.
    Experimental,
    /// API has tests and documented behavior.
    Supported,
    /// API is scheduled for removal.
    Deprecated,
    /// API or backend is not implemented.
    Unsupported,
}

impl fmt::Display for Status {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Unstable => "unstable",
            Self::Experimental => "experimental",
            Self::Supported => "supported",
            Self::Deprecated => "deprecated",
            Self::Unsupported => "unsupported",
        })
    }
}

/// Stable error categories for public `RuStorCH` APIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// Shape dimensions or dimensions-to-shape conversion were invalid.
    InvalidShape,
    /// Stride metadata was invalid or inconsistent.
    InvalidStride,
    /// Two dtypes cannot be used in the requested operation.
    DtypeMismatch,
    /// The dtype is recognized but unsupported by the operation or backend.
    UnsupportedDtype,
    /// Tensor devices differ where one shared device is required.
    DeviceMismatch,
    /// The selected device is unavailable.
    DeviceUnavailable,
    /// Allocation or storage failed.
    Allocation,
    /// An index or axis is outside its valid range.
    InvalidIndex,
    /// The autograd graph or aliasing invariant was violated.
    AutogradViolation,
    /// Model or tensor serialization failed.
    Serialization,
    /// No implementation exists for the requested operator.
    UnsupportedOperator,
    /// No implementation exists for the requested backend.
    UnsupportedBackend,
    /// Distributed process-group or collective operation failed.
    Distributed,
    /// A file or data I/O operation failed.
    Io,
    /// A time-bounded operation timed out.
    Timeout,
    /// An operation was cancelled.
    Cancelled,
    /// An internal invariant was violated.
    InternalInvariant,
}

/// A `RuStorCH` error with a machine-readable category and context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    kind: ErrorKind,
    message: String,
}

impl Error {
    /// Creates an error.
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    /// Returns the stable error category.
    #[must_use]
    pub const fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// Returns the human-readable context.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:?}: {}", self.kind, self.message)
    }
}

impl std::error::Error for Error {}

/// A `RuStorCH` result type.
pub type Result<T> = std::result::Result<T, Error>;

/// An environment-independent benchmark or differential report header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReportHeader {
    /// Report schema version.
    pub schema_version: u32,
    /// Engine name.
    pub engine: String,
    /// Engine version.
    pub engine_version: String,
    /// Source revision.
    pub commit: String,
}

impl ReportHeader {
    /// Creates a new report header.
    #[must_use]
    pub fn new(commit: impl Into<String>) -> Self {
        Self {
            schema_version: 1,
            engine: "rustorch".to_owned(),
            engine_version: env!("CARGO_PKG_VERSION").to_owned(),
            commit: commit.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_has_documented_text() {
        assert_eq!(Status::Supported.to_string(), "supported");
        assert_eq!(Status::Unsupported.to_string(), "unsupported");
    }

    #[test]
    fn error_preserves_kind() {
        let error = Error::new(ErrorKind::UnsupportedOperator, "not implemented");
        assert_eq!(error.kind(), ErrorKind::UnsupportedOperator);
        assert_eq!(error.message(), "not implemented");
    }

    #[test]
    fn report_header_uses_schema_one() {
        let header = ReportHeader::new("test");
        assert_eq!(header.schema_version, 1);
        assert_eq!(header.engine, "rustorch");
        assert_eq!(header.commit, "test");
    }
}
