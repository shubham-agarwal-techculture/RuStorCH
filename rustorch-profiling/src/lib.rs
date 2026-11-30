//! Profiling and benchmark schemas; implementation begins in Phase 10.
#![forbid(unsafe_code)]

use rustorch_core::ReportHeader;

/// A placeholder benchmark record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BenchmarkRecord {
    /// Report header.
    pub header: ReportHeader,
    /// Workload name.
    pub workload: String,
    /// Whether this record contains implementation measurements.
    pub is_placeholder: bool,
}

/// Creates a placeholder benchmark record.
#[must_use]
pub fn placeholder(commit: impl Into<String>, workload: impl Into<String>) -> BenchmarkRecord {
    BenchmarkRecord {
        header: ReportHeader::new(commit),
        workload: workload.into(),
        is_placeholder: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeholder_record_is_explicit() {
        let record = placeholder("test", "tensor/add");
        assert!(record.is_placeholder);
        assert_eq!(record.workload, "tensor/add");
    }
}
