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

/// Measured benchmark statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchmarkStats {
    /// Number of measured iterations.
    pub iterations: u64,
    /// Median elapsed time in milliseconds.
    pub median_ms: f64,
    /// Mean elapsed time in milliseconds.
    pub mean_ms: f64,
    /// Minimum elapsed time in milliseconds.
    pub min_ms: f64,
    /// Maximum elapsed time in milliseconds.
    pub max_ms: f64,
}

impl BenchmarkStats {
    /// Creates validated benchmark statistics.
    pub fn new(iterations: u64, samples_ms: &[f64]) -> rustorch_core::Result<Self> {
        if iterations == 0 || samples_ms.is_empty() {
            return Err(rustorch_core::Error::new(
                rustorch_core::ErrorKind::InvalidShape,
                "benchmark iterations and samples must be non-empty",
            ));
        }
        if samples_ms
            .iter()
            .any(|sample| !sample.is_finite() || *sample < 0.0)
        {
            return Err(rustorch_core::Error::new(
                rustorch_core::ErrorKind::InvalidShape,
                "benchmark samples must be finite and non-negative",
            ));
        }
        let mut sorted = samples_ms.to_vec();
        sorted.sort_by(f64::total_cmp);
        let median = if sorted.len() % 2 == 0 {
            let middle = sorted.len() / 2;
            (sorted[middle - 1] + sorted[middle]) * 0.5
        } else {
            sorted[sorted.len() / 2]
        };
        let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
        Ok(Self {
            iterations,
            median_ms: median,
            mean_ms: mean,
            min_ms: sorted[0],
            max_ms: sorted[sorted.len() - 1],
        })
    }
}

/// CPU/accelerator profiling event.
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileEvent {
    /// Stable event name.
    pub name: String,
    /// Start time in milliseconds.
    pub start_ms: f64,
    /// Duration in milliseconds.
    pub duration_ms: f64,
    /// Optional backend name.
    pub backend: Option<String>,
}

impl ProfileEvent {
    /// Creates a validated profiling event.
    pub fn new(
        name: impl Into<String>,
        start_ms: f64,
        duration_ms: f64,
        backend: Option<String>,
    ) -> rustorch_core::Result<Self> {
        if !start_ms.is_finite() || start_ms < 0.0 || !duration_ms.is_finite() || duration_ms < 0.0
        {
            return Err(rustorch_core::Error::new(
                rustorch_core::ErrorKind::InvalidShape,
                "profile timing values must be finite and non-negative",
            ));
        }
        Ok(Self {
            name: name.into(),
            start_ms,
            duration_ms,
            backend,
        })
    }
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

    #[test]
    fn benchmark_and_profile_events_are_measured() {
        let stats = BenchmarkStats::new(10, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(stats.median_ms, 2.5);
        assert_eq!(stats.iterations, 10);
        let event = ProfileEvent::new("tensor/add", 0.0, 1.25, Some("cpu".to_owned())).unwrap();
        assert_eq!(event.duration_ms, 1.25);
    }
}
