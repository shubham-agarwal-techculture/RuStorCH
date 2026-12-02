//! CPU backend kernels and resource-management helpers.
#![forbid(unsafe_code)]
#![allow(clippy::pedantic)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

use rustorch_core::{BackendCapabilities, Status};

/// Returns the current implementation status.
#[must_use]
pub fn status() -> rustorch_core::Status {
    Status::Experimental
}

/// CPU backend capabilities.
#[must_use]
pub fn capabilities() -> BackendCapabilities {
    BackendCapabilities::cpu()
}

/// CPU threading and parallel-work thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuConfig {
    /// Maximum worker count for a parallel operation.
    pub max_threads: usize,
    /// Minimum element count before threading begins.
    pub parallel_min_elements: usize,
}

impl Default for CpuConfig {
    fn default() -> Self {
        Self {
            max_threads: std::thread::available_parallelism()
                .map(|count| count.get())
                .unwrap_or(1),
            parallel_min_elements: 16 * 1024,
        }
    }
}

/// Allocation and reuse statistics for the CPU buffer pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AllocatorStats {
    /// Number of buffers currently retained by the pool.
    pub retained_buffers: usize,
    /// Number of bytes currently retained by the pool.
    pub retained_bytes: usize,
    /// Number of allocation requests.
    pub allocations: u64,
    /// Number of buffers returned to the pool.
    pub reuses: u64,
    /// Peak retained bytes observed by the pool.
    pub peak_retained_bytes: usize,
}

/// A bounded, dtype-independent byte buffer pool.
#[derive(Debug, Default)]
pub struct BufferPool {
    buckets: HashMap<usize, Vec<Vec<u8>>>,
    stats: AllocatorStats,
    max_retained_bytes: usize,
}

impl BufferPool {
    /// Creates a pool with a retained-byte limit.
    #[must_use]
    pub fn with_limit(max_retained_bytes: usize) -> Self {
        Self {
            buckets: HashMap::new(),
            stats: AllocatorStats::default(),
            max_retained_bytes,
        }
    }

    /// Reuses or allocates a zero-initialized byte buffer.
    pub fn allocate(&mut self, byte_len: usize) -> Vec<u8> {
        self.stats.allocations = self.stats.allocations.saturating_add(1);
        if let Some(bucket) = self.buckets.get_mut(&byte_len) {
            if let Some(mut buffer) = bucket.pop() {
                buffer.resize(byte_len, 0);
                self.stats.retained_buffers = self.stats.retained_buffers.saturating_sub(1);
                self.stats.retained_bytes =
                    self.stats.retained_bytes.saturating_sub(buffer.capacity());
                self.stats.reuses = self.stats.reuses.saturating_add(1);
                return buffer;
            }
        }
        vec![0; byte_len]
    }

    /// Returns a buffer to the pool when its size is within the limit.
    pub fn recycle(&mut self, mut buffer: Vec<u8>) {
        let byte_len = buffer.len();
        let retained_after = self.stats.retained_bytes.saturating_add(buffer.capacity());
        if retained_after <= self.max_retained_bytes {
            buffer.clear();
            buffer.resize(byte_len, 0);
            self.buckets.entry(byte_len).or_default().push(buffer);
            self.stats.retained_buffers = self.stats.retained_buffers.saturating_add(1);
            self.stats.retained_bytes = retained_after;
            self.stats.peak_retained_bytes = self.stats.peak_retained_bytes.max(retained_after);
        }
    }

    /// Returns allocator statistics.
    #[must_use]
    pub const fn stats(&self) -> AllocatorStats {
        self.stats
    }

    /// Clears cached buffers.
    pub fn clear(&mut self) {
        self.buckets.clear();
        self.stats.retained_buffers = 0;
        self.stats.retained_bytes = 0;
    }
}

/// Thread-safe pool wrapper for application sharing.
#[derive(Debug, Default)]
pub struct SharedBufferPool(Mutex<BufferPool>);

impl SharedBufferPool {
    /// Creates a pool with a retained-byte limit.
    #[must_use]
    pub fn with_limit(max_retained_bytes: usize) -> Self {
        Self(Mutex::new(BufferPool::with_limit(max_retained_bytes)))
    }

    /// Locks the pool.
    pub fn lock(
        &self,
    ) -> Result<MutexGuard<'_, BufferPool>, std::sync::PoisonError<MutexGuard<'_, BufferPool>>>
    {
        self.0.lock()
    }
}

/// Dot product using a fixed-order floating-point accumulation.
#[must_use]
pub fn dot_f64(left: &[f64], right: &[f64]) -> f64 {
    debug_assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .fold(0.0, |sum, (left, right)| sum + left * right)
}

/// Sum values using an iterator that is friendly to LLVM auto-vectorization.
#[must_use]
pub fn sum_f64(values: &[f64]) -> f64 {
    values.iter().copied().sum()
}

/// Portable blocked GEMM for row-major matrices.
#[must_use]
pub fn gemm_f64(
    left: &[f64],
    right: &[f64],
    rows: usize,
    inner: usize,
    columns: usize,
) -> Vec<f64> {
    let mut output = vec![0.0; rows * columns];
    const BLOCK: usize = 32;

    for row_block in (0..rows).step_by(BLOCK) {
        let row_end = (row_block + BLOCK).min(rows);
        for inner_block in (0..inner).step_by(BLOCK) {
            let inner_end = (inner_block + BLOCK).min(inner);
            for column_block in (0..columns).step_by(BLOCK) {
                let column_end = (column_block + BLOCK).min(columns);
                for row in row_block..row_end {
                    let left_offset = row * inner;
                    let output_offset = row * columns;
                    for index in inner_block..inner_end {
                        let left_value = left[left_offset + index];
                        for column in column_block..column_end {
                            output[output_offset + column] +=
                                left_value * right[index * columns + column];
                        }
                    }
                }
            }
        }
    }
    output
}

/// Partition a loop across bounded threads for large workloads.
pub fn parallel_for<T, F>(len: usize, config: CpuConfig, operation: F) -> Vec<T>
where
    T: Send + 'static,
    F: Fn(usize, usize) -> Vec<T> + Send + Sync + 'static,
{
    if len < config.parallel_min_elements || config.max_threads <= 1 {
        return operation(0, len);
    }

    let worker_count = config.max_threads.min(len);
    let chunk = len.div_ceil(worker_count);
    let operation = Arc::new(operation);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for worker in 0..worker_count {
            let start = worker * chunk;
            let end = ((worker + 1) * chunk).min(len);
            if start >= end {
                continue;
            }
            let operation = Arc::clone(&operation);
            handles.push(scope.spawn(move || operation(start, end)));
        }
        handles
            .into_iter()
            .flat_map(|handle| handle.join().unwrap_or_default())
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_and_gemm_are_correct() {
        assert_eq!(dot_f64(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 32.0);
        let result = gemm_f64(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0], 2, 2, 2);
        assert_eq!(result, vec![19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn pool_reuses_and_reports_limits() {
        let mut pool = BufferPool::with_limit(1024);
        let buffer = pool.allocate(64);
        pool.recycle(buffer);
        assert_eq!(pool.stats().retained_buffers, 1);
        let _ = pool.allocate(64);
        assert_eq!(pool.stats().reuses, 1);
    }
}
