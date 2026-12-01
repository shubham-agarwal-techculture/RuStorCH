//! Deterministic datasets, samplers, and batch loading.
#![forbid(unsafe_code)]
#![allow(clippy::pedantic)]

use rustorch_core::{Error, ErrorKind, Result, Status};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

/// Base status for the data subsystem.
#[must_use]
pub fn status() -> Status {
    Status::Experimental
}

/// A map-style dataset.
pub trait Dataset: Send + Sync {
    /// The item yielded by the dataset.
    type Item: Clone + Send;

    /// Returns the number of items.
    fn len(&self) -> usize;

    /// Reports whether the dataset is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reads an item at an index.
    fn get(&self, index: usize) -> Result<Self::Item>;
}

/// A dataset backed by an owned `Vec`.
pub struct VectorDataset<T> {
    items: Vec<T>,
}

impl<T> VectorDataset<T> {
    /// Creates a vector-backed dataset.
    pub fn new(items: Vec<T>) -> Self {
        Self { items }
    }
}

impl<T> Dataset for VectorDataset<T>
where
    T: Clone + Send + Sync,
{
    type Item = T;

    fn len(&self) -> usize {
        self.items.len()
    }

    fn get(&self, index: usize) -> Result<T> {
        self.items
            .get(index)
            .cloned()
            .ok_or_else(|| Error::new(ErrorKind::InvalidIndex, "dataset index out of bounds"))
    }
}

/// A sampler emits dataset indices.
pub trait Sampler: Send + Sync {
    /// Returns all indices for one epoch.
    fn indices(&mut self) -> Result<Vec<usize>>;
}

/// Emits indices in ascending order.
#[derive(Debug, Clone)]
pub struct SequentialSampler {
    len: usize,
}

impl SequentialSampler {
    /// Creates a sequential sampler.
    pub const fn new(len: usize) -> Self {
        Self { len }
    }
}

impl Sampler for SequentialSampler {
    fn indices(&mut self) -> Result<Vec<usize>> {
        Ok((0..self.len).collect())
    }
}

/// Emits shuffled indices using an explicit PRNG seed.
#[derive(Debug, Clone)]
pub struct RandomSampler {
    len: usize,
    seed: u64,
}

impl RandomSampler {
    /// Creates a seeded random sampler.
    pub const fn new(len: usize, seed: u64) -> Self {
        Self { len, seed }
    }
}

impl Sampler for RandomSampler {
    fn indices(&mut self) -> Result<Vec<usize>> {
        let mut values: Vec<usize> = (0..self.len).collect();
        let mut state = if self.seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            self.seed
        };
        for index in (1..values.len()).rev() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let selected = (state as usize) % (index + 1);
            values.swap(index, selected);
        }
        self.seed = self.seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        Ok(values)
    }
}

/// Weighted sampling with or without replacement.
#[derive(Debug, Clone)]
pub struct WeightedSampler {
    weights: Vec<f64>,
    num_samples: usize,
    replacement: bool,
    seed: u64,
}

impl WeightedSampler {
    /// Creates a weighted sampler.
    pub fn new(
        weights: Vec<f64>,
        num_samples: usize,
        replacement: bool,
        seed: u64,
    ) -> Result<Self> {
        if weights.is_empty() {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "weighted sampler needs weights",
            ));
        }
        if weights
            .iter()
            .any(|weight| !weight.is_finite() || *weight < 0.0)
        {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "weights must be finite and non-negative",
            ));
        }
        if !weights.iter().any(|weight| *weight > 0.0) {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "total weight must be positive",
            ));
        }
        Ok(Self {
            weights,
            num_samples,
            replacement,
            seed,
        })
    }
}

impl Sampler for WeightedSampler {
    fn indices(&mut self) -> Result<Vec<usize>> {
        let total: f64 = self.weights.iter().sum();
        let mut result = Vec::with_capacity(self.num_samples);
        let mut remaining = self.weights.clone();
        let mut state = if self.seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            self.seed
        };
        for _ in 0..self.num_samples {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let mut target = (state as f64 / u64::MAX as f64)
                * if self.replacement {
                    total
                } else {
                    remaining.iter().sum()
                };
            let mut selected = remaining.len().saturating_sub(1);
            for (index, weight) in remaining.iter().enumerate() {
                if target < *weight {
                    selected = index;
                    break;
                }
                target -= *weight;
            }
            if remaining[selected] <= 0.0 {
                continue;
            }
            result.push(selected);
            if !self.replacement {
                remaining[selected] = 0.0;
            }
        }
        self.seed = self.seed.wrapping_add(1);
        Ok(result)
    }
}

/// Partitions sequential indices for a distributed worker rank.
#[derive(Debug, Clone)]
pub struct DistributedSampler {
    len: usize,
    rank: usize,
    world_size: usize,
    seed: u64,
    epoch: u64,
}

impl DistributedSampler {
    /// Creates a distributed sampler.
    pub fn new(len: usize, rank: usize, world_size: usize, seed: u64) -> Result<Self> {
        if world_size == 0 {
            return Err(Error::new(
                ErrorKind::Distributed,
                "world size must be positive",
            ));
        }
        if rank >= world_size {
            return Err(Error::new(
                ErrorKind::Distributed,
                "rank must be less than world size",
            ));
        }
        Ok(Self {
            len,
            rank,
            world_size,
            seed,
            epoch: 0,
        })
    }

    /// Advances the deterministic epoch.
    pub fn set_epoch(&mut self, epoch: u64) {
        self.epoch = epoch;
    }
}

impl Sampler for DistributedSampler {
    fn indices(&mut self) -> Result<Vec<usize>> {
        let mut values: Vec<usize> = (0..self.len).collect();
        let mut state = self.seed ^ self.epoch.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for index in (1..values.len()).rev() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            values.swap(index, (state as usize) % (index + 1));
        }
        Ok(values
            .into_iter()
            .enumerate()
            .filter_map(|(index, value)| (index % self.world_size == self.rank).then_some(value))
            .collect())
    }
}

/// Loader options.
#[derive(Debug, Clone, Copy)]
pub struct DataLoaderOptions {
    /// Batch size.
    pub batch_size: usize,
    /// Drop the final batch if it is incomplete.
    pub drop_last: bool,
    /// Number of prefetched batches.
    pub prefetch: usize,
}

impl Default for DataLoaderOptions {
    fn default() -> Self {
        Self {
            batch_size: 1,
            drop_last: false,
            prefetch: 0,
        }
    }
}

/// A bounded deterministic batch loader.
pub struct DataLoader<T>
where
    T: Clone + Send + Sync,
{
    dataset: Arc<dyn Dataset<Item = T>>,
    sampler: Box<dyn Sampler>,
    options: DataLoaderOptions,
    index: usize,
    epoch_indices: Vec<usize>,
    cancelled: Arc<AtomicBool>,
}

impl<T> DataLoader<T>
where
    T: Clone + Send + Sync,
{
    /// Creates a data loader.
    pub fn new(
        dataset: Arc<dyn Dataset<Item = T>>,
        sampler: Box<dyn Sampler>,
        options: DataLoaderOptions,
    ) -> Result<Self> {
        if options.batch_size == 0 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "batch size must be positive",
            ));
        }
        if options.prefetch > 1024 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "prefetch limit is 1024 batches",
            ));
        }
        Ok(Self {
            dataset,
            sampler,
            options,
            index: 0,
            epoch_indices: Vec::new(),
            cancelled: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Starts or restarts an epoch.
    pub fn reset(&mut self) -> Result<()> {
        self.epoch_indices = self.sampler.indices()?;
        self.index = 0;
        Ok(())
    }

    /// Cancels loading.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Returns the cancellation handle.
    pub fn cancellation_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancelled)
    }

    /// Reads the next batch.
    pub fn next_batch(&mut self) -> Result<Option<Vec<T>>> {
        if self.epoch_indices.is_empty() && self.index == 0 {
            self.reset()?;
        }
        if self.cancelled.load(Ordering::Acquire) {
            return Err(Error::new(
                ErrorKind::Cancelled,
                "data loader was cancelled",
            ));
        }
        if self.index >= self.epoch_indices.len() {
            return Ok(None);
        }
        let remaining = self.epoch_indices.len() - self.index;
        if self.options.drop_last && remaining < self.options.batch_size {
            self.index = self.epoch_indices.len();
            return Ok(None);
        }
        let take = remaining.min(self.options.batch_size);
        let mut batch = Vec::with_capacity(take);
        for &dataset_index in &self.epoch_indices[self.index..self.index + take] {
            if dataset_index >= self.dataset.len() {
                return Err(Error::new(
                    ErrorKind::InvalidIndex,
                    "sampler returned an invalid dataset index",
                ));
            }
            batch.push(self.dataset.get(dataset_index)?);
        }
        self.index += take;
        Ok(Some(batch))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequential_and_drop_last_batches() {
        let dataset: Arc<dyn Dataset<Item = i32>> =
            Arc::new(VectorDataset::new(vec![10, 20, 30, 40, 50]));
        let mut loader = DataLoader::new(
            dataset,
            Box::new(SequentialSampler::new(5)),
            DataLoaderOptions {
                batch_size: 2,
                drop_last: true,
                prefetch: 1,
            },
        )
        .unwrap();
        assert_eq!(loader.next_batch().unwrap(), Some(vec![10, 20]));
        assert_eq!(loader.next_batch().unwrap(), Some(vec![30, 40]));
        assert_eq!(loader.next_batch().unwrap(), None);
    }

    #[test]
    fn random_sampler_is_seeded() {
        let mut first = RandomSampler::new(20, 1234);
        let mut second = RandomSampler::new(20, 1234);
        assert_eq!(first.indices().unwrap(), second.indices().unwrap());
    }

    #[test]
    fn distributed_sampler_partitions_without_duplicates() {
        let mut sampler = DistributedSampler::new(10, 1, 2, 42).unwrap();
        let indices = sampler.indices().unwrap();
        assert_eq!(indices.len(), 5);
        assert_eq!(
            indices
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            5
        );
    }

    #[test]
    fn cancellation_is_typed() {
        let dataset: Arc<dyn Dataset<Item = i32>> = Arc::new(VectorDataset::new(vec![1, 2]));
        let mut loader = DataLoader::new(
            dataset,
            Box::new(SequentialSampler::new(2)),
            DataLoaderOptions::default(),
        )
        .unwrap();
        loader.cancel();
        let error = loader.next_batch().unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Cancelled);
    }
}
