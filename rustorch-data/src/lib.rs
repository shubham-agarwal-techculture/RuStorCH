//! Deterministic datasets, samplers, and batch loading.
#![forbid(unsafe_code)]
#![allow(clippy::pedantic)]

use rustorch_core::{Error, ErrorKind, Result, Status};
use std::collections::{BTreeMap, VecDeque};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Receiver, TrySendError},
    Arc,
};
use std::thread::{self, JoinHandle};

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

/// A streaming dataset that creates a fresh owned iterator for each epoch.
pub trait IterableDataset: Send + Sync {
    /// The item yielded by the dataset.
    type Item: Send;
    /// The owned iterator used to read one epoch.
    type Iter: Iterator<Item = Result<Self::Item>> + Send;

    /// Creates an iterator for a new epoch.
    fn iter(&self) -> Result<Self::Iter>;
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
    /// Maximum number of worker-prefetched batches (zero disables worker prefetch).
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

type PrefetchWorker<T> = (Receiver<Result<Vec<T>>>, JoinHandle<()>);
type MapWorkerPool<T> = (Receiver<(usize, Result<Vec<T>>)>, Vec<JoinHandle<()>>);
const MAX_DATA_LOADER_WORKERS: usize = 64;

fn read_map_batch<T>(
    dataset: &dyn Dataset<Item = T>,
    indices: &[usize],
    batch_size: usize,
    drop_last: bool,
    batch_id: usize,
) -> Option<Result<Vec<T>>>
where
    T: Clone + Send,
{
    let start = match batch_id.checked_mul(batch_size) {
        Some(start) => start,
        None => {
            return Some(Err(Error::new(
                ErrorKind::InvalidShape,
                "data loader batch offset overflow",
            )));
        }
    };
    if start >= indices.len() {
        return None;
    }
    let remaining = indices.len() - start;
    if drop_last && remaining < batch_size {
        return None;
    }
    let end = start + remaining.min(batch_size);
    let mut batch = Vec::with_capacity(end - start);
    for &dataset_index in &indices[start..end] {
        if dataset_index >= dataset.len() {
            return Some(Err(Error::new(
                ErrorKind::InvalidIndex,
                "sampler returned an invalid dataset index",
            )));
        }
        match dataset.get(dataset_index) {
            Ok(item) => batch.push(item),
            Err(error) => return Some(Err(error)),
        }
    }
    Some(Ok(batch))
}

fn send_ordered_prefetch<T>(
    sender: &mpsc::SyncSender<(usize, Result<Vec<T>>)>,
    batch_id: usize,
    batch: Result<Vec<T>>,
    cancelled: &AtomicBool,
) -> bool {
    let mut pending = (batch_id, batch);
    loop {
        if cancelled.load(Ordering::Acquire) {
            return false;
        }
        match sender.try_send(pending) {
            Ok(()) => return true,
            Err(TrySendError::Full(batch)) => {
                pending = batch;
                thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(TrySendError::Disconnected(_)) => return false,
        }
    }
}

fn spawn_prefetch_worker<T, I>(
    batches: I,
    capacity: usize,
    cancelled: Arc<AtomicBool>,
) -> Result<PrefetchWorker<T>>
where
    T: Send + 'static,
    I: Iterator<Item = Result<Vec<T>>> + Send + 'static,
{
    let (sender, receiver) = mpsc::sync_channel(capacity);
    let worker = thread::Builder::new()
        .name("rustorch-data-prefetch".to_owned())
        .spawn(move || {
            for batch in batches {
                if !send_prefetched(&sender, batch, &cancelled) {
                    break;
                }
            }
        })
        .map_err(|error| {
            Error::new(
                ErrorKind::InternalInvariant,
                format!("failed to start data prefetch worker: {error}"),
            )
        })?;
    Ok((receiver, worker))
}

fn batch_stream<I, T>(
    mut iterator: I,
    batch_size: usize,
    drop_last: bool,
) -> impl Iterator<Item = Result<Vec<T>>> + Send + 'static
where
    T: Send + 'static,
    I: Iterator<Item = Result<T>> + Send + 'static,
{
    std::iter::from_fn(move || {
        let mut batch = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            match iterator.next() {
                Some(Ok(item)) => batch.push(item),
                Some(Err(error)) => return Some(Err(error)),
                None => break,
            }
        }
        if batch.is_empty() || (drop_last && batch.len() < batch_size) {
            None
        } else {
            Some(Ok(batch))
        }
    })
}

/// A bounded deterministic batch loader.
///
/// With `prefetch > 0` or configured workers, background workers load batches
/// into a bounded queue while preserving sampler order.
pub struct DataLoader<T>
where
    T: Clone + Send + Sync + 'static,
{
    dataset: Arc<dyn Dataset<Item = T>>,
    sampler: Box<dyn Sampler>,
    options: DataLoaderOptions,
    index: usize,
    epoch_indices: Vec<usize>,
    queue: VecDeque<Result<Vec<T>>>,
    workers: usize,
    next_batch_id: usize,
    consumed_batch: Arc<std::sync::atomic::AtomicUsize>,
    total_batches: usize,
    pending_batches: BTreeMap<usize, Result<Vec<T>>>,
    worker: Option<MapWorkerPool<T>>,
    initialized: bool,
    finished: bool,
    cancelled: Arc<AtomicBool>,
}

impl<T> DataLoader<T>
where
    T: Clone + Send + Sync + 'static,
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
            queue: VecDeque::new(),
            workers: 0,
            next_batch_id: 0,
            consumed_batch: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            total_batches: 0,
            pending_batches: BTreeMap::new(),
            worker: None,
            initialized: false,
            finished: false,
            cancelled: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Configures the number of map-style loading workers.
    ///
    /// This must be called before the first batch. Zero uses the synchronous
    /// path unless `prefetch` is enabled, in which case one worker is used.
    pub fn with_num_workers(mut self, workers: usize) -> Result<Self> {
        if workers > MAX_DATA_LOADER_WORKERS {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                format!("data loader supports at most {MAX_DATA_LOADER_WORKERS} workers"),
            ));
        }
        if self.initialized {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "worker count must be configured before the first batch",
            ));
        }
        self.workers = workers;
        Ok(self)
    }

    /// Starts or restarts an epoch.
    pub fn reset(&mut self) -> Result<()> {
        self.stop_worker(true)?;
        self.epoch_indices = self.sampler.indices()?;
        self.index = 0;
        self.queue.clear();
        self.pending_batches.clear();
        self.next_batch_id = 0;
        self.consumed_batch.store(0, Ordering::Release);
        let batches_per_epoch = if self.options.drop_last {
            self.epoch_indices.len() / self.options.batch_size
        } else {
            self.epoch_indices.len() / self.options.batch_size
                + usize::from(self.epoch_indices.len() % self.options.batch_size != 0)
        };
        self.total_batches = batches_per_epoch;
        self.finished = false;
        self.initialized = true;
        self.cancelled.store(false, Ordering::Release);
        if self.workers > 0 || self.options.prefetch > 0 {
            let worker_count = self.workers.max(1);
            let capacity = self.options.prefetch.max(1);
            let (sender, receiver) = mpsc::sync_channel(capacity);
            let shared_indices = Arc::new(self.epoch_indices.clone());
            let mut handles = Vec::with_capacity(worker_count);
            let reorder_window = capacity.max(worker_count);
            for worker_id in 0..worker_count {
                let dataset = Arc::clone(&self.dataset);
                let indices = Arc::clone(&shared_indices);
                let cancelled = Arc::clone(&self.cancelled);
                let consumed_batch = Arc::clone(&self.consumed_batch);
                let worker_sender = sender.clone();
                let batch_size = self.options.batch_size;
                let drop_last = self.options.drop_last;
                let total_batches = self.total_batches;
                let worker = thread::Builder::new()
                    .name(format!("rustorch-data-worker-{worker_id}"))
                    .spawn(move || {
                        for batch_id in (worker_id..total_batches).step_by(worker_count) {
                            while batch_id
                                >= consumed_batch
                                    .load(Ordering::Acquire)
                                    .saturating_add(reorder_window)
                                && !cancelled.load(Ordering::Acquire)
                            {
                                thread::sleep(std::time::Duration::from_millis(1));
                            }
                            if cancelled.load(Ordering::Acquire) {
                                break;
                            }
                            let Some(batch) = read_map_batch(
                                dataset.as_ref(),
                                &indices,
                                batch_size,
                                drop_last,
                                batch_id,
                            ) else {
                                continue;
                            };
                            if !send_ordered_prefetch(&worker_sender, batch_id, batch, &cancelled) {
                                break;
                            }
                        }
                    });
                match worker {
                    Ok(handle) => handles.push(handle),
                    Err(error) => {
                        self.cancelled.store(true, Ordering::Release);
                        drop(sender);
                        drop(receiver);
                        for handle in handles {
                            let _ = handle.join();
                        }
                        return Err(Error::new(
                            ErrorKind::InternalInvariant,
                            format!("failed to start data loader worker: {error}"),
                        ));
                    }
                }
            }
            drop(sender);
            self.worker = Some((receiver, handles));
        }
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
        if self.cancelled.load(Ordering::Acquire) {
            return Err(Error::new(
                ErrorKind::Cancelled,
                "data loader was cancelled",
            ));
        }
        if !self.initialized {
            self.reset()?;
        }
        if self.finished && self.queue.is_empty() {
            return Ok(None);
        }
        if self.worker.is_some() {
            loop {
                if let Some(batch) = self.pending_batches.remove(&self.next_batch_id) {
                    self.next_batch_id += 1;
                    self.consumed_batch
                        .store(self.next_batch_id, Ordering::Release);
                    return match batch {
                        Ok(batch) => Ok(Some(batch)),
                        Err(error) => {
                            self.finished = true;
                            self.stop_worker(true)?;
                            Err(error)
                        }
                    };
                }
                if self.next_batch_id >= self.total_batches {
                    self.finished = true;
                    self.stop_worker(false)?;
                    return Ok(None);
                }
                let received = self.worker.as_ref().expect("worker checked").0.recv();
                match received {
                    Ok((batch_id, batch)) if batch_id < self.total_batches => {
                        if self.pending_batches.insert(batch_id, batch).is_some() {
                            self.finished = true;
                            self.stop_worker(true)?;
                            return Err(Error::new(
                                ErrorKind::InternalInvariant,
                                "data loader worker returned a duplicate batch",
                            ));
                        }
                    }
                    Ok(_) => {
                        self.finished = true;
                        self.stop_worker(true)?;
                        return Err(Error::new(
                            ErrorKind::InternalInvariant,
                            "data loader worker returned an invalid batch id",
                        ));
                    }
                    Err(_) => {
                        self.finished = true;
                        self.stop_worker(false)?;
                        return if self.pending_batches.is_empty() {
                            Ok(None)
                        } else {
                            Err(Error::new(
                                ErrorKind::InternalInvariant,
                                "data loader worker exited before completing the epoch",
                            ))
                        };
                    }
                }
            }
        }
        let capacity = self.options.prefetch.max(1);
        while self.queue.len() < capacity && !self.finished {
            match self.read_batch() {
                Ok(Some(batch)) => self.queue.push_back(Ok(batch)),
                Ok(None) => self.finished = true,
                Err(error) => {
                    self.finished = true;
                    self.queue.push_back(Err(error));
                }
            }
        }
        match self.queue.pop_front() {
            Some(Ok(batch)) => Ok(Some(batch)),
            Some(Err(error)) => Err(error),
            None => Ok(None),
        }
    }

    fn read_batch(&mut self) -> Result<Option<Vec<T>>> {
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

    fn stop_worker(&mut self, cancel: bool) -> Result<()> {
        if cancel {
            self.cancelled.store(true, Ordering::Release);
        }
        if let Some((receiver, workers)) = self.worker.take() {
            drop(receiver);
            let mut panicked = false;
            for worker in workers {
                panicked |= worker.join().is_err();
            }
            if panicked {
                return Err(Error::new(
                    ErrorKind::InternalInvariant,
                    "data loader worker panicked",
                ));
            }
        }
        Ok(())
    }
}

impl<T> Drop for DataLoader<T>
where
    T: Clone + Send + Sync + 'static,
{
    fn drop(&mut self) {
        let _ = self.stop_worker(true);
    }
}

fn send_prefetched<T>(
    sender: &mpsc::SyncSender<Result<Vec<T>>>,
    batch: Result<Vec<T>>,
    cancelled: &AtomicBool,
) -> bool {
    let is_error = batch.is_err();
    let mut pending = batch;
    loop {
        if cancelled.load(Ordering::Acquire) {
            return false;
        }
        match sender.try_send(pending) {
            Ok(()) => return !is_error,
            Err(TrySendError::Full(batch)) => {
                pending = batch;
                thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(TrySendError::Disconnected(_)) => return false,
        }
    }
}

/// Bounded batched loader for a streaming dataset.
///
/// With `prefetch > 0`, one background worker loads batches into a bounded queue.
pub struct IterableDataLoader<D: IterableDataset>
where
    D::Item: 'static,
    D::Iter: 'static,
{
    dataset: D,
    options: DataLoaderOptions,
    iterator: Option<D::Iter>,
    queue: VecDeque<Result<Vec<D::Item>>>,
    worker: Option<PrefetchWorker<D::Item>>,
    finished: bool,
    cancelled: Arc<AtomicBool>,
}

impl<D: IterableDataset> IterableDataLoader<D>
where
    D::Item: 'static,
    D::Iter: 'static,
{
    /// Creates an iterable data loader.
    pub fn new(dataset: D, options: DataLoaderOptions) -> Result<Self> {
        if options.batch_size == 0 || options.prefetch > 1024 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "batch size must be positive and prefetch limit is 1024 batches",
            ));
        }
        let iterator = dataset.iter()?;
        let mut loader = Self {
            dataset,
            options,
            iterator: Some(iterator),
            queue: VecDeque::new(),
            worker: None,
            finished: false,
            cancelled: Arc::new(AtomicBool::new(false)),
        };
        loader.start_worker()?;
        Ok(loader)
    }

    /// Starts a fresh epoch.
    pub fn reset(&mut self) -> Result<()> {
        self.stop_worker(true)?;
        self.iterator = Some(self.dataset.iter()?);
        self.queue.clear();
        self.finished = false;
        self.cancelled.store(false, Ordering::Release);
        self.start_worker()?;
        Ok(())
    }

    /// Cancels loading.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Reads the next batch from the synchronous bounded queue.
    pub fn next_batch(&mut self) -> Result<Option<Vec<D::Item>>> {
        if self.cancelled.load(Ordering::Acquire) {
            return Err(Error::new(
                ErrorKind::Cancelled,
                "data loader was cancelled",
            ));
        }
        if self.finished && self.queue.is_empty() {
            return Ok(None);
        }
        if self.worker.is_some() {
            let received = self.worker.as_ref().expect("worker checked").0.recv();
            return match received {
                Ok(Ok(batch)) => Ok(Some(batch)),
                Ok(Err(error)) => {
                    self.finished = true;
                    self.stop_worker(false)?;
                    Err(error)
                }
                Err(_) => {
                    self.finished = true;
                    self.stop_worker(false)?;
                    Ok(None)
                }
            };
        }
        let capacity = self.options.prefetch.max(1);
        while self.queue.len() < capacity && !self.finished {
            match self.read_batch() {
                Ok(Some(batch)) => self.queue.push_back(Ok(batch)),
                Ok(None) => self.finished = true,
                Err(error) => {
                    self.finished = true;
                    self.queue.push_back(Err(error));
                }
            }
        }
        match self.queue.pop_front() {
            Some(Ok(batch)) => Ok(Some(batch)),
            Some(Err(error)) => Err(error),
            None => Ok(None),
        }
    }

    fn read_batch(&mut self) -> Result<Option<Vec<D::Item>>> {
        let mut batch = Vec::with_capacity(self.options.batch_size);
        for _ in 0..self.options.batch_size {
            match self.iterator.as_mut().expect("iterator available").next() {
                Some(Ok(item)) => batch.push(item),
                Some(Err(error)) => return Err(error),
                None => break,
            }
        }
        if batch.is_empty() || (self.options.drop_last && batch.len() < self.options.batch_size) {
            return Ok(None);
        }
        Ok(Some(batch))
    }

    fn start_worker(&mut self) -> Result<()> {
        if self.options.prefetch == 0 {
            return Ok(());
        }
        let iterator = self.iterator.take().ok_or_else(|| {
            Error::new(
                ErrorKind::InternalInvariant,
                "streaming dataset iterator is unavailable",
            )
        })?;
        let batches = batch_stream(iterator, self.options.batch_size, self.options.drop_last);
        self.worker = Some(spawn_prefetch_worker(
            batches,
            self.options.prefetch,
            Arc::clone(&self.cancelled),
        )?);
        Ok(())
    }

    fn stop_worker(&mut self, cancel: bool) -> Result<()> {
        if cancel {
            self.cancelled.store(true, Ordering::Release);
        }
        if let Some((receiver, worker)) = self.worker.take() {
            drop(receiver);
            worker.join().map_err(|_| {
                Error::new(
                    ErrorKind::InternalInvariant,
                    "data prefetch worker panicked",
                )
            })?;
        }
        Ok(())
    }
}

impl<D: IterableDataset> Drop for IterableDataLoader<D>
where
    D::Item: 'static,
    D::Iter: 'static,
{
    fn drop(&mut self) {
        let _ = self.stop_worker(true);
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

    #[test]
    fn prefetch_loads_in_background_and_preserves_order() {
        struct CountingDataset {
            reads: Arc<std::sync::atomic::AtomicUsize>,
            reader: Arc<std::sync::Mutex<Option<thread::ThreadId>>>,
        }

        impl Dataset for CountingDataset {
            type Item = usize;

            fn len(&self) -> usize {
                5
            }

            fn get(&self, index: usize) -> Result<Self::Item> {
                self.reads.fetch_add(1, Ordering::SeqCst);
                *self.reader.lock().unwrap() = Some(thread::current().id());
                Ok(index)
            }
        }

        let reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let reader = Arc::new(std::sync::Mutex::new(None));
        let dataset: Arc<dyn Dataset<Item = usize>> = Arc::new(CountingDataset {
            reads: Arc::clone(&reads),
            reader: Arc::clone(&reader),
        });
        let mut loader = DataLoader::new(
            dataset,
            Box::new(SequentialSampler::new(5)),
            DataLoaderOptions {
                batch_size: 1,
                drop_last: false,
                prefetch: 2,
            },
        )
        .unwrap();
        assert_eq!(loader.next_batch().unwrap(), Some(vec![0]));
        assert_ne!(
            reader.lock().unwrap().as_ref().unwrap(),
            &thread::current().id()
        );
        assert_eq!(loader.next_batch().unwrap(), Some(vec![1]));
        assert_eq!(loader.next_batch().unwrap(), Some(vec![2]));
        assert!(reads.load(Ordering::SeqCst) >= 3);
        assert_eq!(loader.next_batch().unwrap(), Some(vec![3]));
        assert_eq!(loader.next_batch().unwrap(), Some(vec![4]));
        assert_eq!(loader.next_batch().unwrap(), None);
    }

    #[test]
    fn map_loader_uses_multiple_workers_without_reordering_batches() {
        struct ParallelDataset(Arc<std::sync::Mutex<std::collections::HashSet<thread::ThreadId>>>);

        impl Dataset for ParallelDataset {
            type Item = usize;

            fn len(&self) -> usize {
                12
            }

            fn get(&self, index: usize) -> Result<Self::Item> {
                self.0.lock().unwrap().insert(thread::current().id());
                if index == 0 {
                    thread::sleep(std::time::Duration::from_millis(10));
                }
                Ok(index)
            }
        }

        let worker_threads = Arc::new(std::sync::Mutex::new(std::collections::HashSet::new()));
        let dataset: Arc<dyn Dataset<Item = usize>> =
            Arc::new(ParallelDataset(Arc::clone(&worker_threads)));
        let mut loader = DataLoader::new(
            dataset,
            Box::new(SequentialSampler::new(12)),
            DataLoaderOptions {
                batch_size: 1,
                drop_last: false,
                prefetch: 2,
            },
        )
        .unwrap()
        .with_num_workers(3)
        .unwrap();

        for expected in 0..12 {
            assert_eq!(loader.next_batch().unwrap(), Some(vec![expected]));
        }
        assert_eq!(loader.next_batch().unwrap(), None);
        assert_eq!(worker_threads.lock().unwrap().len(), 3);
    }

    struct StreamDataset(Vec<i32>);

    impl IterableDataset for StreamDataset {
        type Item = i32;
        type Iter = std::vec::IntoIter<Result<i32>>;

        fn iter(&self) -> Result<Self::Iter> {
            Ok(self
                .0
                .iter()
                .copied()
                .map(Ok)
                .collect::<Vec<_>>()
                .into_iter())
        }
    }

    #[test]
    fn iterable_loader_batches_and_resets() {
        let mut loader = IterableDataLoader::new(
            StreamDataset(vec![1, 2, 3]),
            DataLoaderOptions {
                batch_size: 2,
                drop_last: false,
                prefetch: 1,
            },
        )
        .unwrap();
        assert_eq!(loader.next_batch().unwrap(), Some(vec![1, 2]));
        assert_eq!(loader.next_batch().unwrap(), Some(vec![3]));
        assert_eq!(loader.next_batch().unwrap(), None);
        loader.reset().unwrap();
        assert_eq!(loader.next_batch().unwrap(), Some(vec![1, 2]));
    }
}
