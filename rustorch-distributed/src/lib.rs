//! Bounded in-process distributed process groups and collectives.
#![forbid(unsafe_code)]

use rustorch_core::{Device, Error, ErrorKind, Result, Status};
use rustorch_tensor::Tensor;
use std::collections::BTreeMap;
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

const DEFAULT_COLLECTIVE_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_IN_PROCESS_WORLD_SIZE: usize = 65_536;
const MAX_COLLECTIVE_ROUNDS_PER_WORLD: usize = 1024;

/// Distributed transport implementations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistributedBackend {
    /// In-process local collectives for tests and bounded emulation.
    InProcess,
    /// TCP transport is not implemented.
    Tcp,
    /// Shared-memory transport is not implemented.
    SharedMemory,
    /// Accelerator collectives are not implemented.
    Accelerator,
}

impl DistributedBackend {
    /// Returns whether the backend is implemented.
    #[must_use]
    pub const fn is_implemented(self) -> bool {
        matches!(self, Self::InProcess)
    }
}

/// A process group for one bounded distributed world.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessGroup {
    rank: usize,
    world_size: usize,
    backend: DistributedBackend,
    group_id: u64,
    timeout: Duration,
}

impl ProcessGroup {
    /// Creates a local in-process process group in the default group (ID zero).
    pub fn new(rank: usize, world_size: usize, backend: DistributedBackend) -> Result<Self> {
        Self::new_with_id_and_timeout(rank, world_size, backend, 0, DEFAULT_COLLECTIVE_TIMEOUT)
    }

    /// Creates a process group with an explicit identifier.
    ///
    /// Ranks that participate in the same group must use the same identifier.
    /// Use distinct identifiers for independent groups with equal world sizes.
    pub fn new_with_id(
        rank: usize,
        world_size: usize,
        backend: DistributedBackend,
        group_id: u64,
    ) -> Result<Self> {
        Self::new_with_id_and_timeout(
            rank,
            world_size,
            backend,
            group_id,
            DEFAULT_COLLECTIVE_TIMEOUT,
        )
    }

    /// Creates a process group with an explicit identifier and collective timeout.
    pub fn new_with_id_and_timeout(
        rank: usize,
        world_size: usize,
        backend: DistributedBackend,
        group_id: u64,
        timeout: Duration,
    ) -> Result<Self> {
        if world_size == 0 || world_size > MAX_IN_PROCESS_WORLD_SIZE || rank >= world_size {
            return Err(Error::new(
                ErrorKind::Distributed,
                "world size must be in range and rank must be less than world size",
            ));
        }
        if timeout.is_zero() || Instant::now().checked_add(timeout).is_none() {
            return Err(Error::new(
                ErrorKind::Distributed,
                "collective timeout must be positive and representable",
            ));
        }
        if !backend.is_implemented() {
            return Err(Error::new(
                ErrorKind::UnsupportedBackend,
                format!("{backend:?} distributed transport is not implemented"),
            ));
        }
        Ok(Self {
            rank,
            world_size,
            backend,
            group_id,
            timeout,
        })
    }

    /// Returns the local rank.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Returns the process-group world size.
    #[must_use]
    pub const fn world_size(&self) -> usize {
        self.world_size
    }

    /// Returns the selected backend.
    #[must_use]
    pub const fn backend(&self) -> DistributedBackend {
        self.backend
    }
}

/// Reduction operation for in-process collectives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    /// Sum all rank values.
    Sum,
    /// Arithmetic mean of all rank values.
    Mean,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Operation {
    Barrier,
    AllReduce(Reduction),
}

enum Outcome {
    Complete(Option<Tensor>),
    Failed(Error),
}

struct Round {
    operation: Operation,
    deadline: Instant,
    arrivals: BTreeMap<usize, Option<Tensor>>,
    readers: usize,
    outcome: Option<Outcome>,
}

impl Round {
    fn new(operation: Operation, timeout: Duration) -> Self {
        Self {
            operation,
            deadline: Instant::now() + timeout,
            arrivals: BTreeMap::new(),
            readers: 0,
            outcome: None,
        }
    }
}

#[derive(Default)]
struct WorldState {
    next_generation: Vec<u64>,
    rounds: BTreeMap<u64, Round>,
}

#[derive(Default)]
struct CollectiveState {
    worlds: BTreeMap<(u64, usize), WorldState>,
}

fn collective_state() -> &'static (Mutex<CollectiveState>, Condvar) {
    static STATE: OnceLock<(Mutex<CollectiveState>, Condvar)> = OnceLock::new();
    STATE.get_or_init(|| (Mutex::new(CollectiveState::default()), Condvar::new()))
}

fn validate_group_tensor(group: &ProcessGroup, tensor: &Tensor) -> Result<()> {
    if tensor.device() != Device::Cpu {
        return Err(Error::new(
            ErrorKind::DeviceMismatch,
            "in-process distributed collectives require CPU tensors",
        ));
    }
    if tensor.layout() != rustorch_core::Layout::Strided {
        return Err(Error::new(
            ErrorKind::UnsupportedOperator,
            "in-process collectives require strided tensors",
        ));
    }
    if !tensor.dtype().is_float() {
        return Err(Error::new(
            ErrorKind::UnsupportedOperator,
            "in-process all-reduce currently supports floating-point tensors only",
        ));
    }
    let _ = group;
    Ok(())
}

fn reduce(round: &Round, world_size: usize, reduction: Reduction) -> Result<Tensor> {
    let tensors: Vec<&Tensor> = round.arrivals.values().filter_map(Option::as_ref).collect();
    let first = tensors.first().ok_or_else(|| {
        Error::new(
            ErrorKind::InternalInvariant,
            "all-reduce completed without tensor inputs",
        )
    })?;
    let shape = first.shape().clone();
    let dtype = first.dtype();

    for tensor in tensors.iter().skip(1) {
        if tensor.shape() != &shape {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "all-reduce tensors must have matching shapes",
            ));
        }
        if tensor.dtype() != dtype {
            return Err(Error::new(
                ErrorKind::DtypeMismatch,
                "all-reduce tensors must have matching dtypes",
            ));
        }
    }

    let mut values = vec![0.0; first.numel()];
    for tensor in tensors {
        for (index, value) in tensor.as_f64_vec().iter().enumerate() {
            values[index] += *value;
        }
    }
    if reduction == Reduction::Mean {
        for value in &mut values {
            *value /= world_size as f64;
        }
    }
    Tensor::from_slice_f64(&values, shape.dims())?.to(dtype)
}

fn participate(
    group: &ProcessGroup,
    operation: Operation,
    tensor: Option<Tensor>,
) -> Result<Option<Tensor>> {
    let (mutex, condition) = collective_state();
    let mut state = mutex
        .lock()
        .map_err(|_| Error::new(ErrorKind::InternalInvariant, "collective state poisoned"))?;
    let world_key = (group.group_id, group.world_size);
    let world = state.worlds.entry(world_key).or_insert_with(|| WorldState {
        next_generation: vec![0; group.world_size],
        rounds: BTreeMap::new(),
    });
    let generation = world.next_generation[group.rank];
    if !world.rounds.contains_key(&generation)
        && world.rounds.len() >= MAX_COLLECTIVE_ROUNDS_PER_WORLD
    {
        return Err(Error::new(
            ErrorKind::Distributed,
            "process group has too many unfinished collective generations",
        ));
    }
    world.next_generation[group.rank] = world.next_generation[group.rank]
        .checked_add(1)
        .ok_or_else(|| Error::new(ErrorKind::Distributed, "collective generation exhausted"))?;
    let round = world
        .rounds
        .entry(generation)
        .or_insert_with(|| Round::new(operation, group.timeout));

    if round.outcome.is_none() {
        if round.operation != operation {
            round.outcome = Some(Outcome::Failed(Error::new(
                ErrorKind::Distributed,
                "ranks entered different collective operations in the same generation",
            )));
        } else if round.arrivals.contains_key(&group.rank) {
            round.outcome = Some(Outcome::Failed(Error::new(
                ErrorKind::Distributed,
                "a rank entered the same collective generation more than once",
            )));
        } else {
            round.arrivals.insert(group.rank, tensor);
            if round.arrivals.len() == group.world_size {
                round.outcome = match operation {
                    Operation::Barrier => Some(Outcome::Complete(None)),
                    Operation::AllReduce(reduction) => {
                        match reduce(round, group.world_size, reduction) {
                            Ok(result) => Some(Outcome::Complete(Some(result))),
                            Err(error) => Some(Outcome::Failed(error)),
                        }
                    }
                };
            }
        }
    } else {
        round.arrivals.entry(group.rank).or_insert(tensor);
    }

    condition.notify_all();
    loop {
        let round = state
            .worlds
            .get(&world_key)
            .and_then(|world| world.rounds.get(&generation))
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::InternalInvariant,
                    "collective generation disappeared before completion",
                )
            })?;
        if round.outcome.is_some() {
            break;
        }
        let remaining = round.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            let round = state
                .worlds
                .get_mut(&world_key)
                .and_then(|world| world.rounds.get_mut(&generation))
                .ok_or_else(|| {
                    Error::new(
                        ErrorKind::InternalInvariant,
                        "collective generation disappeared during timeout",
                    )
                })?;
            if round.outcome.is_none() {
                round.outcome = Some(Outcome::Failed(Error::new(
                    ErrorKind::Timeout,
                    "timed out waiting for all ranks to enter the collective",
                )));
            }
            condition.notify_all();
            continue;
        }

        let (next_state, wait) = condition
            .wait_timeout(state, remaining)
            .map_err(|_| Error::new(ErrorKind::InternalInvariant, "collective state poisoned"))?;
        state = next_state;
        if wait.timed_out() {
            let round = state
                .worlds
                .get_mut(&world_key)
                .and_then(|world| world.rounds.get_mut(&generation))
                .ok_or_else(|| {
                    Error::new(
                        ErrorKind::InternalInvariant,
                        "collective generation disappeared during timeout",
                    )
                })?;
            if round.outcome.is_none() {
                round.outcome = Some(Outcome::Failed(Error::new(
                    ErrorKind::Timeout,
                    "timed out waiting for all ranks to enter the collective",
                )));
            }
            condition.notify_all();
        }
    }

    let world = state.worlds.get_mut(&world_key).ok_or_else(|| {
        Error::new(
            ErrorKind::InternalInvariant,
            "collective world disappeared before result delivery",
        )
    })?;
    let round = world.rounds.get_mut(&generation).ok_or_else(|| {
        Error::new(
            ErrorKind::InternalInvariant,
            "collective generation disappeared before result delivery",
        )
    })?;
    round.readers += 1;
    let result = match round.outcome.as_ref().expect("outcome checked above") {
        Outcome::Complete(Some(output)) => Ok(Some(output.clone_detached()?)),
        Outcome::Complete(None) => Ok(None),
        Outcome::Failed(error) => Err(error.clone()),
    };
    if round.readers == group.world_size {
        world.rounds.remove(&generation);
    }
    result
}

/// Participates in an in-process barrier and waits for every rank.
pub fn barrier(group: &ProcessGroup) -> Result<()> {
    participate(group, Operation::Barrier, None).map(|_| ())
}

/// Performs in-process all-reduce and returns the same reduced tensor to every rank.
pub fn all_reduce(group: &ProcessGroup, tensor: &Tensor, reduction: Reduction) -> Result<Tensor> {
    validate_group_tensor(group, tensor)?;
    if group.backend != DistributedBackend::InProcess {
        return Err(Error::new(
            ErrorKind::UnsupportedBackend,
            "only the in-process distributed backend is implemented",
        ));
    }
    participate(
        group,
        Operation::AllReduce(reduction),
        Some(tensor.clone_detached()?),
    )?
    .ok_or_else(|| {
        Error::new(
            ErrorKind::InternalInvariant,
            "all-reduce completed without a tensor result",
        )
    })
}

/// Returns the implementation status.
#[must_use]
pub fn status() -> Status {
    Status::Experimental
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn tensor(values: &[f64]) -> Tensor {
        Tensor::from_slice_f64(values, &[values.len()][..]).unwrap()
    }

    fn group(rank: usize, world_size: usize) -> ProcessGroup {
        ProcessGroup::new(rank, world_size, DistributedBackend::InProcess).unwrap()
    }

    #[test]
    fn process_group_and_barrier_contract() {
        let rank0 = group(0, 2);
        let rank1 = group(1, 2);
        assert_eq!(rank0.rank(), 0);
        assert_eq!(rank0.world_size(), 2);

        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (completed_tx, completed_rx) = std::sync::mpsc::channel();
        let first = thread::spawn(move || {
            started_tx.send(()).unwrap();
            barrier(&rank0).unwrap();
            completed_tx.send(()).unwrap();
        });
        started_rx.recv().unwrap();
        assert!(completed_rx
            .recv_timeout(Duration::from_millis(20))
            .is_err());
        let second = thread::spawn(move || barrier(&rank1));
        completed_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        first.join().unwrap();
        second.join().unwrap().unwrap();
    }

    #[test]
    fn unsupported_transport_is_typed() {
        assert!(ProcessGroup::new(0, 2, DistributedBackend::Tcp).is_err());
        assert!(ProcessGroup::new(0, 2, DistributedBackend::Accelerator).is_err());
    }

    #[test]
    fn integer_collectives_are_rejected_instead_of_rounding_through_f64() {
        let rank0 = group(0, 2);
        let integer = tensor(&[9_007_199_254_740_993.0])
            .to(rustorch_core::DType::Int64)
            .unwrap();
        let error = all_reduce(&rank0, &integer, Reduction::Sum).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::UnsupportedOperator);
    }

    #[test]
    fn all_reduce_delivers_results_and_isolates_generations_and_groups() {
        let rank0 = ProcessGroup::new_with_id(0, 2, DistributedBackend::InProcess, 100).unwrap();
        let rank1 = ProcessGroup::new_with_id(1, 2, DistributedBackend::InProcess, 100).unwrap();
        let other0 = ProcessGroup::new_with_id(0, 2, DistributedBackend::InProcess, 200).unwrap();
        let other1 = ProcessGroup::new_with_id(1, 2, DistributedBackend::InProcess, 200).unwrap();
        let start = std::sync::Arc::new(std::sync::Barrier::new(4));
        let first = thread::spawn({
            let start = start.clone();
            move || {
                start.wait();
                let sum = all_reduce(&rank0, &tensor(&[1.0, 2.0]), Reduction::Sum).unwrap();
                let mean = all_reduce(&rank0, &tensor(&[1.0, 2.0]), Reduction::Mean).unwrap();
                (sum.as_f64_vec(), mean.as_f64_vec())
            }
        });
        let second = thread::spawn({
            let start = start.clone();
            move || {
                start.wait();
                let sum = all_reduce(&rank1, &tensor(&[3.0, 4.0]), Reduction::Sum).unwrap();
                let mean = all_reduce(&rank1, &tensor(&[3.0, 4.0]), Reduction::Mean).unwrap();
                (sum.as_f64_vec(), mean.as_f64_vec())
            }
        });
        let third = thread::spawn({
            let start = start.clone();
            move || {
                start.wait();
                all_reduce(&other0, &tensor(&[10.0]), Reduction::Sum)
                    .unwrap()
                    .as_f64_vec()
            }
        });
        let fourth = thread::spawn({
            let start = start.clone();
            move || {
                start.wait();
                all_reduce(&other1, &tensor(&[20.0]), Reduction::Sum)
                    .unwrap()
                    .as_f64_vec()
            }
        });

        let first = first.join().unwrap();
        let second = second.join().unwrap();
        let third = third.join().unwrap();
        let fourth = fourth.join().unwrap();
        assert_eq!(first.0, vec![4.0, 6.0]);
        assert_eq!(second.0, vec![4.0, 6.0]);
        assert_eq!(first.1, vec![2.0, 3.0]);
        assert_eq!(second.1, vec![2.0, 3.0]);
        assert_eq!(third, vec![30.0]);
        assert_eq!(fourth, vec![30.0]);
    }

    #[test]
    fn collective_operation_mismatch_propagates_to_each_rank() {
        let rank0 = ProcessGroup::new_with_id_and_timeout(
            0,
            2,
            DistributedBackend::InProcess,
            300,
            Duration::from_secs(1),
        )
        .unwrap();
        let rank1 = ProcessGroup::new_with_id_and_timeout(
            1,
            2,
            DistributedBackend::InProcess,
            300,
            Duration::from_secs(1),
        )
        .unwrap();
        let first = thread::spawn(move || barrier(&rank0).unwrap_err().kind());
        let second = thread::spawn(move || {
            all_reduce(&rank1, &tensor(&[1.0]), Reduction::Sum)
                .unwrap_err()
                .kind()
        });

        assert_eq!(first.join().unwrap(), ErrorKind::Distributed);
        assert_eq!(second.join().unwrap(), ErrorKind::Distributed);
    }

    #[test]
    fn all_reduce_shape_errors_propagate_to_each_rank() {
        let rank0 = ProcessGroup::new_with_id_and_timeout(
            0,
            2,
            DistributedBackend::InProcess,
            400,
            Duration::from_secs(1),
        )
        .unwrap();
        let rank1 = ProcessGroup::new_with_id_and_timeout(
            1,
            2,
            DistributedBackend::InProcess,
            400,
            Duration::from_secs(1),
        )
        .unwrap();
        let first = thread::spawn(move || {
            all_reduce(&rank0, &tensor(&[1.0, 2.0]), Reduction::Sum)
                .unwrap_err()
                .kind()
        });
        let second = thread::spawn(move || {
            all_reduce(&rank1, &tensor(&[3.0]), Reduction::Sum)
                .unwrap_err()
                .kind()
        });

        assert_eq!(first.join().unwrap(), ErrorKind::InvalidShape);
        assert_eq!(second.join().unwrap(), ErrorKind::InvalidShape);
    }

    #[test]
    fn missing_rank_times_out_with_typed_error() {
        let rank0 = ProcessGroup::new_with_id_and_timeout(
            0,
            2,
            DistributedBackend::InProcess,
            500,
            Duration::from_millis(20),
        )
        .unwrap();
        let error = barrier(&rank0).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Timeout);
    }
}
