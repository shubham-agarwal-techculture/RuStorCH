//! Bounded in-process and TCP distributed process groups and collectives.
#![forbid(unsafe_code)]

use rustorch_core::{Device, Error, ErrorKind, Result, Status, TensorOptions};
use rustorch_nn::{Module, Parameter};
use rustorch_tensor::Tensor;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const DEFAULT_COLLECTIVE_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_IN_PROCESS_WORLD_SIZE: usize = 65_536;
const MAX_COLLECTIVE_ROUNDS_PER_WORLD: usize = 1024;
const MAX_TCP_FRAME_BYTES: usize = 64 * 1024 * 1024;
const MAX_TCP_ELEMENTS: usize = (MAX_TCP_FRAME_BYTES - 1024) / std::mem::size_of::<f64>();
const MAX_TCP_CLIENTS: usize = 256;

/// Distributed transport implementations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DistributedBackend {
    /// In-process local collectives for tests and bounded emulation.
    InProcess,
    /// TCP client transport backed by a `TcpCoordinator`.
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
        matches!(self, Self::InProcess | Self::Tcp)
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
    coordinator: Option<SocketAddr>,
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
        if backend != DistributedBackend::InProcess {
            return Err(Error::new(
                ErrorKind::UnsupportedBackend,
                format!("{backend:?} distributed transport is not implemented"),
            ));
        }
        if backend == DistributedBackend::Tcp {
            return Err(Error::new(
                ErrorKind::UnsupportedBackend,
                "TCP process groups require ProcessGroup::new_tcp and a coordinator address",
            ));
        }
        Ok(Self {
            rank,
            world_size,
            backend,
            group_id,
            timeout,
            coordinator: None,
        })
    }

    /// Creates a process group that connects to a TCP coordinator.
    pub fn new_tcp(
        rank: usize,
        world_size: usize,
        coordinator: SocketAddr,
        group_id: u64,
        timeout: Duration,
    ) -> Result<Self> {
        validate_group_parameters(rank, world_size, timeout)?;
        Ok(Self {
            rank,
            world_size,
            backend: DistributedBackend::Tcp,
            group_id,
            timeout,
            coordinator: Some(coordinator),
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

fn validate_group_parameters(rank: usize, world_size: usize, timeout: Duration) -> Result<()> {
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
    Ok(())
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
    worlds: BTreeMap<(DistributedBackend, u64, usize), WorldState>,
}

fn collective_state() -> &'static (Mutex<CollectiveState>, Condvar) {
    static STATE: OnceLock<(Mutex<CollectiveState>, Condvar)> = OnceLock::new();
    STATE.get_or_init(|| (Mutex::new(CollectiveState::default()), Condvar::new()))
}

fn validate_group_tensor(group: &ProcessGroup, tensor: &Tensor) -> Result<()> {
    if tensor.device() != Device::Cpu {
        return Err(Error::new(
            ErrorKind::DeviceMismatch,
            "CPU distributed collectives require CPU tensors",
        ));
    }
    if tensor.layout() != rustorch_core::Layout::Strided {
        return Err(Error::new(
            ErrorKind::UnsupportedOperator,
            "distributed collectives require strided tensors",
        ));
    }
    if !tensor.dtype().is_float() {
        return Err(Error::new(
            ErrorKind::UnsupportedOperator,
            "distributed all-reduce currently supports floating-point tensors only",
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
    let world_key = (group.backend, group.group_id, group.world_size);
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
    if group.backend == DistributedBackend::Tcp {
        return tcp_collective(group, TcpOperation::Barrier).map(|_| ());
    }
    participate(group, Operation::Barrier, None).map(|_| ())
}

/// Performs all-reduce and returns the same reduced tensor to every rank.
pub fn all_reduce(group: &ProcessGroup, tensor: &Tensor, reduction: Reduction) -> Result<Tensor> {
    validate_group_tensor(group, tensor)?;
    if group.backend == DistributedBackend::Tcp {
        return tcp_collective(
            group,
            TcpOperation::AllReduce(tensor.clone_detached()?, reduction),
        )?
        .ok_or_else(|| {
            Error::new(
                ErrorKind::InternalInvariant,
                "TCP all-reduce completed without a tensor result",
            )
        });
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

enum TcpOperation {
    Barrier,
    AllReduce(Tensor, Reduction),
}

/// TCP rendezvous and collective coordinator.
///
/// Bind this in one process, then construct a `ProcessGroup::new_tcp` on each
/// rank using the returned address. Use this only on a trusted network.
pub struct TcpCoordinator {
    address: SocketAddr,
    shutdown: Arc<AtomicBool>,
    failure: Arc<Mutex<Option<String>>>,
    worker: Option<JoinHandle<()>>,
}

impl TcpCoordinator {
    /// Binds and starts a TCP collective coordinator.
    pub fn bind(address: SocketAddr, world_size: usize, timeout: Duration) -> Result<Self> {
        validate_group_parameters(0, world_size, timeout)?;
        let listener = TcpListener::bind(address)
            .map_err(|error| Error::new(ErrorKind::Io, error.to_string()))?;
        listener
            .set_nonblocking(true)
            .map_err(|error| Error::new(ErrorKind::Io, error.to_string()))?;
        let address = listener
            .local_addr()
            .map_err(|error| Error::new(ErrorKind::Io, error.to_string()))?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let worker_shutdown = shutdown.clone();
        let failure = Arc::new(Mutex::new(None));
        let worker_failure = failure.clone();
        let worker = thread::Builder::new()
            .name("rustorch-tcp-coordinator".to_owned())
            .spawn(move || {
                let mut clients = Vec::<JoinHandle<()>>::new();
                while !worker_shutdown.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let timeout = timeout;
                            clients.retain(|client| !client.is_finished());
                            if clients.len() >= MAX_TCP_CLIENTS {
                                let error = Error::new(
                                    ErrorKind::Distributed,
                                    "TCP coordinator is at its client limit",
                                );
                                let _ = write_tcp_frame(&mut stream, &encode_tcp_error(&error));
                                continue;
                            }
                            let worker_stream = match stream.try_clone() {
                                Ok(stream) => stream,
                                Err(error) => {
                                    let failure_response = encode_tcp_error(&Error::new(
                                        ErrorKind::Io,
                                        error.to_string(),
                                    ));
                                    let mut stream = stream;
                                    let _ = write_tcp_frame(&mut stream, &failure_response);
                                    continue;
                                }
                            };
                            match thread::Builder::new()
                                .name("rustorch-tcp-client".to_owned())
                                .spawn(move || {
                                    handle_tcp_connection(worker_stream, world_size, timeout);
                                }) {
                                Ok(client) => clients.push(client),
                                Err(error) => {
                                    let failure_response = encode_tcp_error(&Error::new(
                                        ErrorKind::Io,
                                        error.to_string(),
                                    ));
                                    let _ = write_tcp_frame(&mut stream, &failure_response);
                                }
                            }
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(error) => {
                            if let Ok(mut failure) = worker_failure.lock() {
                                *failure = Some(error.to_string());
                            }
                            break;
                        }
                    }
                }
                for client in clients {
                    let _ = client.join();
                }
            })
            .map_err(|error| Error::new(ErrorKind::Io, error.to_string()))?;
        Ok(Self {
            address,
            shutdown,
            failure,
            worker: Some(worker),
        })
    }

    /// Returns the address accepted by the coordinator.
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.address
    }

    /// Returns an error if the background listener stopped unexpectedly.
    pub fn check_health(&self) -> Result<()> {
        let failure = self
            .failure
            .lock()
            .map_err(|_| Error::new(ErrorKind::InternalInvariant, "TCP health state poisoned"))?;
        if let Some(message) = failure.as_ref() {
            return Err(Error::new(ErrorKind::Io, message.clone()));
        }
        Ok(())
    }
}

impl Drop for TcpCoordinator {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn tcp_collective(group: &ProcessGroup, operation: TcpOperation) -> Result<Option<Tensor>> {
    let address = group.coordinator.ok_or_else(|| {
        Error::new(
            ErrorKind::UnsupportedBackend,
            "TCP process group requires a coordinator address",
        )
    })?;
    let connect_timeout = group.timeout.min(Duration::from_secs(10));
    let mut stream = TcpStream::connect_timeout(&address, connect_timeout)
        .map_err(|error| Error::new(ErrorKind::Io, error.to_string()))?;
    let socket_timeout = group.timeout.saturating_add(Duration::from_secs(1));
    stream
        .set_read_timeout(Some(socket_timeout))
        .and_then(|()| stream.set_write_timeout(Some(socket_timeout)))
        .map_err(|error| Error::new(ErrorKind::Io, error.to_string()))?;

    let mut request = b"RSTCP001".to_vec();
    request.push(match &operation {
        TcpOperation::Barrier => 0,
        TcpOperation::AllReduce(_, _) => 1,
    });
    push_tcp_u64(&mut request, group.group_id);
    push_tcp_u64(&mut request, group.rank as u64);
    push_tcp_u64(&mut request, group.world_size as u64);
    push_tcp_u64(&mut request, group.timeout.as_secs());
    push_tcp_u32(&mut request, group.timeout.subsec_nanos());
    match &operation {
        TcpOperation::Barrier => {}
        TcpOperation::AllReduce(tensor, reduction) => {
            push_tcp_u8(
                &mut request,
                match reduction {
                    Reduction::Sum => 0,
                    Reduction::Mean => 1,
                },
            );
            push_tcp_u32(&mut request, tcp_dtype_id(tensor.dtype())?);
            let rank = u32::try_from(tensor.shape().rank())
                .map_err(|_| Error::new(ErrorKind::InvalidShape, "tensor rank overflow"))?;
            push_tcp_u32(&mut request, rank);
            for &dimension in tensor.shape().dims() {
                push_tcp_u64(
                    &mut request,
                    u64::try_from(dimension).map_err(|_| {
                        Error::new(ErrorKind::InvalidShape, "tensor dimension overflow")
                    })?,
                );
            }
            let values = tensor.as_f64_vec();
            if values.len() > MAX_TCP_ELEMENTS {
                return Err(Error::new(
                    ErrorKind::Allocation,
                    "TCP collective tensor exceeds element limit",
                ));
            }
            push_tcp_u64(
                &mut request,
                u64::try_from(values.len())
                    .map_err(|_| Error::new(ErrorKind::InvalidShape, "element count overflow"))?,
            );
            for value in values {
                request.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    write_tcp_frame(&mut stream, &request)?;
    let response = read_tcp_frame(&mut stream)?;
    decode_tcp_response(
        &response,
        matches!(operation, TcpOperation::AllReduce(_, _)),
    )
}

fn handle_tcp_connection(mut stream: TcpStream, world_size: usize, timeout: Duration) {
    let socket_timeout = timeout.saturating_add(Duration::from_secs(1));
    if let Err(error) = stream
        .set_read_timeout(Some(socket_timeout))
        .and_then(|()| stream.set_write_timeout(Some(socket_timeout)))
    {
        let response = encode_tcp_error(&Error::new(ErrorKind::Io, error.to_string()));
        let _ = write_tcp_frame(&mut stream, &response);
        return;
    }
    let result = read_tcp_frame(&mut stream).and_then(|request| {
        let response = handle_tcp_request(&request, world_size, timeout);
        write_tcp_frame(&mut stream, &response)?;
        Ok(())
    });
    if let Err(error) = result {
        let _ = write_tcp_frame(&mut stream, &encode_tcp_error(&error));
    }
}

fn handle_tcp_request(request: &[u8], world_size: usize, timeout: Duration) -> Vec<u8> {
    match handle_tcp_request_inner(request, world_size, timeout) {
        Ok(response) => response,
        Err(error) => encode_tcp_error(&error),
    }
}

fn handle_tcp_request_inner(
    request: &[u8],
    expected_world_size: usize,
    timeout: Duration,
) -> Result<Vec<u8>> {
    let mut reader = TcpFrameReader::new(request);
    if reader.take(8)? != b"RSTCP001" {
        return Err(Error::new(
            ErrorKind::Serialization,
            "invalid TCP collective magic",
        ));
    }
    let operation = reader.u8()?;
    let group_id = reader.u64()?;
    let rank = usize::try_from(reader.u64()?)
        .map_err(|_| Error::new(ErrorKind::Serialization, "invalid rank"))?;
    let world_size = usize::try_from(reader.u64()?)
        .map_err(|_| Error::new(ErrorKind::Serialization, "invalid world size"))?;
    let requested_seconds = reader.u64()?;
    let requested_nanos = reader.u32()?;
    if requested_nanos >= 1_000_000_000 {
        return Err(Error::new(
            ErrorKind::Serialization,
            "invalid TCP collective timeout",
        ));
    }
    let requested_timeout = Duration::new(requested_seconds, requested_nanos);
    if requested_timeout.is_zero() {
        return Err(Error::new(
            ErrorKind::Serialization,
            "TCP collective timeout must be positive",
        ));
    }
    let timeout = timeout.min(requested_timeout);
    if world_size != expected_world_size || rank >= world_size {
        return Err(Error::new(
            ErrorKind::Distributed,
            "TCP collective rank or world size does not match coordinator",
        ));
    }
    let group = ProcessGroup {
        rank,
        world_size,
        backend: DistributedBackend::Tcp,
        group_id,
        timeout,
        coordinator: None,
    };
    match operation {
        0 => {
            reader.finish()?;
            participate(&group, Operation::Barrier, None)?;
            Ok(vec![0])
        }
        1 => {
            let reduction = match reader.u8()? {
                0 => Reduction::Sum,
                1 => Reduction::Mean,
                _ => {
                    return Err(Error::new(
                        ErrorKind::Serialization,
                        "unknown TCP reduction operation",
                    ));
                }
            };
            let dtype = tcp_dtype_from_id(reader.u32()?)?;
            let rank = usize::try_from(reader.u32()?)
                .map_err(|_| Error::new(ErrorKind::Serialization, "invalid tensor rank"))?;
            if rank > 16 {
                return Err(Error::new(
                    ErrorKind::InvalidShape,
                    "TCP tensor rank exceeds limit",
                ));
            }
            let mut dimensions = Vec::with_capacity(rank);
            for _ in 0..rank {
                dimensions.push(usize::try_from(reader.u64()?).map_err(|_| {
                    Error::new(ErrorKind::InvalidShape, "invalid tensor dimension")
                })?);
            }
            let count = usize::try_from(reader.u64()?)
                .map_err(|_| Error::new(ErrorKind::Serialization, "invalid element count"))?;
            if count > MAX_TCP_ELEMENTS {
                return Err(Error::new(
                    ErrorKind::Allocation,
                    "TCP collective tensor exceeds element limit",
                ));
            }
            let shape = rustorch_core::Shape::new(dimensions)?;
            if shape.numel() != count {
                return Err(Error::new(
                    ErrorKind::InvalidShape,
                    "TCP tensor dimensions and element count differ",
                ));
            }
            let mut values = Vec::with_capacity(count);
            for _ in 0..count {
                values.push(f64::from_le_bytes(reader.array8()?));
            }
            reader.finish()?;
            let tensor = Tensor::from_slice_f64(&values, shape.dims())?.to(dtype)?;
            validate_group_tensor(&group, &tensor)?;
            let output = participate(&group, Operation::AllReduce(reduction), Some(tensor))?
                .ok_or_else(|| {
                    Error::new(
                        ErrorKind::InternalInvariant,
                        "TCP all-reduce completed without output",
                    )
                })?;
            encode_tcp_tensor_response(&output)
        }
        _ => Err(Error::new(
            ErrorKind::Serialization,
            "unknown TCP collective operation",
        )),
    }
}

fn encode_tcp_tensor_response(tensor: &Tensor) -> Result<Vec<u8>> {
    let mut response = vec![0];
    push_tcp_u32(&mut response, tcp_dtype_id(tensor.dtype())?);
    push_tcp_u32(
        &mut response,
        u32::try_from(tensor.shape().rank())
            .map_err(|_| Error::new(ErrorKind::InvalidShape, "tensor rank overflow"))?,
    );
    for &dimension in tensor.shape().dims() {
        push_tcp_u64(
            &mut response,
            u64::try_from(dimension)
                .map_err(|_| Error::new(ErrorKind::InvalidShape, "dimension overflow"))?,
        );
    }
    let values = tensor.as_f64_vec();
    push_tcp_u64(
        &mut response,
        u64::try_from(values.len())
            .map_err(|_| Error::new(ErrorKind::InvalidShape, "element count overflow"))?,
    );
    for value in values {
        response.extend_from_slice(&value.to_le_bytes());
    }
    Ok(response)
}

fn decode_tcp_response(response: &[u8], expects_tensor: bool) -> Result<Option<Tensor>> {
    let mut reader = TcpFrameReader::new(response);
    match reader.u8()? {
        1 => {
            let kind = tcp_error_kind(reader.u8()?);
            let message_len = usize::try_from(reader.u32()?).map_err(|_| {
                Error::new(ErrorKind::Serialization, "invalid error message length")
            })?;
            let message = std::str::from_utf8(reader.take(message_len)?)
                .map_err(|_| Error::new(ErrorKind::Serialization, "invalid TCP error message"))?;
            reader.finish()?;
            Err(Error::new(kind, message))
        }
        0 if !expects_tensor => {
            reader.finish()?;
            Ok(None)
        }
        0 => {
            let dtype = tcp_dtype_from_id(reader.u32()?)?;
            let rank = usize::try_from(reader.u32()?)
                .map_err(|_| Error::new(ErrorKind::Serialization, "invalid tensor rank"))?;
            if rank > 16 {
                return Err(Error::new(
                    ErrorKind::InvalidShape,
                    "TCP response tensor rank exceeds limit",
                ));
            }
            let mut dimensions = Vec::with_capacity(rank);
            for _ in 0..rank {
                dimensions.push(usize::try_from(reader.u64()?).map_err(|_| {
                    Error::new(ErrorKind::Serialization, "invalid response dimension")
                })?);
            }
            let count = usize::try_from(reader.u64()?)
                .map_err(|_| Error::new(ErrorKind::Serialization, "invalid response length"))?;
            if count > MAX_TCP_ELEMENTS {
                return Err(Error::new(
                    ErrorKind::Allocation,
                    "TCP response tensor exceeds element limit",
                ));
            }
            let shape = rustorch_core::Shape::new(dimensions)?;
            if shape.numel() != count {
                return Err(Error::new(
                    ErrorKind::Serialization,
                    "TCP response shape and element count differ",
                ));
            }
            let mut values = Vec::with_capacity(count);
            for _ in 0..count {
                values.push(f64::from_le_bytes(reader.array8()?));
            }
            reader.finish()?;
            Ok(Some(
                Tensor::from_slice_f64(&values, shape.dims())?.to(dtype)?,
            ))
        }
        _ => Err(Error::new(
            ErrorKind::Serialization,
            "invalid TCP collective response",
        )),
    }
}

fn encode_tcp_error(error: &Error) -> Vec<u8> {
    let mut response = vec![1, tcp_error_code(error.kind())];
    let message = error.message().as_bytes();
    let length = message.len().min(u32::MAX as usize);
    push_tcp_u32(&mut response, length as u32);
    response.extend_from_slice(&message[..length]);
    response
}

fn tcp_error_code(kind: ErrorKind) -> u8 {
    match kind {
        ErrorKind::Timeout => 1,
        ErrorKind::InvalidShape => 2,
        ErrorKind::DtypeMismatch => 3,
        ErrorKind::UnsupportedOperator | ErrorKind::UnsupportedDtype => 4,
        ErrorKind::Serialization => 5,
        ErrorKind::Io => 6,
        ErrorKind::Allocation => 7,
        _ => 0,
    }
}

fn tcp_error_kind(code: u8) -> ErrorKind {
    match code {
        1 => ErrorKind::Timeout,
        2 => ErrorKind::InvalidShape,
        3 => ErrorKind::DtypeMismatch,
        4 => ErrorKind::UnsupportedOperator,
        5 => ErrorKind::Serialization,
        6 => ErrorKind::Io,
        7 => ErrorKind::Allocation,
        _ => ErrorKind::Distributed,
    }
}

fn tcp_dtype_id(dtype: rustorch_core::DType) -> Result<u32> {
    match dtype {
        rustorch_core::DType::Float16 => Ok(1),
        rustorch_core::DType::BFloat16 => Ok(2),
        rustorch_core::DType::Float32 => Ok(3),
        rustorch_core::DType::Float64 => Ok(4),
        _ => Err(Error::new(
            ErrorKind::UnsupportedDtype,
            "TCP collectives support float16, bfloat16, float32, and float64 only",
        )),
    }
}

fn tcp_dtype_from_id(id: u32) -> Result<rustorch_core::DType> {
    match id {
        1 => Ok(rustorch_core::DType::Float16),
        2 => Ok(rustorch_core::DType::BFloat16),
        3 => Ok(rustorch_core::DType::Float32),
        4 => Ok(rustorch_core::DType::Float64),
        _ => Err(Error::new(
            ErrorKind::Serialization,
            "unknown TCP tensor dtype",
        )),
    }
}

fn push_tcp_u8(output: &mut Vec<u8>, value: u8) {
    output.push(value);
}

fn push_tcp_u32(output: &mut Vec<u8>, value: u32) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn push_tcp_u64(output: &mut Vec<u8>, value: u64) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn write_tcp_frame(stream: &mut TcpStream, payload: &[u8]) -> Result<()> {
    if payload.len() > MAX_TCP_FRAME_BYTES {
        return Err(Error::new(
            ErrorKind::Allocation,
            "TCP collective frame exceeds limit",
        ));
    }
    let checksum = tcp_checksum(payload);
    let framed_length = payload
        .len()
        .checked_add(8)
        .ok_or_else(|| Error::new(ErrorKind::Allocation, "TCP frame length overflow"))?;
    let length = u32::try_from(framed_length)
        .map_err(|_| Error::new(ErrorKind::Allocation, "TCP frame length overflow"))?;
    stream
        .write_all(&length.to_le_bytes())
        .and_then(|()| stream.write_all(payload))
        .and_then(|()| stream.write_all(&checksum.to_le_bytes()))
        .and_then(|()| stream.flush())
        .map_err(|error| Error::new(ErrorKind::Io, error.to_string()))
}

fn read_tcp_frame(stream: &mut TcpStream) -> Result<Vec<u8>> {
    let mut length = [0; 4];
    stream
        .read_exact(&mut length)
        .map_err(|error| Error::new(ErrorKind::Io, error.to_string()))?;
    let length = u32::from_le_bytes(length) as usize;
    if length < 8 || length > MAX_TCP_FRAME_BYTES + 8 {
        return Err(Error::new(
            ErrorKind::Allocation,
            "TCP collective frame exceeds limit",
        ));
    }
    let mut payload = vec![0; length];
    stream
        .read_exact(&mut payload)
        .map_err(|error| Error::new(ErrorKind::Io, error.to_string()))?;
    let split = payload.len() - 8;
    let expected_checksum = u64::from_le_bytes(
        payload[split..]
            .try_into()
            .map_err(|_| Error::new(ErrorKind::Serialization, "invalid TCP frame checksum"))?,
    );
    payload.truncate(split);
    if tcp_checksum(&payload) != expected_checksum {
        return Err(Error::new(
            ErrorKind::Serialization,
            "TCP collective frame checksum mismatch",
        ));
    }
    Ok(payload)
}

fn tcp_checksum(payload: &[u8]) -> u64 {
    payload.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

struct TcpFrameReader<'a> {
    input: &'a [u8],
    offset: usize,
}

impl<'a> TcpFrameReader<'a> {
    fn new(input: &'a [u8]) -> Self {
        Self { input, offset: 0 }
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8]> {
        let end = self
            .offset
            .checked_add(length)
            .ok_or_else(|| Error::new(ErrorKind::Serialization, "TCP frame offset overflow"))?;
        let bytes = self.input.get(self.offset..end).ok_or_else(|| {
            Error::new(ErrorKind::Serialization, "truncated TCP collective frame")
        })?;
        self.offset = end;
        Ok(bytes)
    }

    fn u8(&mut self) -> Result<u8> {
        self.take(1)?
            .first()
            .copied()
            .ok_or_else(|| Error::new(ErrorKind::Serialization, "missing TCP byte"))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().map_err(
            |_| Error::new(ErrorKind::Serialization, "invalid TCP u32"),
        )?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().map_err(
            |_| Error::new(ErrorKind::Serialization, "invalid TCP u64"),
        )?))
    }

    fn array8(&mut self) -> Result<[u8; 8]> {
        self.take(8)?
            .try_into()
            .map_err(|_| Error::new(ErrorKind::Serialization, "invalid TCP float"))
    }

    fn finish(&self) -> Result<()> {
        if self.offset == self.input.len() {
            Ok(())
        } else {
            Err(Error::new(
                ErrorKind::Serialization,
                "trailing TCP collective frame data",
            ))
        }
    }
}

/// Module wrapper for explicit data-parallel gradient synchronization.
///
/// Call `synchronize_gradients` after backward and before the optimizer step.
/// Missing local gradients are treated as zeros and participate in averaging.
pub struct DistributedDataParallel<M> {
    module: M,
    group: ProcessGroup,
    reduction: Reduction,
}

impl<M> DistributedDataParallel<M> {
    /// Wraps a module for CPU data parallelism over the supplied group.
    pub fn new(module: M, group: ProcessGroup, reduction: Reduction) -> Result<Self> {
        if !matches!(
            group.backend,
            DistributedBackend::InProcess | DistributedBackend::Tcp
        ) {
            return Err(Error::new(
                ErrorKind::UnsupportedBackend,
                "data parallelism requires the in-process or TCP backend",
            ));
        }
        Ok(Self {
            module,
            group,
            reduction,
        })
    }

    /// Returns the wrapped module.
    #[must_use]
    pub const fn module(&self) -> &M {
        &self.module
    }

    /// Returns mutable access to the wrapped module.
    pub fn module_mut(&mut self) -> &mut M {
        &mut self.module
    }

    /// Returns the associated process group.
    #[must_use]
    pub const fn process_group(&self) -> &ProcessGroup {
        &self.group
    }
}

impl<M: Module> DistributedDataParallel<M> {
    /// Averages or sums module gradients across all ranks.
    pub fn synchronize_gradients(&mut self) -> Result<()> {
        let parameters = self.module.parameters_mut();
        let mut synchronized = Vec::with_capacity(parameters.len());
        for parameter in &parameters {
            let gradient = match parameter.value().grad() {
                Some(gradient) => gradient,
                None => Tensor::zeros(
                    parameter.value().shape().dims(),
                    TensorOptions::with_dtype(parameter.value().dtype()),
                )?,
            };
            synchronized.push(all_reduce(&self.group, &gradient, self.reduction)?);
        }
        for (parameter, gradient) in parameters.into_iter().zip(synchronized) {
            parameter.set_grad(gradient)?;
        }
        Ok(())
    }
}

impl<M: Module> Module for DistributedDataParallel<M> {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.module.forward(input)
    }

    fn parameters(&self) -> Vec<&Parameter> {
        self.module.parameters()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        self.module.parameters_mut()
    }

    fn named_parameters(&self) -> BTreeMap<String, &Parameter> {
        self.module.named_parameters()
    }

    fn named_buffers(&self) -> BTreeMap<String, Tensor> {
        self.module.named_buffers()
    }

    fn state_dict(&self) -> BTreeMap<String, Tensor> {
        self.module.state_dict()
    }

    fn load_state_dict(&mut self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        self.module.load_state_dict(state)
    }

    fn train(&mut self, enabled: bool) {
        self.module.train(enabled);
    }
}

/// Returns the implementation status.
#[must_use]
pub fn status() -> Status {
    Status::Experimental
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustorch_nn::Linear;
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
    fn tcp_requires_the_explicit_coordinator_constructor() {
        assert!(ProcessGroup::new(0, 2, DistributedBackend::Tcp).is_err());
        assert!(ProcessGroup::new(0, 2, DistributedBackend::Accelerator).is_err());
    }

    #[test]
    fn tcp_coordinator_runs_barrier_and_all_reduce() {
        let coordinator =
            TcpCoordinator::bind("127.0.0.1:0".parse().unwrap(), 2, Duration::from_secs(2))
                .unwrap();
        let address = coordinator.local_addr();
        let first = ProcessGroup::new_tcp(0, 2, address, 44, Duration::from_secs(2)).unwrap();
        let second = ProcessGroup::new_tcp(1, 2, address, 44, Duration::from_secs(2)).unwrap();
        let rank0 = thread::spawn(move || {
            let reduced = all_reduce(&first, &tensor(&[1.0, 2.0]), Reduction::Sum).unwrap();
            barrier(&first).unwrap();
            reduced.as_f64_vec()
        });
        let rank1 = thread::spawn(move || {
            let reduced = all_reduce(&second, &tensor(&[3.0, 4.0]), Reduction::Sum).unwrap();
            barrier(&second).unwrap();
            reduced.as_f64_vec()
        });
        assert_eq!(rank0.join().unwrap(), vec![4.0, 6.0]);
        assert_eq!(rank1.join().unwrap(), vec![4.0, 6.0]);
    }

    #[test]
    fn tcp_collective_timeout_is_reported_to_client() {
        let timeout = Duration::from_millis(100);
        let coordinator = TcpCoordinator::bind("127.0.0.1:0".parse().unwrap(), 2, timeout).unwrap();
        let group = ProcessGroup::new_tcp(0, 2, coordinator.local_addr(), 45, timeout).unwrap();
        let error = all_reduce(&group, &tensor(&[1.0]), Reduction::Sum).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Timeout);
    }

    #[test]
    fn data_parallel_wrapper_synchronizes_and_zero_fills_missing_gradients() {
        let rank0 = ProcessGroup::new_with_id(0, 2, DistributedBackend::InProcess, 800).unwrap();
        let rank1 = ProcessGroup::new_with_id(1, 2, DistributedBackend::InProcess, 800).unwrap();
        let first = thread::spawn(move || {
            let mut module = DistributedDataParallel::new(
                Linear::new(1, 1, false).unwrap(),
                rank0,
                Reduction::Mean,
            )
            .unwrap();
            module
                .module_mut()
                .weight_mut()
                .set_grad(Tensor::from_slice_f64(&[1.0], [1, 1]).unwrap())
                .unwrap();
            module.synchronize_gradients().unwrap();
            let first_sync = module
                .module()
                .weight()
                .value()
                .grad()
                .unwrap()
                .as_f64_vec();

            module.module_mut().weight_mut().zero_grad();
            module
                .module_mut()
                .weight_mut()
                .set_grad(Tensor::from_slice_f64(&[4.0], [1, 1]).unwrap())
                .unwrap();
            module.synchronize_gradients().unwrap();
            let missing_peer_sync = module
                .module()
                .weight()
                .value()
                .grad()
                .unwrap()
                .as_f64_vec();
            (first_sync, missing_peer_sync)
        });
        let second = thread::spawn(move || {
            let mut module = DistributedDataParallel::new(
                Linear::new(1, 1, false).unwrap(),
                rank1,
                Reduction::Mean,
            )
            .unwrap();
            module
                .module_mut()
                .weight_mut()
                .set_grad(Tensor::from_slice_f64(&[3.0], [1, 1]).unwrap())
                .unwrap();
            module.synchronize_gradients().unwrap();
            let first_sync = module
                .module()
                .weight()
                .value()
                .grad()
                .unwrap()
                .as_f64_vec();

            module.module_mut().weight_mut().zero_grad();
            module.synchronize_gradients().unwrap();
            let missing_peer_sync = module
                .module()
                .weight()
                .value()
                .grad()
                .unwrap()
                .as_f64_vec();
            (first_sync, missing_peer_sync)
        });
        let first = first.join().unwrap();
        let second = second.join().unwrap();
        assert_eq!(first, (vec![2.0], vec![2.0]));
        assert_eq!(second, (vec![2.0], vec![2.0]));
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
