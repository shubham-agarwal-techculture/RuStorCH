# TCP Distributed Transport: Design and Implementation Plan

## Status and scope

The current transport has a bounded TCP coordinator, checksummed framing,
timeouts, barrier, and floating-point sum/mean all-reduce. It is intended for
trusted networks and does not provide TLS or authentication. Shared memory,
other collectives, cancellation, and robust peer-failure recovery remain open.

## Design contract

- Version every wire message and reject malformed, oversized, or trailing data.
- Bound frame size, tensor elements, dimensions, concurrent clients, and
  unfinished collective generations.
- Validate rank, world size, group ID, dtype, shape, and collective sequence.
- Do not imply that a non-cryptographic checksum provides authenticity.
- Default to loopback or a trusted network; require explicit security policy
  before exposing a coordinator to untrusted networks.
- Preserve typed transport, timeout, protocol, and collective errors.

## Proposed architecture

- Keep `ProcessGroup` as the user API and isolate transport behind an internal
  collective request/response interface.
- Separate coordinator lifecycle from request handlers; provide health,
  shutdown, bounded worker pools, and observable failure state.
- Use explicit generation IDs in requests rather than relying solely on
  arrival order. Bind each request to `(group, generation, rank, operation)`.
- Define a versioned frame with operation code, metadata, payload length, and
  integrity checksum. Use TLS or an authenticated secure channel as a separate
  opt-in transport layer.
- Ensure that coordinator state is isolated by coordinator instance and group;
  unrelated in-process and TCP groups must never collide.

## Implementation phases

### T1. Protocol hardening

- Publish a protocol specification and version negotiation rules.
- Add generation numbers and idempotent request handling.
- Add exact payload-size checks before allocation and checksum mismatch tests.
- Validate dtype IDs, rank limits, zero-sized tensors, and integer overflow.
- Return structured errors without leaking arbitrary remote error data.

### T2. Coordinator reliability

- Add bounded admission control and explicit overload responses.
- Add graceful shutdown, health reporting, cancellation, and abandoned-round
  cleanup.
- Detect duplicate ranks, divergent operations, stale generations, and
  inconsistent timeout configuration.
- Add per-group quotas and metrics for active rounds and connected ranks.

### T3. Complete CPU collective set

- Implement broadcast, all-gather, gather, scatter, reduce-scatter, reduce, and
  point-to-point send/receive.
- Specify root semantics, tensor lists, ordering, dtype policy, and output
  allocation for each collective.
- Add asynchronous handles only after ownership, cancellation, and completion
  semantics are specified.
- Differential-test all collectives against a local reference reducer.

### T4. Security and deployment

- Add authenticated transport and TLS configuration, certificate validation,
  and rotation policy before supporting untrusted networks.
- Add endpoint discovery, coordinator startup guidance, port/firewall notes,
  and rank launch examples.
- Add multi-process integration tests using independent OS processes, not only
  threads in one process.

### T5. Failure and scale testing

- Test connection loss before/during/after a collective, server restart,
  timeout, cancellation, duplicate request, and rank termination.
- Test multiple groups, repeated generations, concurrent jobs, maximum payloads,
  and overload.
- Establish latency/throughput baselines and memory ceilings.

## Acceptance criteria

- Each collective passes multi-process correctness tests and timeout/error
  propagation tests.
- Protocol fuzz/property tests reject malformed frames without panic or
  unbounded allocation.
- Independent groups cannot cross-deliver data.
- The documentation states clearly whether the transport is suitable only for
  trusted networks or has authenticated encryption enabled.
- DDP and checkpoint layers depend only on documented collective guarantees.

## Current implementation gaps and repository touchpoints

Current code is in `rustorch-distributed/src/lib.rs`. Each TCP operation opens
a connection, sends a bounded frame, and the coordinator forwards the operation
into the in-process rendezvous. Barrier and float sum/mean all-reduce work, but
generation order is currently tracked by coordinator state rather than a
generation ID carried in each frame. The checksum is non-cryptographic, and
the transport is not safe for untrusted networks.

Other related files:

- `rustorch-distributed/Cargo.toml`: transport dependencies and feature policy;
- `rustorch-core/src/lib.rs`: stable errors and device/dtype contracts;
- `rustorch-serialize/src/lib.rs`: existing bounded serialization patterns;
- `RUSTORCH_REMAINING_IMPLEMENTATION_PLAN.md`: support and release status.

## Proposed protocol v2

Use a frame with fixed magic, protocol version, message kind, request ID,
coordinator/group ID, rank, world size, generation, operation, deadline or
timeout budget, metadata length, payload length, payload, and checksum. All
integers use one documented byte order. The receiver must validate the fixed
header and all declared lengths before allocating the payload.

Collective requests are keyed by `(coordinator, group_id, generation)`. Each
rank can submit exactly one request per generation. The coordinator compares
operation, reduction, dtype, shape, and root metadata before computation.
Duplicate requests return the original result only if the request ID matches;
otherwise they fail as duplicate-rank participation. Responses include the
request ID and generation so stale responses cannot satisfy a later call.

Do not treat FNV or CRC checksums as authentication. For public/untrusted
networks, require TLS with certificate validation and peer authentication;
otherwise bind to loopback/private trusted interfaces and state this clearly.
Avoid inventing custom encryption.

## Operation-by-operation semantics

Before implementation, define a table for:

| Operation | Inputs | Root semantics | Return shape | Initial CPU dtype policy |
|---|---|---|---|---|
| barrier | none | none | none | n/a |
| all-reduce | one tensor per rank | none | input shape | floating only |
| broadcast | root tensor; other ranks send metadata | one root rank | same as root | floating initially |
| all-gather | one tensor per rank | none | rank-prefixed/list output | same dtype/shape |
| gather | one tensor per rank | root receives | list on root | same dtype/shape |
| scatter | root tensor list | root supplies one per rank | one tensor per rank | same dtype/shape |
| reduce-scatter | one compatible tensor per rank | none | one chunk per rank | floating initially |
| send/receive | tagged tensor | source/destination pair | received tensor | explicit matching |

Reject incompatible shape, dtype, root, or operation sequences before sending
partial results. Define whether integer reductions are exact and implement them
with integer kernels rather than round-tripping through `f64`.

## Detailed work sequence

1. **Separate coordinator state:** make state owned by a coordinator instance;
   remove reliance on global in-process collective state for TCP.
2. **Protocol v2:** add version negotiation, request IDs, explicit generations,
   operation IDs, shape metadata, length validation, and checksum verification.
3. **Lifecycle:** add `shutdown`, `check_health`, bounded admission, connection
   cleanup, cancellation, and abandoned-round expiration.
4. **Collectives:** implement barrier/all-reduce compatibility first, then
   broadcast and all-gather, then gather/scatter/reduce-scatter, then p2p.
5. **Security:** add TLS/auth as an optional secure transport or explicitly
   limit the supported deployment to trusted networks.
6. **Processes:** add tests that launch a coordinator and independent rank
   processes with OS-level termination and restart.
7. **Observability:** expose active connections, in-flight generations,
   bytes, latency, failures, and timeout counters without logging tensor data.

## Test fixtures and failure injection

- Golden frame fixtures for every request/response version.
- Fuzz invalid magic, version, unknown op, rank/world mismatch, huge length,
  integer overflow, bad checksum, truncation, and trailing data.
- Inject connection close after header, after payload, before response, and
  during response.
- Run two concurrent groups with identical world size and overlapping rank
  IDs; verify strict isolation.
- Test duplicate rank, out-of-order generation, mismatched reduction,
  mismatched tensor shape/dtype, server shutdown, and retry behavior.
- Run maximum supported tensor and client counts, verify bounded memory, and
  reject one-over-limit requests before allocation.
- Verify integer all-reduce exactness separately before advertising it.
