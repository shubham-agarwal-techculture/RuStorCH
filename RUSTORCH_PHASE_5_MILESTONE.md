# Phase 5 Milestone Report

## Summary

- Phase: 5 - Data, I/O, and Serialization
- Status: experimental implementation subset
- Rust toolchain: workspace `rust-version = 1.85`
- Primary implementation: `rustorch-data`, `rustorch-serialize`, `rustorch-io`

## Implemented

### Data

- `Dataset` and `VectorDataset` map-style APIs.
- `Sampler` interface.
- Sequential, seeded random, weighted, and distributed samplers.
- `DataLoaderOptions` with batch size, drop-last, and prefetch settings.
- In-memory deterministic `DataLoader` batches.
- Typed cancellation and invalid-index error propagation.

### Serialization

- Versioned tensor byte format.
- BTreeMap state-dict byte format.
- Tensor/state-dict checksum validation.
- Shape, dtype, stride, duplicate-key, trailing-data, and size validation.
- Strict state-dict key, shape, and dtype validation helper.
- Versioned checkpoint package with metadata and package/state checksums.
- Atomic sibling-temporary file writes.
- Tensor and checkpoint round-trip tests.

### I/O

- NumPy `.npy` export/import for bool, UInt8, Int32, Int64, Float32, and Float64.
- Plain UTF-8 text line reading.
- CSV reading with delimiters and basic quoted-field support.

## Validation

| Check | Result |
|---|---|
| Workspace all-feature check | Pass |
| `rustorch-data` tests | 4 pass |
| `rustorch-serialize` tests | 4 pass |
| `rustorch-io` tests | 2 pass |

## Compatibility

Experimental:

- Map-style in-memory datasets.
- Sequential/random/weighted/distributed samplers.
- Sequential batch iteration.
- Tensor and state-dict binary serialization.
- Checkpoint metadata and state round trips.
- NumPy `.npy` interchange.
- Text and CSV readers.

Unsupported or incomplete:

- Thread/process worker pool execution.
- True queued prefetch and backpressure.
- Iterable and sharded streaming datasets.
- Pinned-memory hooks and async loading.
- Tensor views with non-zero offsets or non-contiguous strides.
- SafeTensors import/export.
- ONNX import/export.
- General image and audio adapters.
- Optimizer state dictionary serialization.
- Scheduler state serialization.
- Distributed checkpoint sharding.
- Arbitrary metadata deserialization.
- Process-wide cross-platform atomic replacement guarantees.

## Known limitations

- Data loading is synchronous; the `prefetch` option is currently declarative.
- Cancellation is cooperative and applies to subsequent batch reads.
- The NumPy reader is limited to headers emitted or recognized by this
  implementation and to C-contiguous payloads.
- Tensor serialization encodes logical values, not storage bytes for every
  integer width and must be expanded before claiming every dtype round trip.
- Checkpoint overwrite behavior is platform-dependent; the implementation
  currently uses a sibling temporary file and replacement sequence.
- SafeTensors, ONNX, image, and audio formats are not published APIs.
- There is no arbitrary Python/Rust object deserialization.

## Safety

The implemented formats use explicit version and dtype allowlists. Loading
rejects:

- unknown format magic;
- unsupported major versions;
- duplicate state keys;
- trailing state data;
- truncated tensors;
- mismatched payload lengths;
- checksum failures;
- excessive entry and tensor limits;
- non-contiguous or offset tensors.

No pickle, executable payload, dynamic type replay, or arbitrary Rust object
deserialization is implemented.

## Next phase

Phase 6 should begin only after any remaining Phase 5 sign-off work is
explicitly approved. Remaining Phase 5 work includes:

1. Worker-thread prefetch, queue bounds, and cancellation.
2. Iterable/sharded datasets.
3. SafeTensors and pinned external fixtures.
4. Optimizer/scheduler state serialization.
5. Cross-platform atomic replacement.
6. ONNX only under a validated operation subset.
