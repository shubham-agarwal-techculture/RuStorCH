# Phase 5 Plan: Data, I/O, and Serialization

## Phase Objective

Build deterministic data pipelines and safe model persistence on top of the
Phase 4 module and optimizer foundation.

Phase 5 must deliver:

- map-style and iterable dataset abstractions;
- sequential, random, weighted, distributed, and batch samplers;
- collate and transform pipelines;
- deterministic threaded data loading;
- bounded prefetch, backpressure, cancellation, and worker error propagation;
- tensor and state-dict serialization;
- a versioned, checksummed checkpoint package;
- atomic checkpoint writes;
- safe deserialization with allowlists and resource limits;
- NumPy and tensor interchange;
- SafeTensors import/export;
- text, CSV, and documented image adapters;
- checkpoint resume and restore tooling;
- compatibility and security documentation.

Phase 5 does not implement accelerator kernels, distributed collectives,
compiler integration, quantized checkpoint formats, or training-loop
automation. ONNX support is optional until a bounded, validated semantic
subset exists. Audio PCM support and process-worker data loading may remain
unsupported with an explicit compatibility entry.

---

## Phase Inputs

- [RUSTORCH_PHASE_4_MILESTONE.md](./RUSTORCH_PHASE_4_MILESTONE.md)
- [RUSTORCH_PHASE_4_PLAN.md](./RUSTORCH_PHASE_4_PLAN.md)
- [RUSTORCH_PHASED_PLAN.md](./RUSTORCH_PHASED_PLAN.md)
- [PYTORCH_RUST_SYSTEM_PROMPT.md](./PYTORCH_RUST_SYSTEM_PROMPT.md)

Before implementation begins, account for these Phase 4 constraints:

- state dict support is in-memory and limited to implemented modules;
- `Linear` state dicts contain weight/bias tensors;
- `Sequential` state dict traversal is partial;
- named submodule traversal and buffers are incomplete;
- optimizer state save/restore is not implemented;
- SGD and Adam are the only persisted optimizer state candidates;
- AdamW is currently an alias for Adam and must not be misrepresented;
- the tensor implementation is primarily CPU and float-oriented;
- module and tensor autograd behavior may be incomplete;
- disk deserialization has not previously existed and must be default-deny;
- data loading and I/O crates are currently unsupported placeholders.

Every unsupported format, dtype, dataset, sampler, and tensor layout must be
explicit in the compatibility matrix.

---

## 1. Scope and Exit State

At the end of Phase 5, RuStorCH should support:

- dataset and sampler traits for owned Rust values;
- batched loading with drop-last, padding hooks, and collation;
- worker-thread prefetch with bounded queue capacity;
- deterministic worker and base-loader seeds;
- streaming and sharded dataset interfaces;
- tensor serialization with shape, dtype, stride metadata, and data;
- versioned in-memory state-dict serialization;
- atomic `save_checkpoint` and `load_checkpoint` operations;
- parameter, SGD/Adam optimizer, learning-rate, and epoch metadata restore;
- `.npy` tensor import/export for supported dtypes;
- SafeTensors tensor and state-dict import/export;
- plain text and CSV adapters;
- an image adapter only for a formally documented, tested format;
- malformed package rejection, checksum validation, and size limits;
- safe deserialization without executable code or arbitrary Rust type replay;
- one fixed end-to-end resume test.

The following are not mandatory under Phase 5 unless prerequisites are ready:

- CUDA/MPS data transfer and pinned-memory execution;
- process-worker isolation;
- arbitrary model-object reconstruction;
- arbitrary pickle or Python object deserialization;
- ONNX as a general import/export format;
- audio ingestion beyond explicit metadata and PCM contracts;
- distributed checkpoint collection.

---

## 2. Work Package Architecture

### 2.1 `rustorch-data`

Replace the unsupported placeholder with data abstractions and CPU workers.

Required public concepts:

- `Dataset<T>` for indexed map-style access;
- `IterableDataset<T>` for streaming access;
- `Sampler` for sample indices;
- `BatchSampler` for index batches;
- `Collate` or a typed collate function;
- `Transform<T, U>` for small, composable transformations;
- `DataLoader<T>` or equivalent typed loader;
- `DataLoaderOptions`;
- `WorkerConfig`;
- `WorkerSeed`;
- `LoaderBatch<T>`.

Datasets must return `Result<T, Error>` rather than silently replacing failures.
Iterable datasets must expose length only when finite length is known.

### 2.2 `rustorch-serialize`

Replace the unsupported placeholder with a format package independent of
Python and executable payloads.

Required public concepts:

- `TensorEntry`;
- `StateDictEntry`;
- `CheckpointManifest`;
- `CheckpointHeader`;
- `CheckpointOptions`;
- `CheckpointFormat`;
- `SerializationLimits`;
- `Checksum`;
- `save_tensor`, `load_tensor`;
- `save_state_dict`, `load_state_dict`;
- `save_checkpoint`, `load_checkpoint`.

The implementation must not deserialize arbitrary Rust, Python, or dynamic
types. State restoration must use an explicit allowlist and supported key
schema.

### 2.3 `rustorch-io`

Replace the unsupported placeholder with adapters behind typed, documented
interfaces.

Required public concepts:

- `TensorReader` and `TensorWriter`;
- NumPy `.npy` reader/writer;
- text reader and line dataset adapters;
- CSV reader with explicit schema or column types;
- `ImageFormat` and image reader/writer adapters;
- `AudioFormat` and metadata-only or PCM adapters;
- format detection with no silent fallback.

Adapters must reject unsupported variants rather than reinterpret bytes.

### 2.4 Public integration

The root `rustorch` crate must re-export stable Phase 5 entry points where
reasonable. The `serialize` and `io` features should remain optional but
must not leave the default workspace build with broken public references.

Cargo features:

- keep `serialize` defaulted;
- keep `io` optional until format dependencies are stable;
- keep NumPy/SafeTensors behavior available through documented features;
- do not enable network access or dynamic plugin loading.

---

## 3. Dataset and Sampler Contracts

### 3.1 Map-style datasets

Implement:

- indexed length and item access;
- bounds and missing-key errors;
- immutable and owned item retrieval;
- no implicit cloning of tensors inside the loader contract;
- `MapDataset` adapters for slices, arrays, and keyed datasets.

### 3.2 Iterable datasets

Implement:

- iterator-based production;
- finite and infinite iterator modes;
- streaming buffer limits;
- end-of-stream distinction from worker failure;
- sharding by worker index and worker count;
- no duplicate or missing items in a normal sharding run.

### 3.3 Samplers

Implement:

- `SequentialSampler`;
- `RandomSampler`;
- `WeightedSampler`;
- `DistributedSampler`;
- `SubsetRandomSampler`;
- `BatchSampler`.

Sampler outputs must be bounded `usize` indices. Distributed rank and shard
count validation must occur before loading.

The weighted sampler must use a deterministic PRNG and detect:

- negative weights;
- zero or non-finite total weight;
- invalid indices;
- replacement and non-replacement mismatch.

### 3.4 Collation and transformations

Implement:

- passthrough/identity collation;
- fixed-size numeric tensor batching;
- variable-size error reporting and explicit padding hooks;
- optional field-level collation;
- batching that is separate from data and sampling policy.

Batch assembly must not mutate source tensors and must preserve source dtype
where the dtype is supported.

---

## 4. Deterministic Data Loader

### 4.1 Execution model

Start with a bounded thread-worker pool. Process workers are deferred unless
existing platform-neutral infrastructure justifies the dependency.

The loader must provide:

- configurable worker count;
- configurable prefetch capacity;
- bounded batch queue;
- backpressure when the consumer falls behind;
- cancellation on consumer drop;
- one aggregated worker-failure result;
- no detached worker thread continues work after loader failure.

### 4.2 Determinism

All random behavior must derive from an explicit seed:

- loader base seed;
- sampler seed;
- worker seed;
- transform seed;
- distributed rank/epoch seed.

At each epoch, random sampler and worker seeds must be reproducible from the
base seed and epoch. The first implementation must not use global or OS RNG
state inside worker transforms.

Tests must demonstrate identical items and batches under a fixed seed and
different worker counts where worker-count independence is required.

### 4.3 Worker isolation

Dataset and transform objects must satisfy the required Rust thread traits.
The implementation must not serialize arbitrary closures.

Any worker that panics must be converted to a typed loader error. It must not
hang queue or shutdown operations. Cancellation must be immediate enough to
leave no worker pending in normal test conditions.

### 4.4 Resource behavior

Implement bounded:

- queued jobs;
- queued batches;
- in-flight tensors;
- worker allocations;
- cancellation latency.

Initial memory pressure should be controlled with a queue and no unbounded
spawn-per-item behavior.

---

## 5. Tensor Serialization Format

### 5.1 Format requirements

The default tensor format must be documented and versioned. It must contain:

- format magic;
- format major and minor version;
- endianness;
- tensor dtype;
- shape;
- storage offset and stride metadata;
- number of elements;
- payload byte length;
- payload bytes;
- checksum.

Save operations must reject unsupported dtype/layout combinations explicitly.
The first implementation should prioritize:

- Bool;
- Int8/UInt8/Int16/UInt16/Int32/UInt32/Int64/UInt64;
- Float16 metadata storage;
- BFloat16 metadata storage;
- Float32;
- Float64.

Only layouts supported by the tensor storage implementation may round-trip.
Unsupported strides must remain explicit rather than being silently
contiguousized unless a documented conversion option is selected.

### 5.2 State dict format

State dict serialization must preserve:

- ordered keys;
- tensor dtype;
- tensor shape;
- tensor stride metadata;
- tensor payload;
- missing-key and extra-key status during load.

Strict loading must:

- reject missing keys;
- reject unexpected keys;
- reject shape mismatches;
- reject dtype mismatches unless an explicit cast policy permits conversion;
- return a complete list of defects rather than failing on one key when
  practical.

Initial modules must integrate with `Linear` and `Sequential` state dict
entries. Nested names require a stable name separator and slash-free key
validation.

### 5.3 Checkpoint package

A checkpoint package must contain:

- package header and format version;
- package manifest;
- checksum per tensor payload;
- package checksum or Merkle-style manifest checksum;
- state dict entry;
- optimizer entry;
- scheduler entry;
- epoch/step metadata;
- custom metadata allowlist;
- shard descriptors.

The initial checkpoint format must be a custom binary package or a documented
archive of binary tensor files. It must not use Python pickle or arbitrary
object deserialization.

---

## 6. Checkpoint and Optimizer State

### 6.1 Model state

Checkpoint save/load must accept module state dicts and restore parameters
without direct executable payload decoding.

Load behavior must preserve:

- parameter shape;
- parameter dtype;
- requires-grad intent;
- module training/evaluation state;
- buffers if supported.

### 6.2 Optimizer state

For the initial implementation, support:

- SGD momentum and weight-decay state;
- Adam moments, velocities, step count, betas, epsilon, and weight-decay state;
- AdamW only after a decoupled implementation exists;
- learning rate;
- param-group metadata if param groups become available.

Gradients must not be checkpointed as model parameters unless explicitly
requested.

State loading must validate:

- parameter count;
- parameter order;
- element counts;
- shape;
- dtype;
- finite hyperparameters;
- optimizer type.

### 6.3 Resume

Implement checkpoint metadata containing:

- RuStorCH version;
- format version;
- model format version;
- optimizer format version;
- epoch;
- step;
- RNG seed;
- loader epoch;
- custom string metadata.

The resume API must return structured mismatch or restore information for
version, shape, dtype, and missing state.

---

## 7. Safe Deserialization

### 7.1 Default-deny security

Loading must have a fixed allowlist of:

- package types;
- tensor dtypes;
- tensor ranks;
- optimizer types;
- checkpoint fields.

Unknown fields may be stored in validated metadata but must not trigger
dynamic type construction or code execution.

### 7.2 Resource validation

Before allocation, validate:

- package maximum byte size;
- manifest entry count;
- tensor rank;
- tensor element count;
- tensor byte length;
- shard count;
- decompressed size if compression is later enabled;
- checksum size and value.

Reject integer overflow, impossible shapes, trailing payload bytes, duplicate
entries, duplicate shard names, and conflicting tensor dimensions.

### 7.3 Atomic writes

Implement:

- sibling temporary file creation;
- complete write and flush;
- checksum computation;
- rename/replace to final path;
- cleanup of interrupted temporary files;
- no final-state replacement if validation or write fails.

On platforms lacking atomic replace semantics, document and test the fallback.
Windows and Unix behavior must be exercised in CI where available.

---

## 8. I/O and Interoperability

### 8.1 NumPy

Implement `.npy` read/write for supported tensor dtypes and rank.

Validation must include:

- NumPy magic and version;
- little/big-endian handling;
- shape parsing;
- supported dtype mapping;
- header size limits;
- alignment and payload length;
- Fortran-contiguous layout handling.

Unsupported structured dtypes and object arrays must be rejected.

### 8.2 SafeTensors

Implement SafeTensors tensor and state-dict import/export.

Requirements:

- N, B, H, and F header/length validation;
- supported dtype names;
- contiguous tensor requirement or explicit layout conversion;
- duplicate tensor names;
- out-of-bounds data offsets;
- oversized header rejection;
- metadata export for format and RuStorCH version;
- no Python or arbitrary object metadata interpretation.

ONNX and third-party formats must remain behind separate, explicit adapters.

### 8.3 ONNX

Add ONNX only for a documented operation subset whose semantics can be
checked.

The initial ONNX scope should contain at most:

- tensor-only export/import;
- standard Linear and activation graphs;
- shape and dtype validation;
- fixed reference differential tests.

Do not claim general ONNX parity. Unsupported operators must return
`UnsupportedOperator`.

### 8.4 Text and tabular data

Implement:

- UTF-8 text line and full-file loading;
- explicit invalid UTF-8 error handling;
- configurable delimiters and headers;
- typed columns;
- quoted CSV fields;
- row length validation;
- streaming where memory limits permit.

### 8.5 Image and audio

Publish image support only for an existing format dependency and a
round-trip test. The initial format may be PNG or a similarly documented,
license-compatible format.

For audio, publish metadata and PCM support only for a documented sample
encoding and test fixture. If no stable dependency exists, mark the adapter
unsupported and do not add a partial implementation.

Every adapter must document:

- supported extension;
- supported encoding;
- dtype;
- shape/channel order;
- normalization behavior;
- range handling.

---

## 9. Implementation Sequence

### Phase 5A: Dataset and loader substrate

1. Add core dataset, sampler, batch sampler, collate, and transform traits.
2. Add sequential/random/weighted sampler implementations.
3. Implement bounded batching and in-memory map datasets.
4. Add iterable and streaming dataset support.
5. Implement thread workers, prefetch, cancellation, and backpressure.
6. Add deterministic seed derivation and epoch reset behavior.
7. Add distributed sampler validation and rank-aware sharding.

Exit:

- deterministic fixed-seed batches;
- worker failure tests;
- cancellation tests;
- streaming/sharding tests.

### Phase 5B: Tensor and state-dict serialization

1. Define format constants, headers, manifests, and checksum helpers.
2. Implement tensor shape/dtype/stride validation.
3. Implement tensor package save/load.
4. Implement state-dict save/load with strict and relaxed modes.
5. Integrate with current `Linear` and `Sequential` state dict output.
6. Implement size, overflow, and malformed-input validation.

Exit:

- tensor round trips for all implemented storage dtypes;
- strict state-dict mismatch tests;
- malformed and truncated input tests.

### Phase 5C: Checkpoints

1. Implement checkpoint manifest and package writing.
2. Implement atomic file replacement and interrupted-write cleanup.
3. Add SGD and Adam state serialization.
4. Add checkpoint metadata and model format versions.
5. Implement resume restore and merge tooling.
6. Implement shard descriptors and bounded multi-file validation.

Exit:

- model and optimizer state resume;
- atomic write tests;
- checksum and version mismatch tests.

### Phase 5D: I/O adapters

1. Implement NumPy `.npy`.
2. Implement SafeTensors.
3. Implement text and CSV loading.
4. Add one documented image adapter.
5. Add audio only if a stable adapter contract is ready.
6. Add ONNX adapter only if semantics are validated.

Exit:

- format documentation;
- external fixture tests;
- round-trip tests;
- unsupported-feature matrices.

### Phase 5E: Differential and end-to-end validation

1. Add a fixed CPU training and resume example.
2. Verify parameter and optimizer restoration at the exact next step.
3. Differential-test NumPy/SafeTensors values against pinned fixtures.
4. Run loader determinism tests under multiple worker counts.
5. Add benchmarks for throughput and prefetch memory.
6. Produce the Phase 5 milestone and compatibility update.

---

## 10. Testing Strategy

### 10.1 Unit tests

- dataset bounds and empty datasets;
- all sampler policies;
- batch/drop-last behavior;
- weighted sampler edge cases;
- distributed rank/size validation;
- shuffle determinism;
- worker seed derivation;
- tensor format round trips;
- state-dict strict/shape/dtype mismatches;
- checkpoint header and manifest validation;
- optimizer state round trips;
- atomic save failure cleanup;
- SafeTensors and NumPy header validation;
- text/CSV encoding and malformed row handling.

### 10.2 Worker and resource tests

- worker failure propagation;
- cancellation;
- consumer drop;
- queue backpressure;
- worker panic;
- invalid sharding;
- prefetch memory bounds;
- no leaked threads after completion.

### 10.3 Safety tests

- truncated packages;
- trailing data;
- duplicate keys;
- unknown format version;
- mismatched checksum;
- manifest count and byte-size overflow;
- impossible rank and element count;
- duplicate shard names;
- unknown dtype;
- unsupported or dangerous layouts;
- no Python object or arbitrary payload accepted.

### 10.4 Differential tests

- NumPy fixtures against Python NumPy;
- SafeTensors fixtures against a pinned library/runtime;
- tensor and state dict values against pinned PyTorch exports;
- optimizer resume step against a pinned reference;
- fixed-seed loader batches where the reference contract permits it.

No network-dependent reference can be part of the required test suite.

---

## 11. Benchmarks

Track:

- map-dataset items/second;
- iterable-dataset items/second;
- worker scaling;
- prefetch and queue memory;
- collate throughput;
- tensor save/load throughput;
- checkpoint save/load throughput;
- NumPy/SafeTensors conversion throughput.

Benchmarks must record:

- Rust and OS toolchain;
- CPU and memory;
- worker count;
- prefetch count;
- batch size;
- item shape;
- file size;
- warm and cold timings.

Benchmarks are evidence, not a substitute for correctness tests.

---

## 12. Documentation

Update:

- crate API documentation;
- root crate exports;
- compatibility matrix;
- format specification;
- checkpoint security guidance;
- data loader behavior;
- adapter support matrix;
- migration notes for model and optimizer resume;
- README examples;
- Phase 5 milestone report.

The format specification must define:

- byte order;
- header layout;
- versions;
- checksums;
- limits;
- shard behavior;
- unsupported fields;
- safe-load guarantees.

---

## 13. Compatibility Matrix

Every release entry must classify Phase 5 behavior as:

- supported;
- experimental;
- unsupported;
- not implemented;
- explicitly unsafe and prohibited.

Required matrix sections:

- dataset/sampler types;
- worker and deterministic behavior;
- tensor dtypes and layouts;
- checkpoint fields;
- module/optimizer state;
- NumPy variants;
- SafeTensors variants;
- ONNX operators and graphs;
- text/CSV/image/audio formats.

No format may be listed as supported while round-trip or security tests are
missing.

---

## 14. Phase 5 Exit Criteria

Phase 5 is complete only when:

- [ ] `rustorch-data` exports dataset, sampler, batch, collate, and loader APIs.
- [ ] Sequential, random, weighted, and distributed samplers pass tests.
- [ ] Thread workers, prefetch, backpressure, and cancellation are bounded.
- [ ] Fixed seeds produce deterministic epochs and batches.
- [ ] Worker and stream failures propagate as typed errors.
- [ ] Tensor serialization round-trips supported dtypes, shapes, and layouts.
- [ ] State-dict save/load passes strict and mismatch tests.
- [ ] `Linear` state dict can be saved to disk and restored.
- [ ] Current `Sequential` state dict behavior is explicitly supported or limited.
- [ ] SGD and Adam state resume preserve the next optimizer step.
- [ ] AdamW is not claimed as supported unless decoupled implementation exists.
- [ ] Checkpoint format has major/minor versions and a manifest.
- [ ] Checkpoint writes are atomic.
- [ ] Checksums detect corrupted tensor payloads.
- [ ] Malformed, truncated, overflowing, and unknown-type packages are rejected.
- [ ] Resource limits prevent allocation from untrusted headers.
- [ ] No arbitrary Python/Rust object deserialization path exists.
- [ ] NumPy `.npy` import/export passes pinned fixtures.
- [ ] SafeTensors import/export passes pinned fixtures.
- [ ] Text and CSV adapters have encoding and schema tests.
- [ ] Any published image/audio adapter has format documentation and round trips.
- [ ] ONNX support is absent or limited to validated semantics.
- [ ] A fixed CPU training/resume example reaches the same next step twice.
- [ ] Loader determinism and cancellation tests pass under required workers.
- [ ] Benchmarks are recorded in a stable environment.
- [ ] Compatibility matrix and format specification are complete.
- [ ] Phase 5 milestone report and sign-off are complete.

If any mandatory exit criterion is not met, Phase 5 remains incomplete.

---

## Phase 5 Sign-Off

The sign-off report must contain:

- toolchain and OS details;
- data abstraction and loader architecture;
- sampler determinism and seed behavior;
- worker resource and cancellation findings;
- tensor format specification and version;
- state-dict behavior;
- checkpoint package layout;
- optimizer state resume evidence;
- NumPy/SafeTensors fixture summary;
- I/O adapter support matrix;
- security test summary;
- benchmark environment and results;
- compatibility matrix diff;
- known limitations;
- unresolved defects;
- approval to proceed to Phase 6.

**Sign-off status:** pending implementation.
