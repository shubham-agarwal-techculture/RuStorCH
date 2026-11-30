# RuStorCH Phased Implementation Plan

## Purpose

This plan converts [PYTORCH_RUST_SYSTEM_PROMPT.md](./PYTORCH_RUST_SYSTEM_PROMPT.md) into a staged implementation roadmap for a Rust-native PyTorch-compatible deep-learning system.

The project is named **RuStorCH** for planning purposes. The name may be changed before release.

## Planning Principles

- Build vertical slices. Each phase must end in a usable, tested artifact rather than isolated modules.
- Establish invariants early. Tensor metadata, storage, dispatch, dtype promotion, and error handling are prerequisites for later work.
- Compare continuously with pinned PyTorch. Differential tests are required, not optional.
- Add tests and documentation with each feature. A public API is not complete until it has tests, rustdoc, and a compatibility entry.
- Preserve Rust safety. Unsafe code requires explicit invariants and focused tests.
- Release explicit maturity levels: `unstable`, `experimental`, `supported`, and `unsupported`.
- Keep unsupported behavior visible. Never silently change dtype, shape, layout, device, or gradient semantics.
- Avoid a full distributed, CUDA, or compiler implementation before CPU correctness is established.

## Target Workspace

```text
rustorch/
  Cargo.toml
  rustorch-core/
  rustorch-tensor/
  rustorch-autograd/
  rustorch-nn/
  rustorch-data/
  rustorch-optim/
  rustorch-cpu/
  rustorch-cuda/
  rustorch-mps/
  rustorch-compile/
  rustorch-distributed/
  rustorch-serialize/
  rustorch-io/
  rustorch-profiling/
  rustorch-cli/
  rustorch/
  examples/
  tests/
  benches/
  docs/
  tools/
  compatibility/
  docker/
  .github/workflows/
```

Crate names and boundaries may be adjusted if the dependency graph remains acyclic and the public API remains coherent.

## Milestone Definition

Every milestone must produce:

1. A runnable Cargo workspace or runnable examples.
2. Passing focused tests and all applicable existing tests.
3. Updated public rustdoc.
4. A compatibility matrix entry for completed behavior.
5. A benchmark or benchmark baseline where performance is in scope.
6. A written milestone report containing changes, test results, benchmarks, limitations, and next actions.
7. A pinned dependency and toolchain state.
8. A changelog entry describing API additions or compatibility changes.

## Phase 0: Governance, Toolchain, and Repository Foundation

**Purpose:** Create the build, validation, release, and contribution infrastructure before implementation.

### 0.1 Workspace setup

- Create the Cargo workspace and all initial crate directories.
- Add stable Rust toolchain configuration.
- Add formatting, lint, test, rustdoc, and dependency policies.
- Establish semver and public-API stability rules.
- Add license, contribution, code-of-conduct, security, and changelog files.
- Configure local and CI build profiles.

### 0.2 Core engineering contracts

- Define error types and error-context conventions.
- Define cargo feature conventions for CPU, CUDA, MPS, serialization, I/O, compile, distributed, and profiling.
- Add feature matrices and platform support documentation.
- Define the minimum supported Rust version.
- Define the status labels for APIs and backends.

### 0.3 Reference environment

- Pin a PyTorch reference version.
- Add a pinned NumPy and ONNX reference environment.
- Add container or scripts for Linux CPU tests.
- Record hardware-independent and hardware-dependent environment metadata.
- Establish tolerances for numerical differential tests.

### 0.4 Validation infrastructure

- Configure unit, integration, property, differential, doctest, benchmark, and fuzz targets.
- Add cargo-deny, advisory, license, SBOM, and secret-scanning workflows.
- Add coverage reporting if it provides actionable information.
- Define CI matrices for stable Rust and relevant platforms.

### Deliverables

- Building workspace with placeholders and crate dependency boundaries.
- CI for formatting, Clippy, tests, docs, licensing, dependencies, and secrets.
- PyTorch differential-test harness.
- Compatibility and benchmark-report templates.

### Exit criteria

- Clean checkout builds with the default feature set.
- All placeholder crates pass formatting and unit-test discovery.
- Reference PyTorch can be started reproducibly in CI or via a documented container.
- One nontrivial tensor result can be compared against PyTorch in an integration test.

---

## Phase 1: Tensor Metadata, Storage, and CPU Foundation

**Purpose:** Implement the memory and metadata foundation used by every later subsystem.

### 1.1 Dtype system

Implement explicit representations for:

- Boolean.
- Standard signed and unsigned integers.
- Float16 and bfloat16.
- Float32 and float64.
- Complex64 and complex128.
- Quantized integer dtypes.

Add:

- Dtype size and alignment.
- Dtype names and parsing.
- Dtype promotion rules.
- Scalar conversion and overflow behavior.
- Explicit cast and rejection policies.

### 1.2 Shape and layout

Implement:

- `Shape`, `Strides`, and dimension metadata.
- Scalars, empty tensors, and zero-sized dimensions.
- Contiguous and discontiguous layout detection.
- Storage offset and storage-size calculations.
- Broadcast shape resolution.
- Integer overflow and allocation-size checks.
- Shape and stride canonicalization.

### 1.3 Storage and devices

Implement:

- Reference-counted device storage.
- Copy-on-write metadata.
- CPU allocator and basic memory pool.
- Aligned allocation.
- Tensor views and slice offset tracking.
- Device and layout enums.
- Basic CPU and accelerator synchronization interfaces.
- Memory statistics and allocation diagnostics.

### 1.4 Tensor API

Implement:

- Tensor construction for slices and arrays.
- Scalar conversion.
- Clone and shallow-view behavior.
- `reshape`, `view`, `squeeze`, `unsqueeze`, `flatten`, `transpose`, and `permute`.
- `narrow`, `slice`, `contiguous`, and `to_contiguous`.
- `dtype`, `device`, `shape`, `stride`, `ndim`, `numel`, and `is_contiguous`.
- Explicit copy, cast, and `TensorOptions`.

### 1.5 Dispatch skeleton

Implement an internal operator registry with:

- Layout and dtype dispatch keys.
- Device dispatch keys.
- Shape and dtype validation.
- Registered kernels and explicit unsupported-operation errors.
- Out-of-place and in-place dispatch.
- Basic contiguous kernels and a fallback policy.

### Testing

- Unit tests for shape, strides, offsets, storage, and casts.
- Property tests for broadcast compatibility and view/reshape equivalence.
- Miri or equivalent checks for storage and unsafe slicing boundaries.
- Differential tests for tensor construction and view behavior against PyTorch.
- Allocation-failure and integer-overflow tests.

### Exit criteria

- CPU tensor values can be created, cloned, reshaped, transposed, sliced, cast, and compared.
- Storage aliasing and copy-on-write behavior is verified.
- Invalid shape and allocation values fail safely.
- No public tensor operation silently coerces incompatible devices or dtypes.

---

## Phase 2: Core CPU Operators and Linear Algebra

**Purpose:** Provide a sufficiently complete CPU compute substrate for early training and inference.

### 2.1 Elementwise operations

Implement arithmetic, comparison, logical operations, clamp, minimum/maximum, powers, roots, signs, rounding, trigonometric functions, logarithms, exponentials, and fused arithmetic.

### 2.2 Broadcasting

Implement:

- Tensor-tensor broadcasting.
- Scalar-tensor operations.
- Broadcasting across arbitrary dimensions.
- Non-contiguous broadcast iteration.
- In-place shape validation.

### 2.3 Reductions

Implement:

- Sum, mean, product, min, max, argmin, argmax.
- Norm, standard deviation, variance, logsumexp.
- Median, mode, and topk.
- `dim`, `keepdim`, dtype, and NaN semantics.

### 2.4 Indexing and manipulation

Implement:

- Index select, gather, scatter, masked select, and boolean indexing.
- `where`, split, chunk, cat, stack, tile, repeat, and expand.
- Sorting, unique, searchsorted, histogram, cumulative operations.
- Slice assignment and advanced assignment validation.

### 2.5 Randomness

Implement deterministic CPU generators for:

- Uniform and normal distributions.
- Random integers.
- Bernoulli and multinomial sampling.
- State save and restore.
- Global and per-generator seeding.

### 2.6 Linear algebra

Implement:

- Dot, outer, matrix-vector, and matrix-matrix multiplication.
- Batched matrix multiplication.
- BLAS integration behind the kernel interface.
- Trace, determinant, inverse, solve, QR, SVD, and Cholesky.
- Degenerate, singular, and non-contiguous matrix tests.

### 2.7 Numerical reliability

Implement stable kernels for:

- Softmax and logsoftmax.
- Logsumexp.
- Variance and standard deviation.
- Loss-relevant reductions.
- Float16/bfloat16 promotion and rounding behavior.

### Testing

- Differential tests for each operator across supported shapes and dtypes.
- Property tests for associativity-sensitive edge cases and broadcast shapes.
- Random stress tests.
- NaN, infinity, signed-zero, overflow, and underflow tests.
- Thread-safety and repeated-seed tests.

### Exit criteria

- Broad CPU elementwise, reduction, indexing, RNG, and GEMM coverage.
- Numerically stable operations match PyTorch tolerances on fixed test vectors.
- Kernel dispatch and dtype support are encoded in the compatibility matrix.

---

## Phase 3: Autograd and Higher-Order Differentiation

**Purpose:** Build reverse-mode differentiation and custom gradient support.

### 3.1 Graph representation

Implement:

- Leaf and non-leaf nodes.
- `requires_grad` propagation.
- `grad_fn`, `grad`, and `is_leaf`.
- Saved-tensor handles.
- Graph reference-counting and graph retention.
- Topological traversal and gradient accumulation.

### 3.2 Gradient engine

Implement:

- Scalar and vector backward.
- `retain_graph`.
- `retain_grad`.
- No-grad and inference modes.
- Scoped grad contexts.
- Accumulated gradients and set-to-none behavior.
- Multi-output node support.
- Sparse gradient paths.

### 3.3 Operator gradients

Start with core differentiable operations:

- Elementwise arithmetic.
- Matrix multiplication and batched matrix multiplication.
- Reductions.
- Reshape and view operations.
- Cat, split, stacking, transpose, and permutation.
- Indexing and gather/scatter where feasible.
- RNG-disabled-gradient behavior.

### 3.4 Advanced behavior

Implement:

- Higher-order gradients.
- Forward AD or a clearly bounded dual-number mechanism.
- Custom forward/backward operations.
- Gradient hooks.
- Graph anomaly detection.
- Gradient checkpointing.
- In-place and view mutation checks.

### 3.5 Numerical verification

Add:

- Gradcheck for scalar and vector results.
- Finite-difference tests.
- Closed-form gradient tests.
- Higher-order derivative tests.
- Differential tests against PyTorch where a mapping exists.

### Exit criteria

- A multilayer linear model can train in CPU mode.
- Core backward operations pass gradcheck.
- Invalid graph mutation and aliasing fail explicitly.
- Higher-order gradients work for a documented subset.

---

## Phase 4: Neural Network Modules and Optimizers

**Purpose:** Convert tensor and autograd primitives into a practical training framework.

### 4.1 Module system

Implement:

- `Module` or equivalent trait.
- Parameter and buffer containers.
- Named parameter and buffer traversal.
- Submodule registration.
- Train/eval propagation.
- State-dict export/import.
- Dtype and device conversion.
- Parameter freezing.
- Parameter sharing.
- Forward hooks and backward hooks.

### 4.2 Containers and initialization

Implement:

- Sequential, module list/dict, and parameter containers.
- Kaiming, Xavier, uniform, normal, orthogonal, and constant initialization.
- Lazy module stubs or a documented unsupported list.

### 4.3 Layers

Implement in stages:

- Linear and embedding.
- Batch, layer, instance, and group normalization.
- ReLU, GELU, SiLU, sigmoid, tanh, and softmax.
- Convolution and pooling 1D/2D/3D.
- Dropout.
- Padding and unfold/fold.
- RNN, GRU, and LSTM.
- Attention and transformer encoder/decoder blocks.

### 4.4 Losses

Implement MSE, L1, cross entropy, NLL, BCE, KL divergence, CTC, hinge, triplet, and ranking losses. Add stable numerical implementations and gradient tests.

### 4.5 Optimizers

Implement:

- SGD and SGD with momentum.
- Adam and AdamW.
- RMSprop.
- Adagrad and Adadelta.
- Param groups.
- Sparse-gradient handling.
- Gradient clipping.
- State save/restore.

### 4.6 Schedulers

Implement step, multistep, exponential, cosine, plateau, warmup, one-cycle, and lambda schedulers.

### Testing

- Module behavior and state-dict round trips.
- Train/eval propagation.
- Convolution and recurrent shape tests.
- Optimizer differential tests against PyTorch.
- State restore and repeated-step tests.
- End-to-end CPU training examples.

### Exit criteria

- A stateful model can be trained, evaluated, serialized, restored, and evaluated again.
- Optimizer and scheduler state survive checkpoint resume.
- Differentiated NN modules have tested gradients.

---

## Phase 5: Data, I/O, and Serialization

**Purpose:** Build deterministic, scalable input pipelines and safe model persistence.

### 5.1 Data abstractions

Implement:

- Map-style and iterable datasets.
- Sequential, random, weighted, and distributed samplers.
- Collators and transforms.
- Batch and drop-last behavior.
- Worker prefetch and cancellation.

### 5.2 Data loader runtime

Implement:

- Thread or process workers.
- Backpressure.
- Pinned-memory hooks.
- Deterministic worker seeds.
- Async loading.
- Streaming and sharded datasets.

### 5.3 I/O adapters

Add adapters for:

- NumPy.
- Image files.
- Plain text and tokenized text.
- Audio metadata and PCM data.
- CSV and tabular data.

Only publish adapters that have format documentation and round-trip tests.

### 5.4 Model serialization

Implement:

- Versioned checkpoint format.
- Tensor and state-dict format.
- Checksums and package manifests.
- Atomic writes.
- Safe deserialization allowlists.
- Sharded checkpoints.
- Resume and merge tooling.

### 5.5 Interoperability

Add:

- SafeTensors import/export.
- NumPy import/export.
- ONNX import/export where semantics can be validated.
- Tensor-only format conversion.

### Testing

- Deterministic loader tests.
- Worker-failure and cancellation tests.
- Resource and backpressure tests.
- Checksum, manifest, malformed-input, and version-mismatch tests.
- Differential tensors and state dict round trips.

### Exit criteria

- Data loader can prefetch and train a model without nondeterministic seed drift.
- Model/checkpoint round trips preserve parameters and optimizer state.
- Unsafe deserialization paths are absent or explicitly prohibited.

---

## Phase 6: CPU Performance and Accelerator Backend

**Purpose:** Improve throughput and add optional device backends.

### 6.1 CPU performance

- Add contiguous and strided kernel fast paths.
- Add SIMD kernels for common elementwise and reduction operations.
- Add multi-threaded batched operations.
- Integrate GEMM and LAPACK implementations.
- Tune memory layout and vectorization.
- Add CPU memory pools and allocator statistics.

### 6.2 CUDA

Implement only after CPU behavior is stable:

- Device memory allocation and peer access.
- Streams and events.
- Synchronization.
- Basic elementwise kernels.
- Reduction and GEMM integration.
- Cuda graphs if available.
- Autograd backend dispatch.
- CUDA memory and leak diagnostics.

### 6.3 MPS

Implement a bounded Apple backend:

- Metal allocator and buffers.
- Device synchronization.
- Basic kernels and GEMM.
- Dispatch fallback rules.
- Cross-platform test gating.

### 6.4 Backend infrastructure

- Backend capability discovery.
- Mixed-precision policies.
- Float16 and bfloat16 casts.
- Quantized tensor and kernel hooks.
- Backend-specific benchmark metadata.

### Testing

- Cross-backend output differential tests.
- Stream and event lifetime tests.
- Memory pool and allocator stress tests.
- CUDA/MPS test matrices on available hardware.
- Mixed-precision gradient and overflow tests.

### Exit criteria

- CPU benchmarks show and retain defined baselines.
- CUDA or MPS feature set is clearly documented as experimental/supported.
- Cross-backend computations match CPU reference tolerances.

---

## Phase 7: Sparse, Quantized, and Mixed-Dtype Expansion

**Purpose:** Extend the complete tensor system beyond dense float32 workflows.

### 7.1 Sparse tensors

- COO representation and basic operations.
- CSR/CSC representation.
- Sparse matmul and reductions.
- Sparse/dense interoperation.
- Sparse autograd and gradients.

### 7.2 Quantization

- Quantized storage and scale/zero-point metadata.
- Quantize/dequantize and fake quantization.
- Observer modules.
- Dynamic and static quantization.
- Quantized linear and convolution.
- Quantized autograd behavior or explicit non-grad status.

### 7.3 Complex and float8

- Complex arithmetic and LAPACK subsets.
- Float8 emulation or backend-supported operations.
- Complex gradient and conjugation rules.
- Dtype promotion tests.

### 7.4 Mixed precision

- Autocast contexts.
- Loss scaling.
- Overflow detection.
- FP16/BF16 optimizer updates.
- Mixed-precision serialization.

### Exit criteria

- Sparse and quantized operations have reference tests and compatibility matrices.
- Mixed precision completes forward, backward, and optimizer steps reliably.
- Unsupported dtype/device combinations produce explicit errors.

---

## Phase 8: Compiler, Graph Capture, and Export

**Purpose:** Add tracing, graph optimization, graph serialization, and inference export.

### 8.1 Capture

- Define a Rust-native graph IR.
- Implement a trace API.
- Detect and report graph-breaking operations.
- Record shapes, dtypes, devices, constants, and branches.
- Support graph versioning.

### 8.2 Lowering and optimization

Implement:

- Constant folding.
- Algebraic simplification.
- Dead-code elimination.
- Common-subexpression elimination.
- Kernel fusion.
- Layout propagation.
- Memory planning.
- CPU and accelerator lowering.

### 8.3 Runtime

- Ahead-of-time graph loading.
- JIT-style graph execution.
- Shape and dtype specialization.
- Graph caching.
- Profiling and error annotations.

### 8.4 Export and interop

- ONNX export.
- Safe graph serialization.
- C ABI and C++ interop.
- Operator support and validation reports.

### Testing

- Trace and replay parity tests.
- Graph optimization differential tests.
- Export round trips.
- Unsupported graph constructs.
- AOT performance and startup benchmarks.

### Exit criteria

- Tracing and replay work for documented linear and convolutional models.
- Exported graphs pass PyTorch/ONNX reference tests when supported.
- No claim of TorchScript or torch.compile parity is made beyond verified coverage.

---

## Phase 9: Distributed Execution

**Purpose:** Add multi-process and accelerator distributed primitives.

### 9.1 Process groups

- Rank, world size, and process-group APIs.
- Timeout and health checking.
- TCP/shared-memory CPU backend.
- NCCL-style accelerator backend integration.

### 9.2 Collectives

Implement all-reduce, broadcast, gather, scatter, reduce-scatter, all-gather, barrier, send, and receive. Add asynchronous collective handles and cancellation rules.

### 9.3 Distributed training

- Distributed sampler.
- Distributed DDP wrapper.
- Gradient bucketing and averaging.
- Gradient hooks and compression.
- Distributed optimizer state.
- Distributed checkpointing.

### 9.4 Parallelism

Add a clearly bounded implementation of:

- Tensor-parallel primitives.
- Pipeline-parallel primitives.
- FSDP-style sharding if feasible.
- Sharded model state merge and restore.

### 9.5 Reliability

- Elastic launch utility.
- Fault detection.
- Determinism and RNG synchronization guidance.
- Timeout and retry policies.

### Testing

- One-, two-, four-, and eight-process smoke tests.
- CPU collective reference tests.
- GPU collective tests where hardware exists.
- Distributed DDP convergence tests.
- Network fault and timeout tests.
- Rank-specific RNG tests.

### Exit criteria

- DDP-style training converges across local processes.
- Collectives pass shape, dtype, and ordering tests.
- Distributed checkpoints restore consistently.

---

## Phase 10: Benchmarking, Profiling, and CLI

**Purpose:** Establish reproducible performance, observability, and developer tooling.

### 10.1 Benchmark harness

Add benchmarks for:

- Tensor creation, clone, views, casts, and reshapes.
- Elementwise operations and reductions.
- GEMM and batched GEMM.
- Convolution and pooling.
- Indexing and sorting.
- Autograd forward/backward.
- Data loading and batching.
- Training throughput.
- Inference latency.
- Compiler overhead.
- Distributed collectives.
- Memory allocation and fragmentation.
- Serialization and sparse/quantized operations.

### 10.2 Environment reporting

Record:

- Commit hash and engine version.
- Rust and LLVM versions.
- CPU/GPU/driver and OS versions.
- BLAS and backend versions.
- Core count, memory, NUMA, and topology.
- Warmup and measurement count.
- Median, mean, variance, percentiles, throughput, and memory.
- PyTorch comparison baseline.

### 10.3 Profiling

- CPU trace output.
- Accelerator events and timelines.
- Autograd graph timing.
- Allocator and peak-memory reporting.
- Kernel, copy, synchronization, and I/O counters.

### 10.4 CLI

Add commands for:

- Tensor creation and inspection.
- Benchmark presets.
- PyTorch comparison.
- Profiling.
- Graph and state-dict inspection.
- Format conversion.
- Checkpoint validation.
- Distributed smoke tests.
- Compatibility report export.

### Testing

- Benchmark output schema tests.
- Reproducible-run tests.
- Regression thresholds.
- Environment capture tests.

### Exit criteria

- All benchmark categories execute and emit machine-readable reports.
- PyTorch comparisons use pinned versions and identical workloads.
- CI rejects statistically significant reproducible regressions.

---

## Phase 11: Hardening, Security, and Production Release

**Purpose:** Complete quality, safety, packaging, and release requirements.

### 11.1 Memory safety

- Audit every unsafe block.
- Document allocation, aliasing, lifetime, synchronization, and initialization invariants.
- Run Miri where feasible.
- Run sanitizers for supported C and Rust boundaries.
- Use model checking for critical invariants where justified.

### 11.2 Serialization safety

- Validate all manifests, offsets, shapes, and allocation sizes.
- Enforce operator and dtype allowlists.
- Prevent decompression, allocation, and input-count bombs.
- Make model loading failure explicit and recoverable.

### 11.3 Supply chain

- Pin dependencies.
- Run cargo-deny.
- Publish SBOM and license inventory.
- Sign release artifacts and checksums.
- Scan secrets and vulnerable dependencies.
- Document plugin and distributed threat boundaries.

### 11.4 Stability

- Complete API review.
- Deprecate or remove accidental APIs.
- Generate rustdoc and API snapshots.
- Publish release compatibility and performance matrices.

### 11.5 Reliability

- Fuzz shapes, operator arguments, graph IR, and deserializers.
- Run fault-injection tests.
- Add long-duration allocator and distributed stability tests.
- Verify deterministic execution for supported operations.

### Exit criteria

- Release checklist is complete.
- All known core memory-safety concerns are resolved or excluded.
- A clean release build is reproducible.
- Signed artifacts and SBOM are available.

---

## Cross-Phase Testing Matrix

| Validation | Required cadence | Minimum scope |
|---|---|---|
| Cargo format and Clippy | Every change | Workspace default features |
| Unit tests | Every change | Crate or affected workspace |
| Integration tests | Every merge | Workspace default features |
| Property tests | Daily and release | Shapes, broadcast, promotion, indexing, RNG |
| PyTorch differential tests | Daily and release | Pinned PyTorch parity subset |
| Gradcheck | Every autograd change | Scalar and vector operations |
| Memory safety | Every storage change | Miri or audited equivalent |
| Backend tests | Daily on hardware | CPU plus available accelerator |
| Distributed tests | Daily on infrastructure | 1, 2, 4, and 8 processes |
| Fuzz tests | Continuous/nightly | Parser, deserializer, shapes, graph IR |
| Benchmarks | Nightly and release | Defined benchmark presets |
| Security checks | Every merge/release | Dependencies, licenses, secrets, artifacts |

## Feature-Gate Strategy

Recommended feature gates:

- `std`
- `cpu`
- `cuda`
- `mps`
- `complex`
- `sparse`
- `quantized`
- `mixed_precision`
- `compile`
- `distributed`
- `serialize`
- `io`
- `profiling`
- `cli`

Keep default builds usable and lightweight. Accelerator crates must compile, if selected, from a documented toolchain and SDK. Unsupported combinations must fail at build or runtime with actionable diagnostics.

## Dependency and API Review Gates

Before adding a third-party dependency:

- Verify license and maintenance.
- Verify Rust safety and feature boundaries.
- Evaluate whether it bypasses RuStorCH dispatch or dtype semantics.
- Pin and audit it.
- Record a rationale in the dependency design record.

Before exposing a public API:

- Document supported devices, dtypes, layouts, gradients, and errors.
- Add unit and differential tests.
- Add rustdoc examples.
- Add a compatibility-matrix entry.
- Review semver impact and stability level.

## Benchmark and Regression Policy

A benchmark result is valid only if it:

- Uses a pinned environment and commit.
- Includes warmups and repeated runs.
- Validates output.
- Reports standard deviation or confidence bounds.
- Includes percentile and throughput data.
- Records memory and peak memory.
- Compares with a pinned PyTorch version on identical hardware.

CI should report a warning for unexpected variance and fail only for statistically robust, reproducible regressions. The threshold must be configurable per benchmark and documented.

## Initial Executable Slices

### Slice A: Tensor proof

- Tensor storage and metadata.
- CPU creation, clone, reshape, transpose, slice, and copy.
- Elementwise add and multiply.
- Sum and matrix multiplication.
- PyTorch differential tests.

### Slice B: Autograd proof

- Linear operation and MSE loss.
- Backward propagation.
- Adam or SGD.
- Train and evaluate a small model.

### Slice C: Persisted model proof

- State-dict export/import.
- Checkpoint resume.
- Tensor/NumPy round trip.
- Safe manifest validation.

### Slice D: Data pipeline proof

- Dataset and collator.
- Deterministic sampler.
- Batched data loader.
- CPU training with prefetch.

### Slice E: Accelerator proof

- GPU or MPS allocation.
- Elementwise operation.
- GEMM.
- Cross-device copy.
- Differential test.

### Slice F: Distributed proof

- Process group setup.
- All-reduce.
- DDP-style two-process gradient synchronization.
- Distributed checkpoint round trip.

## Dependency Graph

```text
rustorch-core
  -> rustorch-tensor
  -> rustorch-cpu
  -> rustorch-cuda
  -> rustorch-mps
  -> rustorch-autograd
  -> rustorch-nn
  -> rustorch-optim
  -> rustorch-data
  -> rustorch-serialize
  -> rustorch-compile
  -> rustorch-distributed
  -> rustorch (umbrella)
  -> rustorch-cli

rustorch-profiling
  -> all runtime crates

rustorch-io
  -> rustorch-data
  -> rustorch-serialize
```

Keep this dependency graph acyclic. Kernel backends should depend on core abstractions and register implementations without requiring the umbrella crate.

## Release Phases

| Release | Meaning | Main contents |
|---|---|---|
| 0.1 | CPU tensor foundation | Storage, views, basic kernels, reference tests |
| 0.2 | Core computation | Elementwise, reductions, indexing, RNG, GEMM |
| 0.3 | Autograd | Reverse-mode engine and core gradients |
| 0.4 | Training | Modules, losses, optimizers, schedulers |
| 0.5 | Persistence and data | Loaders, state dicts, safe checkpoints |
| 0.6 | Acceleration | SIMD CPU, mixed precision, one accelerator |
| 0.7 | Compilation | Trace, IR, optimization, graph serialization |
| 0.8 | Distributed | Collectives, DDP, distributed checkpoint |
| 1.0 | Bounded production release | Documented supported matrix, benchmarks, packaging |

Version 1.0 must mean correctness and support for a clearly documented surface, not feature parity with every PyTorch API.

## Milestone Reporting Template

For every milestone, produce:

```markdown
# Milestone Report

## Summary
- Phase:
- Release:
- Commit:
- Date:

## Files changed
- ...

## Implemented
- ...

## Tests
- Passed:
- Failed:
- Added:

## Benchmarks
- Workload:
- Environment:
- RuStorCH result:
- PyTorch result:
- Comparison:

## Compatibility
- Newly supported:
- Updated:
- Explicitly unsupported:

## Defects and risks
- ...

## Next steps
- ...
```

## Master Acceptance Checklist

- [ ] Stable-Rust workspace builds from a clean checkout.
- [ ] Default and all-feature test suites pass on supported platforms.
- [ ] Formatting, Clippy, rustdoc, license, advisory, and API checks pass.
- [ ] Tensor, storage, and autograd safety invariants are documented and tested.
- [ ] Core tensors match pinned PyTorch values and gradients.
- [ ] CPU, accelerator, and distributed behavior has a compatibility matrix.
- [ ] Training and inference examples run end to end.
- [ ] Data loading is deterministic under documented seed rules.
- [ ] Checkpoints and model formats round-trip safely.
- [ ] Graph tracing or compilation supports a documented model subset.
- [ ] Distributed collectives and DDP pass local multi-process tests.
- [ ] Benchmarks emit machine-readable, reproducible reports.
- [ ] Security, supply-chain, and release artifacts are complete.
- [ ] Unsupported APIs are listed explicitly.
- [ ] Release is signed, checksummed, documented, and reproducible.
