# Implementation Prompt: Production-Grade PyTorch-Compatible Deep Learning System in Rust

## Objective

Build a complete, production-quality deep learning framework in Rust that provides PyTorch-equivalent capabilities for tensor computation, automatic differentiation, neural-network construction, data loading, optimization, distributed execution, model serialization, inference acceleration, and benchmarking.

The deliverable is not a Python wrapper around LibTorch or an experimental ML library. It must be a Rust-native system with a documented public Rust API, native tensor storage, native operators, native autograd, native module abstractions, native data pipelines, native distributed primitives, and native compiled kernels. Existing Rust crates may be reused only as carefully justified dependencies. The implementation must not hide PyTorch C++ calls behind a superficial API.

The system must aim to reproduce PyTorch's user-facing semantics and interoperability wherever practical, while stating unsupported behavior explicitly. "All PyTorch functionality" is unrealistic in a new implementation. The required scope is therefore broad, defined below, and internally complete. Every feature must have tests, benchmarks, documentation, and examples.

## Repository and Architecture Requirements

Create a well-structured Rust workspace using stable Rust. Use a Cargo workspace with this logical crate layout, unless an equally clear modular structure is justified:

- `rustorch-core`: devices, dtype system, storage, allocators, layout, tensor metadata, dispatch, streaming, synchronization, and error types.
- `rustorch-tensor`: tensor operations and views.
- `rustorch-autograd`: dynamic computation graphs, saved tensors, engine, higher-order derivatives, and grad mode.
- `rustorch-nn`: modules, parameter containers, initializers, loss functions, and functional primitives.
- `rustorch-data`: datasets, samplers, collators, data loaders, random sampling, and prefetching.
- `rustorch-optim`: SGD, Adam, AdamW, RMSprop, Adagrad, scheduling, and gradient handling.
- `rustorch-cpu`: CPU kernels, threading, vectorization, and BLAS integration.
- `rustorch-cuda`: optional CUDA backend; include kernels or vendor libraries only where licensed and portable.
- `rustorch-mps`: optional Apple device backend.
- `rustorch-compile`: graph capture, lowering, optimization, and ahead-of-time or JIT compilation.
- `rustorch-distributed`: process groups, collectives, DDP, model/ tensor parallel primitives, and RPC-like APIs where practical.
- `rustorch-serialize`: safe and portable model/ tensor serialization.
- `rustorch-io`: image, text, audio, and tabular adapters.
- `rustorch-profiling`: CPU/GPU tracing, memory profiling, counters, timelines, and benchmark utilities.
- `rustorch`: umbrella crate with a public, ergonomic API.
- `rustorch-cli`: model inspection, benchmarking, conversion, and profiling commands.
- `examples`, `tests`, `benches`, `docs`, and `tools`.

Design for strong ownership and thread safety. Prohibit undefined behavior in safe Rust. Unsafe blocks must be minimal, documented, and accompanied by allocation, aliasing, lifetime, and initialization invariants. Run Miri or its closest feasible alternative on supported safe/ unsafe boundaries.

## Tensor System

Implement a first-class `Tensor` type with:

- CPU, CUDA, MPS, and extensible device support.
- bool and all standard integer, floating-point, bfloat16, and float16 dtypes.
- float8 where hardware or emulation support is available.
- complex64 and complex128 where practical.
- quantized int8 and uint8 dtypes with affine or symmetric quantization metadata.
- sparse COO and CSR/CSC representations, with dense interoperation.
- strided, contiguous, transposed, sliced, broadcasted, and non-owning view semantics.
- arbitrary dimensions; zero-size, scalar, and ragged shapes must be handled explicitly.
- reference-counted storage and copy-on-write for mutations.
- allocator abstractions, memory pools, pinned memory, aligned allocation, and device synchronization.
- shape, stride, storage offset, dtype, layout, device, requires-grad, and namespaced metadata APIs.
- integer overflow and shape overflow checks.
- deterministic and device-specific random-number generators.
- tensors as values in Rust, safe handles across threads, and pinned memory for I/O where available.

Use Rust's type system to prevent dtype, layout, and device misuse wherever possible. Avoid silently coercing incompatible types. Define and test an explicit promotion matrix consistent with PyTorch where practical. Provide `TensorOptions`-style configuration and scalar types.

## Tensor Operations

Implement a broad operator set rather than one-off examples.

### Creation and manipulation

Creation, clone, to, reshape, flatten, squeeze, unsqueeze, permute, transpose, split, chunk, cat, stack, tile, repeat, expand, narrow, index_select, gather, scatter, masked indexing, slicing, padding, pin memory, and serialization helpers.

### Arithmetic and comparison

Elementwise arithmetic, powers, roots, logarithms, exponentials, trigonometry, hyperbolic functions, rounding, signs, comparisons, logical operations, min/max, clipping, remainder, and fused arithmetic variants.

### Reductions

Sum, mean, std, var, norm, product, median, mode, min, max, argmin, argmax, logsumexp, and topk. Support dtype arguments, keep-dimension, NaN semantics, and large-dimension overflow control.

### Linear algebra

Matrix multiply, batched matrix multiply, dot, outer, cross, solve, inverse, pseudo-inverse, determinant, trace, QR, SVD, eigen decomposition, Cholesky, triangular operations, and tensor decompositions. Use BLAS/LAPACK and accelerated vendor libraries when appropriate.

### Indexing and shape

Advanced indexing, boolean masks, in-place mutation, sorting, unique, searchsorted, histogram, where, mask select, bucketize, cummin/cummax, cumulative sums/products, and einsum-style notation.

### Randomness

Uniform, normal, random integer, Bernoulli, multinomial, categorical, exponential, gamma, Poisson, shuffling, dropout, and reproducible seeds. Support per-device and per-generator seeds plus snapshot/restore of RNG state.

### Convolution and signal processing

Conv1d/2d/3d, transpose convolution, depthwise convolution, pooling, adaptive pooling, padding, dilation, groups, unfold/fold, FFT, real FFT, STFT, spectral helpers, and N-D correlation.

### Neural-network primitives

Linear, embedding, embedding bag, normalization, activations, RNN, GRU, LSTM, attention, transformer building blocks, dropout, pooling, convolution, recurrent utilities, and initialization.

### Sparse, quantized, and mixed precision

Sparse tensor operations, sparse matmul, sparse reductions, quantize/dequantize, fake quantization, observer modules, dynamic/static quantization, quantized linear/convolution, and mixed-precision autocast policies.

## Automatic Differentiation

Implement a Rust-native reverse-mode autograd engine that supports:

- Dynamic computation graph construction.
- `requires_grad`, `grad`, `grad_fn`, `is_leaf`, `retain_grad`, and `grad_mode`.
- `backward`, `backward(retain_graph)`, `grad`, and `gradcheck`.
- Higher-order derivatives and nested grad contexts.
- Saved tensors and hooks.
- Accumulated gradients and `.zero_grad(set_to_none)`.
- No-grad and inference-mode behavior.
- Multi-output, non-scalar loss, implicit and explicit gradients, and Jacobian-vector and vector-Jacobian patterns.
- Sparse gradients, tensor views, aliasing, and copy semantics.
- Custom forward and backward operators.
- Forward-mode AD or a clearly scoped, extensible dual-number mechanism.
- Graph anomalies and numerical/shape invariant checks.
- Memory-efficient recomputation and gradient checkpointing.
- Escaping to and from a native tracing mode.

All differentiable operations must include accurate gradients, second derivatives where supported, and tests for shape and dtype. Define and test behavior for in-place operations, view mutation, and aliasing. Fail explicitly instead of accepting invalid graph construction.

## Neural Networks

Provide a `Module` trait and an ergonomic derive macro or equivalent code generation:

- `forward`.
- Parameters and named parameters.
- Buffers and named buffers.
- Submodules and nested names.
- State dict export/import.
- Train/eval mode propagation.
- `to(device)`, dtype conversion, freeze/unfreeze.
- Hooks for forward, pre-forward, backward, and state changes.
- Zeroing gradients.
- Parameter sharing.
- Lazy modules where practical.
- Weight initialization and container modules.
- `Sequential`, `ModuleList`, `ModuleDict`, `ParameterList`, `ParameterDict`, and residual helpers.
- Loss functions: MSE, L1, cross-entropy, negative-log likelihood, KL divergence, BCE, CTC, hinge, triplet, and common ranking losses.

Provide layers for convolution, pooling, linear transforms, normalization, recurrent networks, embeddings, attention, transformer encoder/decoder blocks, and common vision and NLP utilities.

## Data and I/O

Implement datasets and data loaders with:

- Iterable and map-style datasets.
- Workers, prefetch, pinning, batching, and drop-last.
- Sequential, random, weighted, distributed, and distributed weighted samplers.
- Collators and custom transforms.
- Backpressure and cancellation.
- Deterministic worker seeds.
- Parallel and async loading.
- Streaming datasets and sharded data.
- A public image, text, audio, and tabular loading API.

Provide safe model and tensor serialization. Support:

- Versioned manifest formats.
- Signed or checksummed packages.
- Safe deserialization with allowlisted operators.
- Tensor-only and state-dict formats.
- NumPy, ONNX, and SafeTensors interoperability.
- Model export/import for ONNX.
- Checkpointing, resume, shard merging, and atomic writes.
- No unsafe deserialization of arbitrary Rust or Python objects.

## Optimization

Implement:

- SGD, Adam, AdamW, RMSprop, Adagrad, Adadelta, RAdam, LAMB, and a modular custom optimizer API.
- Gradient clipping, no-grad updates, foreach and for-loop modes.
- Sparse gradients.
- Param groups and per-parameter options.
- Weight decay and decoupled weight decay.
- Learning-rate schedulers: step, multi-step, exponential, cosine, plateau, warmup, one-cycle, and lambda-based.
- Mixed-precision scaling and overflow recovery.
- Distributed optimizer variants.
- State serialization and resume.

## Compilation and Inference

Implement a tracing/ scripting-style API and a graph compiler:

- Capture dynamic graphs safely.
- Prohibit or report graph-breaking constructs.
- Type, shape, device, dtype, and branch specialization.
- Constant folding, algebraic simplification, dead-code elimination, common-subexpression elimination, kernel fusion, layout optimization, and memory planning.
- CPU and accelerator lowering.
- JIT-style graph serialization.
- Ahead-of-time compilation.
- Export to ONNX and a Rust-native IR.
- C++ or C ABI interop where practical.
- Telemetry and generated operator documentation.

Do not claim TorchScript, TorchDynamo, torch.compile, or ONNX Runtime parity unless implementation and tests establish it. Provide a compatibility matrix.

## Distributed Execution

Implement as much as practical:

- CPU and GPU process groups.
- Gloo-style TCP and shared-memory backends.
- NCCL-style GPU collective integration where licensing permits.
- All-reduce, broadcast, gather, scatter, reduce-scatter, all-gather, barrier, and point-to-point send/receive.
- Distributed data parallel with local and global gradient synchronization.
- Gradient averaging and bucketing.
- Gradient compression hooks.
- Async collectives with futures.
- Rank/world-size/process-group APIs.
- Elastic and multi-node launch utilities.
- Tensor and pipeline parallel primitives.
- FSDP-style parameter sharding if feasible.
- Distributed checkpointing and model state sharding.
- Timeout, health-check, and fault-detection APIs.
- Determinism and RNG synchronization documentation.

## API and Language Design

Expose an idiomatic Rust API while providing recognizable PyTorch concepts. Good examples include:

```rust
let x = tensor![...].requires_grad_(true);
let y = linear(x.clone(), &weight, Some(&bias));
let loss = mse_loss(y, target);
loss.backward();
```

The exact API is yours to design, but must be:

- Strongly typed where possible.
- Macro-friendly for tensor literals and einsum expressions.
- Const-rust or compile-time shape aware where practical.
- Well documented with doc examples.
- Discoverable through rustdoc and IDE hints.
- Versioned and semver governed.
- Free of global mutable state except explicitly scoped runtime state.
- Thread-safe for independent computation streams.
- Compatible with Rust async APIs for I/O and distributed operations.

A Python binding is optional. If included, wrap the Rust API instead of merely embedding CPython, and publish a clear compatibility boundary.

## Backend and Kernel Requirements

Every backend must implement a shared dispatch contract:

- Dispatch key: layout, dtype, device, autograd, sparse, quantized, and backend.
- Shape and dtype validation before kernel launch.
- Kernel registration and fallback behavior.
- Out-of-place and in-place variants.
- Contiguous and strided fast paths.
- Batched and broadcasted execution.
- Deterministic kernels.
- CPU SIMD and multi-threading.
- CUDA graphs, streams, events, and kernels where available.
- MPS and Metal kernels where available.
- Kernel fusion hooks.
- Backend-specific feature detection.
- Explicit unsupported-operation errors.

Use a custom allocator for each device and expose memory statistics and leak diagnostics. Implement reference counting, weak references, and cache management.

## Accuracy, Numerical Stability, and Edge Cases

The implementation must:

- Define IEEE behavior for NaN, infinity, signed zero, and subnormal values.
- Handle overflow and underflow explicitly.
- Provide stable implementations for logaddexp, softmax, logsumexp, loss functions, variance, norms, and exponential functions.
- Test float16, bfloat16, float32, float64, complex, and integer edge cases.
- Include random stress tests and adversarial shape tests.
- Compare against a pinned PyTorch reference version in CI.
- Store the reference version and test environment in a reproducible lockfile or container.
- Check gradient correctness by finite differences and closed-form equations.
- Reject invalid shapes, overflow, aliasing, unsupported dtype combinations, and out-of-range indices.

## Benchmarking

The repository must include a comprehensive benchmark suite and benchmark harness.

Required benchmark categories:

- Tensor construction, cloning, views, reshape, copy, and cast.
- Elementwise operations over multiple sizes and dtypes.
- Matrix multiplication and batched GEMM across CPU/GPU sizes.
- Convolutions and pooling.
- Reductions and indexing.
- Autograd forward and backward pass.
- Data loading, batching, transforms, and prefetch.
- Training throughput for representative workloads.
- Inference throughput and latency.
- Compilation and graph execution overhead.
- Distributed collective and end-to-end scaling.
- Memory allocation, peak memory, fragmentation, and cache behavior.
- Serialization/deserialization and checkpoint restore.
- Sparse and quantized operations.
- Mixed-precision operations.

Each benchmark must report:

- Engine and commit hash.
- Rust, LLVM, CPU, GPU, driver, CUDA/ Metal, BLAS, and OS versions.
- Hardware core count, memory size, and NUMA/topology data.
- Median, mean, min, max, standard deviation, and percentile latencies.
- Warmup and measurement iterations.
- Payload size and dtype.
- Single-threaded and multi-threaded variants.
- Baseline and target backend.
- Speedup, throughput, and memory usage.
- Confidence intervals or repeat-run variance.

Benchmark against PyTorch as the primary reference on identical hardware and pinned versions. Also compare against NumPy and Arrow if relevant. Store machine-readable JSON/CSV and HTML reports. Detect significant regressions in CI and publish an explicit compatibility and performance matrix.

Do not present a benchmark as a passing result unless it is reproducible, includes warmups, validates output, reports variance, and records environment details.

## Testing and Verification

Use multiple test levels:

- Unit tests for every public primitive.
- Property-based tests for shapes, broadcasting, dtype promotion, reductions, indexing, and RNG.
- Differential tests against pinned PyTorch.
- Gradcheck and higher-order gradient tests.
- Cross-backend tests.
- Sparse, quantized, complex, and mixed-dtype tests.
- Multi-threading and race tests.
- Distributed tests with 1, 2, 4, and 8 processes where infrastructure permits.
- Fault-injection tests for allocation, I/O, timeout, and network failures.
- Fuzzing for parsers, deserializers, shapes, operator arguments, and graph IR.
- Miri or a memory-safety audit for unsafe tensor and storage code.
- Sanitizers, ASan/UBSan where supported, and Kani or model checking for critical safety invariants.
- Long-running stability tests for memory leaks and fragmentation.
- CUDA/MPS test matrices when hardware is available.
- Docs and examples compiled in CI.

Target coverage but measure behavior, not percentages alone. Every operator must document supported devices, dtypes, layouts, gradients, and unsupported combinations.

## Security and Supply Chain

- Audit dependencies and pin reproducible versions.
- Enable cargo-deny for licenses and advisories.
- Sign release artifacts and checksums.
- Use safe deserialization by default.
- Validate files, shapes, allocation sizes, indices, ranks, and graph structure before execution.
- Prevent decompression, memory, and resource bombs.
- Avoid unsafe extern API defaults.
- Publish an SBOM and license inventory.
- Document threat boundaries for distributed execution and plugin loading.
- Add CI for secret scanning and dependency updates.

## Documentation

Create:

- A user guide.
- Tensor and operator reference.
- Autograd guide.
- Neural-network authoring guide.
- Data-loader guide.
- Distributed guide.
- Serialization and ONNX guide.
- Compilation and inference guide.
- CPU/CUDA/MPS backend guide.
- Migration guide for users coming from PyTorch.
- Compatibility matrix for supported PyTorch APIs.
- Benchmark methodology.
- API stability and semantic-version policy.
- Troubleshooting and diagnostics guide.
- Rustdoc examples for every common operator.

No code or API may be described as supported unless it has tests and documentation.

## CLI and Developer Tools

Provide a CLI that can:

- Create and inspect tensors.
- Run benchmark presets.
- Compare results against PyTorch.
- Profile CPU and accelerator execution.
- Inspect model graphs and state dicts.
- Convert supported model formats.
- Validate checkpoints.
- Run distributed smoke tests.
- Export operator, feature, and benchmark reports.
- Detect unsupported operations in a model.

## Suggested Implementation Plan

Deliver in these phases, each ending in a runnable release and compatibility report:

1. **Foundation**
   - Tensor metadata, storage, allocation, dtype, device, reshape, slicing, and copy.
   - CPU kernels and basic broadcasting.
   - Test infrastructure and PyTorch reference harness.

2. **Core Computation**
   - Elementwise operations, reductions, GEMM, indexing, sorting, and RNG.
   - Autograd engine and gradients for core operations.

3. **Neural Networks**
   - Parameter/module systems, activations, losses, convolution, normalization, RNN, and attention.
   - Optimizers and learning-rate schedulers.

4. **Data and Serialization**
   - DataLoader, datasets, samplers, checkpoint formats, and interoperability.

5. **Acceleration**
   - SIMD CPU optimization, CUDA/MPS backends, streams, memory pools, and mixed precision.

6. **Compiler and Export**
   - Tracing, IR, graph optimization, Rust-native runtime, and ONNX export.

7. **Distributed Execution**
   - Process groups, collectives, distributed sampler/ optimizer/ DDP, checkpointing, and elastic launch.

8. **Productization**
   - CLI, docs, benchmarks, packaging, signing, CI matrices, compatibility reports, and release automation.

At each phase, keep a visible backlog of unsupported APIs and defects. Do not mark a feature complete merely because a smoke test passes.

## Acceptance Criteria

The project is complete only when:

- A clean workspace build succeeds on stable Rust.
- `cargo test --workspace --all-features` passes on supported platforms.
- Clippy with warnings denied passes.
- Formatting, rustdoc, license, advisory, and API checks pass.
- The public API and compatibility matrix are complete enough for the documented scope.
- Reference and property tests pass across supported dtypes/devices.
- Gradients and higher-order gradients pass numerical checks.
- Training and inference examples run end to end.
- Serialization round trips preserve values and graph/model semantics.
- Distributed collectives pass one-, two-, and multi-process tests.
- Benchmark reports include reproducible environment metadata and PyTorch baselines.
- No known memory-safety, aliasing, or uninitialized-memory defects remain in core storage paths.
- Unsupported functionality is explicitly listed rather than silently emulated.
- Release binaries/ artifacts are reproducible and checksummed.

## Required Output

Create a Rust workspace containing:

- All source crates listed above or a documented equivalent.
- Unit, integration, property, differential, gradcheck, distributed, fuzz, and benchmark tests.
- Examples for tensor operations, training, transfer learning, distributed training, mixed precision, serialization, and inference.
- Benchmarks and benchmark documentation.
- CI workflows for formatting, linting, test matrices, fuzzing, docs, security, and release.
- A README with setup, supported platforms, API maturity, benchmark status, and known limitations.
- Generated or source rustdoc documentation.
- A machine-readable compatibility matrix with PyTorch API and backend status.

Begin by implementing the foundation and test harness. Produce a progress report after every milestone: files changed, features implemented, tests run, benchmark result summary, known limitations, and next steps.
