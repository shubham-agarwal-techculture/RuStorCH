# RuStorCH Remaining Work: Complete Implementation Plan

## Purpose

This document defines how to complete every substantial gap identified in the
existing milestone reports and make RuStorCH suitable for a broader,
production-grade Rust deep-learning workflow.

It is not a promise that every PyTorch behavior can be reproduced. It is an
implementation contract that requires each newly claimed surface to have:

- a documented Rust API;
- a typed unsupported path;
- unit, integration, property, and differential tests;
- rustdoc;
- compatibility-matrix entries;
- benchmark metadata where performance is in scope;
- serialization and state-restoration behavior where applicable;
- a changelog entry;
- a milestone report and sign-off;
- no silent dtype, layout, shape, device, alias, or graph-semantic coercion.

This plan covers:

- tensor foundation repairs and incomplete kernels;
- the full differential-test infrastructure;
- autograd completeness;
- neural-network, loss, initialization, and optimizer breadth;
- data pipelines and I/O;
- native acceleration;
- sparse, quantized, complex, float8, and mixed-precision support;
- compiler, graph, ONNX, C ABI, and C++ coverage;
- distributed execution;
- profiling and benchmark delivery;
- cross-cutting safety and release requirements.

## Focused design and implementation plans

These companion documents decompose the unfinished backend and dtype work into
independently reviewable designs with phases, validation gates, and acceptance
criteria:

- [Native CUDA](./RUSTORCH_CUDA_IMPLEMENTATION_PLAN.md)
- [Native Apple MPS](./RUSTORCH_MPS_IMPLEMENTATION_PLAN.md)
- [TCP distributed transport](./RUSTORCH_TCP_IMPLEMENTATION_PLAN.md)
- [Distributed data parallel](./RUSTORCH_DDP_IMPLEMENTATION_PLAN.md)
- [ONNX import/export](./RUSTORCH_ONNX_IMPLEMENTATION_PLAN.md)
- [Complex tensors](./RUSTORCH_COMPLEX_IMPLEMENTATION_PLAN.md)
- [Float8](./RUSTORCH_FLOAT8_IMPLEMENTATION_PLAN.md)
- [Sparse tensors and autograd](./RUSTORCH_SPARSE_IMPLEMENTATION_PLAN.md)
- [Quantization](./RUSTORCH_QUANTIZATION_IMPLEMENTATION_PLAN.md)

---

## 1. Current Baseline

The repository has working experimental implementations for:

- dense CPU tensors;
- selected broadcasting and shape operations;
- copy-on-write storage;
- selected elementwise operations and reductions;
- basic dot, outer, matmul, and trace;
- dynamic reverse-mode autograd for a bounded operation set;
- `Linear`, `ReLU`, `Sigmoid`, `Sequential`, MSE, L1, BCE, SGD, Adam, and
  `StepLR`;
- in-memory datasets, samplers, and synchronous batch iteration;
- tensor/state-dict/checkpoint serialization;
- NumPy `.npy`, text, and CSV adapters;
- a sparse COO substrate;
- per-tensor affine/symmetric quantization;
- CPU graph IR, Linear tracing, replay, DCE, graph serialization,
  protobuf encoding, C ABI, C++ declarations, and software accelerator
  reference runtimes.

The following remain materially incomplete:

- live view alias semantics;
- the complete broadcast kernel and promotion system;
- batched GEMM and advanced linear algebra;
- sorting, scatter/gather, search, unique, histogram, and cumulative families;
- retained graphs and higher-order differentiation;
- complete module and optimizer coverage;
- configurable multi-worker pools, worker seeds, asynchronous loading, and
  pinned-memory hooks (bounded single-worker prefetch is now implemented);
- native CUDA/MPS runtime implementations;
- CSR/CSC, sparse autograd, complex, float8, and mixed-precision dispatch;
- quantized training and kernels;
- broad graph capture and optimization;
- shared-memory process groups, accelerator collectives, DDP, and distributed
  checkpointing (in-process collectives and bounded TCP barrier/all-reduce are
  implemented);
- measured profiling and benchmark infrastructure;
- machine-readable and reproducible PyTorch differential coverage.

---

## 2. Guardrails

Before implementation, every workstream must follow these invariants:

1. A public API is unsupported until an implementation, tests, docs, and
   compatibility status exist.
2. Unsupported behavior returns a typed error; it is never silently coerced.
3. Dtype promotion is centralized and versioned.
4. Shape and stride operations use checked arithmetic.
5. Copy-on-write and view alias behavior have one documented mutation model.
6. Graph and autograd mutation use graph-version or saved-tensor checks.
7. Backend kernels preserve dtype, layout, device, and autograd semantics.
8. Serialization is allowlisted, checksummed, resource-bounded, and
   versioned.
9. Unsafe code is isolated, documented, Miri-tested where feasible, and
   reviewed for aliasing and lifetime errors.
10. No milestone is complete from unit tests alone; differential, security,
    compatibility, benchmark, rustdoc, and workspace validation are required.

---

## 3. Dependency-Ordered Implementation Sequence

The repository should implement in this order:

1. Cross-cutting contracts and validation.
2. Tensor storage, layouts, promotion, indexing, and batched kernels.
3. Autograd graph and backward completeness.
4. Neural-network modules and optimizer completeness.
5. Data, I/O, optimizer state, and serialization expansion.
6. Native CPU acceleration and backend infrastructure.
7. Sparse, quantized, complex, float8, and mixed dtype support.
8. Compiler capture, lowering, optimization, ONNX, ABI, and native backend
   integration.
9. Distributed execution.
10. Profiling, benchmarks, CLI, release automation, and final sign-off.

Phases must not be skipped merely because an isolated API exists.

---

## 4. Workstream A: Repository and Validation Foundation

### A1. License and Supply Chain

- replace the Apache License placeholder with the complete text;
- generate and review a Python dependency lock;
- make `cargo-deny` pass in local and CI environments;
- add pinned-toolchain verification;
- add SBOM generation and artifact signing;
- add secret and license scanning;
- define supported-release and nightly workflows.

### A2. Compatibility Matrix

Update `compatibility/matrix.yaml` to separate:

- status;
- API operation;
- dtype;
- layout;
- device;
- autograd behavior;
- serialization format;
- backend;
- hardware;
- maturity.

Correct stale entries for data, serialization, compiler, CUDA, MPS,
distributed execution, sparse, quantized, complex, float8, and mixed precision.

### A3. Reference Environment

- pin PyTorch, NumPy, ONNX, ONNX Runtime, Rust, LLVM, OS, and GPU toolchain
  versions;
- generate machine-readable environment metadata;
- add CPU, CUDA, MPS, and skip matrices;
- define absolute/relative tolerances for all dtype families;
- publish fixture manifests and random seeds;
- make unavailable hardware produce explicit skip artifacts, never pass reports.

### A4. Validation Infrastructure

Add or complete:

- unit tests;
- integration tests;
- property tests;
- deterministic fuzz targets;
- Miri or a documented closest alternative;
- allocation-failure tests;
- integer-overflow tests;
- cross-platform atomic tests;
- unsafe-boundary lifetime tests;
- sanitizer targets where supported;
- machine-readable benchmark outputs;
- compatibility-matrix validation.

**Exit for A**

- no placeholder license or reference lock;
- validation commands pass on a clean checkout;
- unavailable hardware is explicit;
- every public implementation status matches the compatibility matrix.

---

## 5. Workstream B: Tensor and CPU Foundation Completion

### B1. Storage and View Semantics

Choose and implement one complete alias policy:

- live shared-storage alias mutation; or
- copy-on-write views with an explicit API contract.

Recommended implementation:

- preserve copy-on-write for safe detached clones;
- implement shared view mutation only after alias provenance and version
  counters are complete;
- reject mutation of tensors participating in active autograd graphs unless
  a valid in-place policy exists;
- expose storage, offset, alias, and version metadata internally;
- test slice, transpose, permute, reshape, narrow, expand, and broadcast views.

### B2. Dtype and Promotion

Implement:

- one promotion table shared by elementwise, reduction, matmul, indexing,
  casting, and autograd;
- float16/bfloat16 reference casts;
- integer overflow and scalar-conversion rules;
- explicit complex/float8 promotion only as storage is implemented;
- quantized promotion and explicit quantize/dequantize boundaries;
- promotion result type APIs;
- machine-readable promotion fixtures.

### B3. Shape and Broadcasting

Implement or replace ad hoc shape logic with shared:

- broadcast shape resolution;
- broadcast iterator;
- stride-aware logical indexing;
- checked numel and offset calculations;
- non-contiguous read/write loops;
- zero-sized dimension behavior;
- arbitrary-rank reshape and permute;
- negative slice policy or explicit unsupported status.

### B4. Elementwise Operations

Complete:

- remainder and modulo;
- absolute;
- minimum/maximum;
- all rounding families;
- reciprocal;
- hyperbolic functions;
- logical and bitwise operations;
- fused add/multiply/subtract variants;
- in-place variants;
- scalar-tensor overloads;
- float16/bfloat16 kernels;
- NaN, infinity, signed-zero, and overflow tests.

### B5. Reductions and Statistics

Implement or complete:

- product;
- std/var;
- norm families;
- median and mode;
- full min/max;
- arg reductions;
- all axes and keepdim behavior;
- dtype arguments;
- NaN policies;
- stable large-dimension reductions;
- strided reduction kernels.

### B6. Indexing and Shape Manipulation

Implement:

- gather;
- scatter and scatter-add;
- boolean indexing;
- masked select;
- masked assignment;
- advanced multi-axis indexing;
- split/stack/cat edge cases;
- expand/repeat/tile;
- flatten;
- unfold/fold;
- sorting;
- unique;
- searchsorted;
- bucketize;
- histogram;
- cumprod;
- cummin/cummax;
- where backward-compatible shape rules.

### B7. Randomness

Implement:

- global and per-generator RNG;
- uniform, normal, integer, Bernoulli, multinomial, categorical;
- exponential, gamma, and Poisson;
- shuffle;
- generator state get/set;
- rank/device seed derivation;
- deterministic repeated seeds;
- RNG graph-detachment policy.

### B8. Linear Algebra

Implement:

- batched matrix multiplication;
- transpose and leading-dimension rules;
- dot and outer arbitrary shape behavior;
- solve;
- inverse;
- determinant;
- pseudo-inverse;
- QR;
- SVD;
- eigen decomposition;
- Cholesky;
- triangular operations;
- cross;
- einsum or a clearly defined subset.

Use a CPU BLAS/LAPACK interface only after license, platform, thread, and
differential tests are complete.

**Exit for B**

- tensor operation matrix is documented;
- batched GEMM passes fixed and randomized shape tests;
- live/copy-on-write alias semantics pass all view tests;
- promotion and overflow behavior pass PyTorch differential fixtures;
- incomplete sorting/indexing functions are implemented or compatibility
  entries remain explicitly unsupported;
- Miri/property/sanitizer coverage exists for public storage boundaries.

---

## 6. Workstream C: Autograd Completion

### C1. Graph Representation

Add:

- graph generation counters;
- saved-tensor version checks;
- retain/release graph policy;
- no-grad/inference modes;
- leaf/non-leaf gradients;
- set-to-none gradients;
- multi-output nodes;
- sparse gradient containers;
- named graph nodes and source context;
- graph memory and node statistics.

### C2. Backward Engine

Implement:

- `backward` with explicit/non-scalar upstream gradients;
- `retain_graph`;
- repeated backward;
- `grad` for one or multiple outputs;
- higher-order `create_graph`;
- second and higher derivatives for documented operations;
- graph hooks;
- gradient checkpointing;
- Jacobian-vector and vector-Jacobian APIs;
- gradcheck;
- finite-difference and analytical gradient tests.

### C3. Operator Backward Coverage

Register backward rules for:

- reshape, view, transpose, permute, narrow, slice;
- cat, stack, split, chunk;
- where;
- gather, scatter, index select;
- masked select and boolean indexing;
- softmax and log-softmax;
- all reductions;
- unary/binary functions;
- convolution and pooling;
- norms and losses;
- matrix operations;
- complex conjugation and float8 policies.

### C4. Mutation and Aliasing

Implement:

- tensor mutation version checks;
- in-place graph mutation policy;
- view alias version checks;
- saved-tensor validation;
- explicit error on graph-version mismatch;
- no-grad/inference mutation behavior.

### C5. Forward AD and Custom Functions

Implement one of:

- dual-number forward AD; or
- a bounded jvp API.

Add custom forward/backward operators with:

- input/output metadata;
- dtype/device/layout validation;
- once-only graph registration;
- hook and exception behavior;
- higher-order support policy.

### C6. Diagnostic Features

Implement:

- anomaly detection;
- backward node and tensor source diagnostics;
- NaN/Inf gradient detection;
- retained-tensor memory reports;
- graph export for debugging.

**Exit for C**

- retain/repeated/high-order backward passes tests;
- custom forward/backward passes differential tests;
- all public differentiable modules have backward coverage or explicit status;
- mutation and alias checks prevent silent graph corruption;
- gradcheck and PyTorch gradient comparison suites run in CI where possible.

---

## 7. Workstream D: Neural Networks and Optimizers

### D1. Module System

Implement:

- parameter and buffer containers;
- named_parameters and named_buffers;
- ModuleList and ModuleDict;
- parameter sharing;
- freeze/unfreeze;
- dtype/device conversion;
- train/eval propagation;
- forward/backward hooks;
- state-dict traversal;
- strict and configurable load behavior;
- recursive state restoration.

### D2. Initialization

Implement:

- uniform;
- normal;
- Kaiming;
- Xavier;
- orthogonal;
- constant;
- zeros/ones;
- sparse initialization;
- truncation policies;
- reproducible generator support.

### D3. Neural Network Layers

Implement in dependency order:

- embedding;
- batch/layer/group/instance normalization;
- convolution and transpose convolution;
- 1D/2D/3D pooling;
- padding;
- unfold/fold;
- dropout;
- RNN/GRU/LSTM;
- attention;
- transformer encoder/decoder;
- embedding bag;
- loss and functional activation subsets.

Convolution and recurrent modules require shape, stride, dilation, padding,
groups, dtype, backend, and gradient tests.

### D4. Losses

Implement:

- cross entropy;
- negative log likelihood;
- binary cross entropy;
- soft-margin hinge;
- triplet;
- ranking;
- CTC;
- KL divergence;
- huber;
- stable reduction and ignore-index behavior.

### D5. Optimizers

Implement a shared optimizer contract for:

- SGD;
- momentum and nesterov;
- Adam;
- true decoupled AdamW;
- RMSprop;
- Adagrad;
- Adadelta;
- sparse gradients;
- parameter groups;
- learning-rate mutation;
- gradient clipping;
- optimizer state dict save/load;
- scheduler state save/load.

### D6. Schedulers

Implement:

- step;
- multistep;
- exponential;
- cosine;
- plateau;
- warmup;
- lambda;
- one-cycle.

**Exit for D**

- named module traversal and state dict round trips pass;
- train/eval propagation and hooks pass;
- modules, losses, and optimizers converge in CPU examples;
- PyTorch optimizer differential tests pass for floating-point paths;
- AdamW is distinct from Adam.

---

## 8. Workstream E: Data, I/O, and Serialization

### E1. DataLoader Runtime

Implement:

- iterable datasets;
- sharded datasets;
- map and iterable collation;
- batch transforms;
- configurable worker pools and worker seeding;
- bounded queues;
- backpressure;
- prefetch;
- cancellation;
- worker seeds;
- async loading;
- pinned-memory hooks;
- resource cleanup.

### E2. I/O Adapters

Publish only tested adapters:

- NumPy;
- SafeTensors;
- image formats;
- text/tokenized text;
- PCM/audio metadata;
- CSV and tabular formats;
- ONNX;
- tensor-only conversion.

### E3. Serialization

Expand:

- every supported dtype;
- contiguous and non-contiguous tensor policy;
- storage offset policy;
- sparse layouts;
- quantized metadata;
- mixed-precision state;
- optimizer state;
- scheduler state;
- distributed shards;
- manifest and shard checksums;
- atomic writes;
- cross-platform replacement;
- rollback and resume.

### E4. Interoperability

Implement:

- SafeTensors import/export;
- NumPy round trips;
- validated ONNX import/export;
- external tensor conversion;
- state-dict key migration;
- format version upgrade tooling.

**Exit for E**

- worker prefetch and cancellation tests pass;
- iterable and sharded datasets pass;
- checkpoint resume restores tensors and optimizer/scheduler state;
- SafeTensors and every claimed dtype round trip;
- malformed and oversized I/O is rejected.

---

## 9. Workstream F: Native CPU and Accelerator Backends

### F1. CPU Acceleration

Implement:

- portable SIMD elementwise kernels;
- strided SIMD kernels;
- thread partitioning;
- portable GEMM;
- optional BLAS;
- reduction kernels;
- convolution kernels;
- allocator pool integration;
- allocation statistics;
- performance baseline capture.

### F2. CUDA Native Runtime

Implement only behind a gated `cuda` feature:

- SDK/runtime discovery;
- allocator and deallocator;
- host/device copy;
- pinned memory;
- streams and events;
- synchronization;
- peer access;
- memory diagnostics;
- float32/float64 kernels;
- float16/bfloat16 casts;
- elementwise/reduction kernels;
- GEMM;
- convolution;
- autograd dispatch;
- mixed precision;
- stream-aware tensor storage.

Native kernels are not complete from runtime discovery alone. The exit
requirement is correct tensor and autograd behavior across an operator matrix,
not merely FFI wrappers.

### F3. MPS Native Runtime

Implement behind a gated `mps` feature:

- Metal availability;
- buffer allocator;
- copy/synchronization;
- command buffer lifetime;
- bounded elementwise/reduction/GEMM kernels;
- float16/bfloat16 casts;
- autograd dispatch;
- Apple hardware tests.

### F4. Backend Contracts

Complete:

- device capability discovery;
- device mismatch;
- unavailable device;
- unsupported dtype;
- explicit copy APIs;
- fallback visibility;
- stream/error synchronization;
- backend-specific benchmark metadata.

**Exit for F**

- native hardware test matrices pass where hardware exists;
- CPU reference differential tolerances pass;
- native allocator and copy lifetime tests pass;
- native autograd and optimizer state pass;
- software CUDA/MPS remain separately labeled; they must not be described as
  native runtime support.

---

## 10. Workstream G: Sparse, Quantized, Complex, Float8, and Mixed Precision

### G1. CSR/CSC

Implemented subset: validated CSR/CSC storage (sorted minor indices), COO
conversion with duplicate coalescing, dense conversion, sparse-by-dense matrix
multiplication, same-format sparse addition and elementwise multiplication,
dense-result sparse/dense arithmetic, reductions, transpose, and bounded
versioned serialization. Direct compressed constructors accept repeated sorted
indices; COO conversions coalesce duplicates.

Completed for the CPU subset:

- pointer/index validation and sorted minor-index enforcement;
- COO conversion with duplicate coalescing;
- CSR/CSC by dense rank-2 matmul;
- same-format sparse add and elementwise multiply;
- dense-result sparse/dense arithmetic;
- full and axis reductions;
- CSR/CSC transpose;
- bounded versioned CSR/CSC serialization.

Compressed major dimensions and stored entries are capped at one million;
serialized payloads also cap each matrix dimension. Compressed constructors
permit repeated sorted minor indices.

### G2. Sparse Autograd

The CSR-by-dense matmul supports first-order autograd when callers pass a
differentiable one-dimensional values tensor in CSR storage order. Gradients are
dense with respect to the stored values and dense right operand. CSC matmul,
sparse elementwise autograd, sparse-layout gradients, higher-order sparse
gradients, and leaf/non-leaf sparse accumulation remain unimplemented.

Remaining implementation requirements:

- gradients directly represented in sparse layout;
- CSC and sparse elementwise backward;
- higher-order sparse gradients;
- sparse leaf/non-leaf gradient accumulation semantics.

### G3. Quantization

Implemented subset: per-tensor and per-channel affine/symmetric metadata,
quantize/dequantize, and inference-style fake quantization. Fake quantization
currently does not provide a straight-through autograd estimator.

Remaining: observers, calibration-driven static/dynamic quantization, quantized
linear/convolution kernels, explicit quantized autograd policy, and quantized
state-dict support.

### G4. Complex

Implement:

- complex64/complex128 storage;
- construction/extraction;
- arithmetic;
- conjugation;
- promotion;
- complex gradients;
- complex linear algebra subset;
- serialization.

### G5. Float8

Implement:

- E4M3/E5M2 storage;
- emulated casts;
- rounding/overflow/special values;
- selected kernels;
- backward behavior;
- hardware backend mapping.

### G6. Mixed Precision

Implement:

- operation allow/deny policy;
- autocast dispatch;
- loss scaling;
- overflow detection;
- master weights;
- optimizer updates;
- mixed-precision serialization;
- CPU and accelerator policy tests.

**Exit for G**

- all implemented layouts/dtypes have compatibility entries;
- PyTorch differential tolerances pass;
- unsupported combinations return typed errors;
- storage formats and metadata are checksummed and resource-bounded.

---

## 11. Workstream H: Compiler, Graph, ONNX, and Interop Completion

### H1. Graph Capture

Implement:

- module/convolution graph tracing;
- graph-break diagnostics;
- mutation/control-flow rejection;
- parameter/buffer capture;
- RNG and I/O graph policy;
- stable graph identities;
- shape/dtype/layout/device validation.

### H2. Optimization

Implement:

- constant folding;
- algebraic simplification;
- CSE;
- copy elimination;
- layout propagation;
- bounded kernel fusion;
- memory planning;
- pass validation reports;
- optimization cache keys.

### H3. Runtime

Implement:

- specialization;
- cache eviction;
- profiling;
- source/node error annotations;
- AOT reload;
- graph resource limits;
- CPU lowering;
- native accelerator lowering.

### H4. ONNX

Implemented subset: ModelProto protobuf export for the graph IR operators,
including Exp, Log, Sqrt, Tanh, and Reshape with an int64 shape initializer.
The existing float32/float64 constant initializer support remains bounded.

Remaining:

- broader real-world operator coverage and dtype initializers;
- ModelProto and metadata validation;
- initializers;
- input/output shape inference;
- ONNX checker/runtime differential tests;
- import only for a bounded allowlist;
- operator support reports.

### H5. C ABI and C++

Implement:

- RAII C++ wrapper tests;
- library load/run/unload ownership;
- stable ABI versioning;
- buffer metadata;
- panic containment;
- thread/lifetime behavior;
- symbol visibility;
- C example;
- C++ example.

**Exit for H**

- linear and convolution replay pass;
- graph optimization produces differential-equal output;
- ONNX round trips pass available reference tooling;
- C ABI/C++ ownership tests pass;
- native accelerator lowering status is accurate.

---

## 12. Workstream I: Distributed Execution

### I1. Distributed Contracts

Implemented: rank/world/group metadata, timeout validation, explicit transport
selection, a TCP coordinator rendezvous, and listener health checks.

Remaining:

- cancellation;
- broader backend capability discovery.

### I2. CPU Transports

Implemented: bounded TCP client/server framing, checksum and length validation,
rank/world checks, CPU float all-reduce and barrier, operation mismatch
propagation, and timeouts. The coordinator is designed for trusted networks;
authentication and encryption are not provided.

Remaining:

- shared-memory transport;
- reusable authenticated transport security;
- expanded cross-process failure recovery and coordinator health reporting.

### I3. Collectives

Implemented for in-process and TCP CPU transports:

- barrier;
- all-reduce sum and mean;
- timeout, shape/dtype mismatch and operation mismatch reporting.

Remaining:

- broadcast;
- gather;
- scatter;
- reduce-scatter;
- all-gather;
- send/receive;
- asynchronous handles;
- reduction modes;
- timeout/cancel.

### I4. Distributed Training

Implemented: an explicit CPU DDP wrapper forwards Module APIs and synchronizes
gradients by sum/mean over in-process or TCP groups. Missing local gradients
contribute zero. Synchronization is a caller-invoked step after backward.

Remaining:

- automatic post-backward hooks and gradient buckets;
- compression;
- advanced unused-parameter detection;
- optimizer state;
- mixed/dense/sparse policy.

### I5. Distributed Checkpoints

Implement:

- shard manifest;
- atomic writes;
- checksums;
- rank restore;
- reshard/merge;
- optimizer state;
- RNG state;
- corruption rejection.

### I6. Parallelism and Reliability

Implement or explicitly defer:

- tensor parallel;
- pipeline stages;
- FSDP-style sharding;
- elastic launch;
- peer failure;
- retry policy;
- rank-aware deterministic RNG.

**Exit for I**

- process group and collective smoke tests pass;
- DDP convergence passes across 1/2/4/8 local processes;
- distributed checkpoint stop/resume passes;
- network/timeout/failure tests pass;
- compatibility matrix identifies every unsupported accelerator/cluster feature.

---

## 13. Workstream J: Profiling, Benchmarking, and CLI

### J1. Profiling

Replace placeholders with:

- trace events;
- CPU counters;
- tensor allocation records;
- kernel timing;
- memory allocation and peak usage;
- graph node profiling;
- accelerator stream/event profiling;
- distributed collective profiling;
- machine-readable export.

### J2. Benchmarks

Implement fixed workloads for:

- tensor construction/views/casts;
- elementwise/reduction;
- GEMM/batched GEMM;
- convolution/pooling;
- indexing and sorting;
- autograd forward/backward;
- modules and optimizers;
- data loading;
- serialization;
- sparse/quantized/complex operations;
- graph tracing/replay/export;
- distributed collectives;
- accelerator copies and kernels.

### J3. Environment Records

Every result must include:

- commit;
- Rust/LLVM toolchain;
- OS/architecture;
- CPU and core topology;
- memory;
- GPU/driver/SDK;
- backend and features;
- BLAS/LAPACK version;
- ONNX/PyTorch reference version;
- warm-up and repetitions;
- median/p95/p99 or equivalent;
- throughput and memory.

### J4. CLI

Implement:

- model inspect;
- tensor/graph inspect;
- benchmark;
- ONNX export;
- C ABI build metadata;
- profile;
- compatibility report;
- checkpoint inspect;
- distributed launch.

**Exit for J**

- no placeholder-only benchmark records;
- benchmark CI can produce machine-readable artifacts;
- environment metadata is complete;
- profiling and CLI commands are documented and tested.

---

## 14. Workstream K: Documentation and Release

Update:

- all public rustdoc;
- crate status documentation;
- `compatibility/matrix.yaml`;
- architecture overview;
- unsafe-code policy;
- serialization specifications;
- benchmark methodology;
- release process;
- security policy;
- `CHANGELOG.md`;
- phase milestone reports;
- migration and compatibility guides.

For every API, identify:

- supported;
- experimental;
- unsupported;
- deprecated;
- platform requirements;
- dtype/layout/device restrictions;
- autograd behavior;
- serialization support.

---

## 15. Milestone and Validation Plan

Each workstream creates a milestone report containing:

- implementation summary;
- API additions;
- status changes;
- test matrix;
- differential results;
- benchmark results;
- known limitations;
- unresolved defects;
- compatibility matrix diff;
- unsafe-code review;
- sign-off decision.

Required release commands:

```powershell
cargo fmt --all -- --check
cargo test --workspace --no-fail-fast
cargo test --workspace --all-features --no-fail-fast
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo doc --workspace --no-deps
cargo deny check
python tools/reference/differential.py
python tools/compatibility/validate_matrix.py
```

Additional hardware commands may only be run and reported on the relevant
platform; they must not be represented as passing on unavailable hardware.

---

## 16. Suggested Completion Milestones

| Milestone | Primary Deliverable | Hard Gate |
|---|---|---|
| R1 | Contracts and differential harness | clean matrix and reference fixtures |
| R2 | Tensor/CPU completion | promotion, indexing, view, GEMM, and property tests |
| R3 | Autograd completion | gradcheck, retain graph, hooks, and mutation tests |
| R4 | NN/optimizer completion | module, state, convergence, and PyTorch differential tests |
| R5 | Data/serialization completion | worker, resume, SafeTensors, and corruption tests |
| R6 | Native CPU/backends | CPU baselines and gated hardware runtimes |
| R7 | Sparse/dtype completion | layout/dtype reference and serialization tests |
| R8 | Compiler completion | replay, optimization, ONNX, ABI, and native lowering |
| R9 | Distributed completion | collectives, DDP, checkpoint, and fault tests |
| R10 | Profiling/CLI/release | measured benchmarks and signed release artifacts |

The names are milestones, not a single monolithic phase. Parallel work is
allowed only when dependency invariants remain isolated and the integration
branch merges through the milestone gates.

---

## 17. Hard Project-Completion Criteria

The project is not complete until:

- [ ] stale compatibility statuses are corrected;
- [ ] live/copy-on-write tensor alias semantics are complete;
- [ ] the central dtype promotion table is complete;
- [ ] batched GEMM and advanced linear algebra are implemented or marked
  unsupported;
- [ ] sorting, indexing, search, and cumulative operations are complete or
  explicitly unsupported;
- [x] the pinned reference job emits machine-readable results and compares
  Rust outputs against PyTorch and fixed expected fixtures;
- [ ] retain graph and higher-order autograd pass;
- [ ] custom forward/backward and gradcheck pass;
- [ ] all claimed module/loss/optimizer APIs pass;
- [ ] AdamW is distinct and tested;
- [ ] state dict, optimizer, scheduler, and distributed restore pass;
- [ ] multi-worker data loading, seeded workers, async loading, and pinned-memory
  integration pass (bounded single-worker map/iterable prefetch is implemented);
- [ ] SafeTensors and claimed I/O adapters pass;
- [ ] native CUDA/MPS runtimes pass hardware tests or remain unsupported;
- [ ] CSR/CSC and sparse autograd are complete or unsupported;
- [ ] per-channel quantization and quantized kernels are complete or unsupported;
- [ ] complex/float8/mixed precision are complete or unsupported;
- [ ] graph capture/optimization/ONNX/ABI coverage is complete or unsupported;
- [ ] TCP/shared-memory collectives, DDP, and distributed checkpoints pass
  local-process tests (blocking in-process barrier/all-reduce is implemented);
- [ ] profiling and benchmark placeholders are replaced or explicitly marked;
- [ ] unsafe code and format security have dedicated validation;
- [ ] public docs and compatibility matrix match implementation;
- [ ] release milestones and sign-off reports are complete.
