# Phase 6 Plan: CPU Performance and Accelerator Backends

## Phase Objective

Make the implemented CPU tensor and operator subset faster and establish a
correct, feature-gated accelerator backend layer.

Phase 6 must deliver:

- stable CPU backend dispatch and baseline kernel implementations;
- contiguous and strided elementwise/reduction fast paths;
- portable SIMD and batched/threaded execution for bounded workloads;
- memory pooling and allocator observability;
- a capability-discoverable device abstraction;
- explicit CUDA and MPS feature matrices;
- cross-backend tensor conversion and fallback behavior;
- stream/event, synchronization, and allocation lifetime primitives where
  hardware support exists;
- basic accelerator elementwise, reduction, and GEMM coverage;
- float16/bfloat16 casts and mixed-precision policies;
- cross-backend differential tests and benchmark metadata.

Phase 6 does not implement sparse or quantized storage, distributed
collectives, JIT graph capture/export, or general kernel compilation.
Quantized and sparse hooks may be identified for later phases but must not
be presented as implemented.

---

## Phase Inputs

- [RUSTORCH_PHASE_5_MILESTONE.md](./RUSTORCH_PHASE_5_MILESTONE.md)
- [RUSTORCH_PHASE_5_PLAN.md](./RUSTORCH_PHASE_5_PLAN.md)
- [RUSTORCH_PHASED_PLAN.md](./RUSTORCH_PHASED_PLAN.md)
- [PYTORCH_RUST_SYSTEM_PROMPT.md](./PYTORCH_RUST_SYSTEM_PROMPT.md)

Before implementation begins, Phase 6 requires:

- the Phase 5 milestone and sign-off status to be explicitly resolved;
- a documented CPU correctness baseline for tensors and implemented operators;
- `rustorch-core::Device` to remain the public device source of truth;
- tensor storage to retain strides and offsets for correct view semantics;
- autograd to preserve detach/no-grad behavior across backend dispatch;
- supported dtypes and layouts to be listed in `compatibility/matrix.yaml`;
- benchmark hardware and toolchain metadata to be reproducible.

Every unsupported device, dtype, layout, stream primitive, and kernel must
be returned as a typed error or explicit unsupported status. Silent CPU
fallback is not permitted when backend semantics would change a result or
autograd behavior.

---

## 1. Scope and Exit State

At the end of Phase 6, RuStorCH should support:

- CPU contiguous fast paths for common elementwise and reduction operators;
- CPU strided fast paths or a bounded, correct strided loop fallback;
- thread partitioning for sufficiently large batch workloads;
- a portable SIMD implementation selected at runtime or compile time;
- optional CPU GEMM/LAPACK integration behind documented dependencies;
- CPU buffer pooling with allocation, reuse, and peak-use statistics;
- `Device` variants for CPU and available accelerator targets;
- backend capability discovery and typed unavailable-device errors;
- CUDA device enumeration, allocation, synchronization, streams, and events
  only in environments with the required SDK and feature flag;
- MPS allocation and basic synchronization only on supported Apple hardware;
- CUDA/MPS basic elementwise and reduction kernels;
- CUDA/MPS GEMM for a bounded dtype and shape matrix;
- explicit CPU fallback rules for unsupported accelerator kernels;
- float16/bfloat16 cast implementations with overflow and rounding tests;
- mixed-precision policy metadata and loss-scaling hooks;
- cross-backend differential tests and stable benchmark reports.

The following remain out of scope unless explicitly promoted in a later
milestone:

- sparse tensor kernels;
- quantized tensor kernels;
- peer-to-peer distributed collectives;
- CUDA graphs or MPS graph capture;
- multi-GPU tensor sharding;
- kernel-fusion JIT;
- transparent asynchronous tensor mutation;
- implicit copying across backend devices.

---

## 2. Inputs and Known Constraints

The existing implementation has:

- CPU tensors stored as dense strided Rust vectors;
- no-unsafe workspace policy in the public implementation crates;
- placeholder `rustorch-cuda` and `rustorch-mps` crates;
- a placeholder CPU crate without backend execution implementation;
- float16/bfloat16 metadata and storage but incomplete kernel acceleration;
- autograd graph ownership and tensor storage semantics from earlier phases;
- serialization behavior that is independent of backend storage;

Phase 6 must preserve:

- tensor shape/stride/offset invariants;
- aliasing and mutation checks;
- autograd graph construction and no-grad semantics;
- dtype promotion and overflow behavior;
- release/lint and `cargo fmt` requirements;
- platform-independent tests for logic that does not require hardware.

Any backend implementation that adds unsafe code must satisfy the repository
unsafe-code policy, document invariants, add lifetime and ownership tests,
and update `docs/architecture/unsafe-code.md`.

---

## 3. Workstreams

### 6A: Backend Contract

Define or extend backend contracts in `rustorch-core` and the relevant
subsystem crates.

Required contracts:

- a stable public `DeviceKind` or `Device` representation;
- capability queries for allocation, synchronization, kernels, streams,
  events, and peer access;
- a backend-independent tensor copy API;
- explicit device mismatch and unavailable-device errors;
- backend registration/discovery;
- kernel availability reporting rather than panic-driven dispatch;
- per-backend status: unsupported, experimental, or supported.

The contract must allow CPU and optional accelerator implementations to
exist without linking accelerator SDK headers into default builds.

Exit for 6A:

- CPU-only workspace builds without CUDA/MPS SDKs;
- backend discovery works before allocating hardware;
- unsupported operations return typed errors;
- `Status` accurately reflects the implementation.

### 6B: CPU Performance

Implement CPU fast paths only after correctness tests for the current tensor
semantics exist.

Priority kernel order:

1. add, sub, mul, div, neg, relu, and unary float functions;
2. sum, mean, max, min, and argmax;
3. dot and matrix multiplication;
4. commonly used `Linear`, loss, and activation paths;
5. strided variants and batched reductions;
6. profiling-derived kernels that demonstrate an agreed baseline improvement.

Kernel requirements:

- contiguous tensors use a dense loop or selected SIMD implementation;
- strided tensors use correct logical indexing;
- aligned/sized work may use vectorized helpers;
- overflows follow the dtype and promotion contract;
- NaN/Inf behavior is documented and tested;
- reductions preserve the required axis and keepdim semantics;
- thread count is bounded and deterministic for fixed inputs;
- threading is disabled or reduced for tiny workloads to avoid overhead.

### 6C: CPU Threading and Memory

Define threading and allocation boundaries in `rustorch-cpu`.

- Add a small configuration API for thread count and minimum work size.
- Use the workspace thread runtime only for workloads that benefit from
  parallel partitioning.
- Add no nondeterministic data race to reduction or RNG behavior.
- Distinguish a pool's cached bytes, allocated bytes, and peak usage.
- Pool only compatible dtype, layout, size, and lifetime categories.
- Never reuse storage while an alias or graph can observe stale data.
- Add allocation stress tests and leak detection.
- Make pool behavior disabled by default or opt-in until proven stable.

Thread counts and pool configuration must be visible in benchmark metadata.

### 6D: Linear Algebra and SIMD

Add a backend abstraction for GEMM and BLAS-like operations.

- Use safe Rust loops for the initial portable GEMM implementation.
- Add optional SIMD acceleration for elementwise kernels and dot products.
- Add optional BLAS/LAPACK dependencies behind features and only after a
  documented license and platform matrix.
- Verify GEMM contiguity, transpose, shape, dtype, and alignment rules.
- Keep NaN, Inf, overflow, and accumulation behavior explicit.
- Benchmark naive, optimized CPU, and accelerator GEMM across fixed shapes.
- Require a CPU reference result for every optional BLAS acceleration.

The project must not claim LAPACK support merely because a dependency exists.
Support requires bounded APIs, tests, error mapping, and platform evidence.

### 6E: CUDA

CUDA implementation begins only after CPU dispatch and a backend contract
exist.

Feature gates:

- `cuda` selects CUDA support;
- default builds must not require CUDA toolchains or libraries;
- unsupported hardware/SDK combinations return typed errors.

Required slices:

1. SDK/runtime discovery and version metadata;
2. device enumeration and default-device selection;
3. allocation/free and pinned-host memory policy;
4. host/device copy in each direction;
5. streams and event creation/lifetime;
6. synchronization and asynchronous operation barriers;
7. elementwise kernels for one initial dtype set;
8. reduction kernels for sum/mean and bounded axes;
9. GEMM integration for float32 and, where supported, float64;
10. float16/bfloat16 casts and initial autocast policy;
11. autograd dispatch and no-grad/inference behavior;
12. CUDA memory and leak diagnostics.

Peer access is implemented only when a runtime exposes it; the capability
matrix must distinguish unsupported, available, and enabled peer access.
CUDA graphs are deferred unless a stable and tested public API is requested
by a later phase.

### 6F: MPS

MPS implementation is bounded and Apple-platform gated.

Feature gates:

- `mps` selects MPS support;
- macOS and Apple hardware requirements are checked at runtime;
- Linux/Windows builds are unaffected by MPS dependencies.

Required slices:

1. MPS device discovery and Metal availability;
2. buffer allocation and host/device copy;
3. synchronization and command-buffer lifetime;
4. basic elementwise kernels;
5. reduction and matrix multiplication for float32/float16;
6. explicit dtype/layout restrictions;
7. CPU fallback decisions;
8. autograd dispatch.

Metal shader/FFI implementation must document memory ownership and avoid
unclear lifetime assumptions. MPS is experimental unless platform and
benchmark matrices show all required behavior on supported hardware.

### 6G: Casts and Mixed Precision

Implement cast behavior independently of backend-specific kernels.

- float32/float64 casts;
- float16/bfloat16 casts with rounding tests;
- integer casts with overflow behavior matching the tensor contract;
- mixed-precision policy attached to an explicit public API;
- loss-scaling hooks for float16 training;
- gradient overflow detection policy;
- unsupported cast combinations remain explicit.

Mixed precision must not silently change dtype or gradient semantics.

---

## 4. Dispatch and Fallback Rules

Backend dispatch must follow these rules:

1. Reject mismatched devices before dereferencing storage.
2. Report unavailable devices before allocating or copying.
3. Prefer an explicitly selected backend for all operands.
4. Perform no implicit copy unless an API explicitly requests transfer.
5. If cross-device arguments appear, return `DeviceMismatch` or require an
   explicit `.to(...)` call.
6. CPU fallback is allowed only for an implemented, explicitly documented
   operation.
7. CPU fallback must preserve dtype, layout, shape, autograd, and returned
   device semantics.
8. A fallback must be visible in capability/status reporting or logging.
9. Unsupported fallback must return `UnsupportedOperator`,
   `UnsupportedBackend`, or `UnsupportedDtype`.

No operation may fall back through an untrusted or unbounded serialization
or deserialization path.

---

## 5. Tensor and Autograd Integration

Every backend implementation must integrate with:

- tensor `device`, `dtype`, shape, stride, offset, and layout metadata;
- to/from-device conversion;
- view and slice identity where storage aliasing is retained;
- no-grad/inference graph behavior;
- backward dispatch;
- gradient device placement;
- optimizer state device consistency;
- checkpoint backend-independent loading.

Autograd backend dispatch must not place a CPU gradient on a CUDA/MPS
parameter or vice versa. Parameter and gradient device mismatch must be
detected at mutation, optimizer step, or save/load boundaries.

---

## 6. Implementation Slices

### 6.1 Contract and CPU foundation

- add or extend device/capability contracts;
- implement CPU kernel registry;
- replace placeholder CPU status with implemented or experimental status;
- establish deterministic correctness suite;
- add contiguous and strided fast paths;
- add allocator and pool baseline metrics.

### 6.2 CPU optimization

- implement SIMD elementwise/reduction kernels;
- integrate threaded batch/reduction execution;
- implement portable GEMM;
- add optional BLAS/LAPACK integration;
- benchmark and tune against fixed baselines.

### 6.3 Casts and mixed precision

- implement float16/bfloat16 casts;
- implement overflow and mixed-precision policy tests;
- document gradient scaling behavior;
- extend compatibility matrix.

### 6.4 CUDA implementation

- add feature-gated SDK/runtime discovery;
- implement allocation, copy, streams, events, and synchronization;
- implement elementwise/reduction/GEMM slices;
- implement CUDA autograd dispatch;
- run hardware differential suites where hardware is available.

### 6.5 MPS implementation

- add feature-gated Apple discovery;
- implement allocation/copy/synchronization;
- implement basic elementwise/reduction/GEMM;
- run cross-platform gates and hardware tests;
- document experimental status.

### 6.6 Validation and release

- cross-backend differential tests;
- stream/event lifetime tests;
- allocator stress and leak tests;
- benchmark report collection;
- compatibility matrix update;
- Phase 6 milestone and sign-off.

---

## 7. Testing Strategy

### 7.1 Unit tests

CPU tests must cover:

- contiguous and strided elementwise operations;
- broadcast and non-contiguous reductions;
- axis/keepdim semantics;
- integer overflow and floating-point edge cases;
- thread-count changes and tiny/large workload boundaries;
- pool reuse and reset behavior;
- backend capability discovery;
- device mismatch and unavailable-device errors.

### 7.2 Differential tests

Add pinned reference tests for:

- CPU versus existing scalar/tensor reference kernels;
- accelerator versus CPU on random and edge-case tensors;
- float16/bfloat16 versus widened float32 reference values;
- GEMM shapes, leading dimensions, strides, and transpose cases;
- autograd gradient equivalence per supported kernel.

Differential tests must report max absolute error and relative tolerance.

### 7.3 Lifetime and concurrency tests

- stream and event destruction ordering;
- allocation after event completion;
- copy-before-completion rejection or synchronization;
- pool stress across threads;
- concurrent graph execution without storage reuse;
- cancellation or teardown of pending accelerator work.

### 7.4 Hardware test matrix

Hardware tests are required where hardware is available:

- CUDA Linux/Windows test matrix;
- MPS macOS Apple Silicon test matrix;
- CPU baseline on release and debug profiles;
- CI skip status must be explicit, never a pass.

---

## 8. Benchmarks

Use a stable workload set:

- elementwise add/mul/sum over fixed sizes;
- reductions across contiguous and strided layouts;
- GEMM sizes covering small, medium, and batched matmul;
- `Linear` forward and backward;
- training throughput for the fixed CPU example;
- allocation pooled versus unpooled;
- host/device copy and synchronization costs;
- accelerator cold-start and steady-state kernels.

Every benchmark report must include:

- commit or source identifier;
- OS and architecture;
- CPU model and core count;
- Rust toolchain;
- feature flags;
- GPU model, vendor, driver, and SDK/runtime version;
- pool/thread configuration;
- tensor shape, dtype, stride, and layout;
- warm-up and measured iteration count;
- median and percentile or equivalent distribution;
- throughput and memory-use metadata.

Benchmarks must be machine-readable and labeled as placeholders or measured
data. The result is not valid if toolchain or hardware metadata is missing.

---

## 9. Documentation and Compatibility

Update:

- `rustorch-cpu`, `rustorch-cuda`, and `rustorch-mps` crate documentation;
- `compatibility/matrix.yaml`;
- `CHANGELOG.md`;
- `docs/architecture/overview.md`;
- `docs/architecture/unsafe-code.md` if unsafe code is introduced;
- `docs/benchmarks/methodology.md`;
- release and support status documentation.

The compatibility matrix must distinguish:

- CPU supported and CPU experimental kernels;
- CUDA supported, experimental, and unavailable operations;
- MPS supported, experimental, and unavailable operations;
- dtype, layout, and mixed-precision support;
- SDK/toolchain/build feature requirements;
- fallback behavior.

---

## 10. Phase 6 Exit Criteria

Phase 6 is complete only when:

- [ ] Phase 5 sign-off is complete or remaining Phase 5 work is explicitly
  accepted outside the mandatory gate.
- [ ] CPU contiguous fast paths pass pinned correctness and differential tests.
- [ ] CPU strided and non-contiguous tests pass for supported operators.
- [ ] Threaded operations are bounded, alias-safe, and deterministic.
- [ ] Portable GEMM passes shape/dtype/differential tests.
- [ ] Optional BLAS/LAPACK support is documented or explicitly absent.
- [ ] CPU pooling statistics and stress tests pass.
- [ ] Backend capability discovery is implemented.
- [ ] CPU-only builds succeed without CUDA/MPS SDKs.
- [ ] `.to(...)` and cross-device copy rules are documented and tested.
- [ ] Mismatched and unavailable devices return typed errors.
- [ ] Float16/bfloat16 casts pass rounding and overflow tests.
- [ ] Mixed-precision policy behavior is documented and tested.
- [ ] CUDA is supported or remains explicitly unsupported/experimental.
- [ ] CUDA allocation/copy/sync/stream/event lifetime tests pass when hardware
  exists.
- [ ] CUDA elementwise, reduction, and GEMM matrices pass applicable hardware
  tests.
- [ ] MPS is supported or remains explicitly unsupported/experimental.
- [ ] MPS allocation/copy/sync tests pass on supported hardware.
- [ ] MPS elementwise/reduction/GEMM matrices pass applicable hardware tests.
- [ ] Cross-backend CPU reference tolerances are documented.
- [ ] Autograd works across supported CPU and accelerator kernels.
- [ ] Optimizer and serialization device behavior is tested.
- [ ] Unsafe code policy passes for every backend implementation.
- [ ] Benchmark reports include complete environment metadata.
- [ ] CPU baseline benchmarks retain or document an improvement.
- [ ] Compatibility matrix and public status are complete.
- [ ] Known limitations and unresolved defects are recorded.
- [ ] Phase 6 milestone report and sign-off are complete.

If any mandatory exit criterion is not met, Phase 6 remains incomplete.

---

## Phase 6 Sign-Off

The sign-off report must contain:

- toolchain and OS details;
- CPU implementation and kernel registry summary;
- SIMD/thread/pool configuration;
- GEMM/BLAS support matrix;
- float16/bfloat16 cast behavior;
- backend architecture and capability discovery;
- CUDA SDK/runtime/hardware matrix or explicit unsupported status;
- MPS Apple hardware matrix or explicit unsupported status;
- stream/event lifetime and copy semantics;
- fallback policy and observed fallback sites;
- mixed-precision and overflow findings;
- cross-backend differential test summary;
- benchmark environment and result;
- compatibility matrix diff;
- unsafe-code review;
- known limitations;
- unresolved defects;
- approval to proceed to Phase 7.

**Sign-off status:** pending implementation.
