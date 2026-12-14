# Native CUDA Backend: Design and Implementation Plan

## Status and scope

`rustorch-cuda` currently has an optional native CUDA driver context, device
discovery, opaque byte buffers, synchronous copies, six float32 pointwise
operators, and float32 sum reduction. Kernel source compiles with NVRTC, but
actual kernel execution has not been validated because the current environment
has no NVIDIA driver or GPU. The tensor crate still has no native CUDA
allocation or dispatch path. This plan covers true NVIDIA execution, not
software emulation.

The first supported release should target one CUDA toolkit generation and a
small, explicit set of NVIDIA architectures. Windows and Linux support must be
validated independently. MPS is covered by
[RUSTORCH_MPS_IMPLEMENTATION_PLAN.md](./RUSTORCH_MPS_IMPLEMENTATION_PLAN.md).

## Design contract

- Keep native CUDA an optional Cargo feature; default CPU builds must not need
  CUDA headers, libraries, drivers, or environment variables.
- Represent device allocations and host/device transfers explicitly. Never
  claim a CPU allocation is a CUDA tensor.
- Centralize device dispatch, dtype capability checks, and error mapping.
- Make allocation, stream, event, and kernel lifetimes RAII-managed.
- Return typed errors for unavailable drivers, unsupported dtypes, devices,
  layouts, and kernels.
- Preserve autograd semantics; unsupported backward paths fail explicitly.
- Keep the software reference runtime clearly separate from `Device::Cuda`.

## Proposed architecture

1. Define a backend interface in the tensor/runtime layer for device discovery,
   allocation, copy, synchronization, and operation dispatch.
2. Add CUDA-owned storage with device ordinal, allocation size, and ownership
   metadata. Prevent CPU-only methods from dereferencing device memory.
3. Add a CUDA context/runtime object with device properties, stream pool,
   allocator, events, and deterministic shutdown behavior.
4. Implement transfer primitives first, then pointwise kernels and reductions.
5. Implement matrix multiplication through a maintained CUDA BLAS integration;
   use custom kernels only where the library does not meet the API contract.
6. Dispatch `Tensor` operations by device and reject mixed-device inputs unless
   a documented transfer or peer-copy path is requested.
7. Integrate autograd by ensuring forward and backward kernels use the same
   device, dtype, stream, and saved-version behavior.

Prefer a maintained Rust CUDA binding where it provides required driver,
runtime, and BLAS coverage. Keep the binding behind the optional `cuda` feature.
Do not introduce a custom unsafe FFI layer unless dependency evaluation shows a
specific missing capability; isolate and audit any such layer.

## Implementation phases

### C1. Toolchain and capability detection

- Specify toolkit, driver, supported OS, architecture, and Rust versions.
- Add build-time feature diagnostics that do not make CPU-only builds probe
  CUDA.
- Enumerate devices and expose stable capability metadata.
- Test missing driver, no devices, invalid ordinals, and incompatible toolkit.

### C2. Storage and movement

- Add device allocation and deallocation with checked byte-size arithmetic.
- Implement CPU-to-CUDA, CUDA-to-CPU, and same-device copies.
- Add explicit synchronization and asynchronous transfer APIs only after
  stream semantics are defined.
- Test allocation limits, copy correctness, lifetime, and repeated drop.

### C3. Core kernel set

- Add same-dtype add/subtract/multiply/divide, negation, ReLU, and reductions.
- Add rank-2 and batched matrix multiplication with documented accumulation
  dtypes and layout constraints.
- Test non-contiguous inputs or return a typed unsupported-layout error.
- Compare results to CPU references over shapes, dtypes, and edge values.

### C4. Autograd and training

- Add backward kernels for the supported forward set.
- Validate leaf accumulation, graph retention, saved-tensor versions, and
  no-grad behavior.
- Exercise `Linear`, loss, SGD, and Adam updates on a real device.
- Add explicit unsupported-gradient tests for any remaining operator.

### C5. Performance and release

- Add stream-aware allocator reuse only after correctness and lifetime tests.
- Benchmark transfer, pointwise, reduction, and GEMM independently.
- Add GPU CI where hardware exists and a CPU-only CI job proving optionality.
- Publish a capability matrix by toolkit, OS, architecture, dtype, and op.

## Acceptance criteria

- CPU-only builds and tests pass without a CUDA SDK.
- Hardware tests confirm device enumeration, allocation, transfer, compute,
  synchronization, and safe teardown.
- Every advertised operation passes CPU differential tests and gradient checks.
- CUDA errors preserve actionable typed errors and do not silently fall back.
- Benchmarks identify hardware, driver, toolkit, shapes, dtypes, and warmup.
- No software-runtime result is reported as native CUDA support.

## Risks and dependencies

Native validation requires an NVIDIA GPU, a compatible driver, and the selected
CUDA toolkit. CI without that hardware can validate compilation only, not
hardware support. Kernel, allocator, and stream support must be gated on actual
hardware tests before the backend status is raised.

## Repository integration map

The current dependency direction is a blocker: `rustorch-tensor` owns a private
CPU-only `Storage`, while `rustorch-cuda` depends on `rustorch-tensor`. Do not
make the tensor crate depend back on `rustorch-cuda`, which would create a
cycle. First introduce a backend-neutral interface in `rustorch-core` or a new
small `rustorch-backend-api` crate that depends only on core types.

Expected touchpoints:

- `rustorch-core/src/lib.rs`: device capability and typed runtime errors;
- `rustorch-tensor/src/lib.rs`: storage representation, device transfer,
  operation dispatch, alias/version behavior;
- `rustorch-cuda/Cargo.toml` and `rustorch-cuda/src/lib.rs`: optional runtime,
  device enumeration, allocation, kernels, and CUDA capability report;
- root `Cargo.toml`: optional dependency and feature wiring;
- `rustorch-compile/src/lib.rs`: native lowering must not reuse CPU replay while
  claiming CUDA execution;
- `rustorch-nn`, `rustorch-optim`, and `rustorch-serialize`: end-to-end train,
  update, and checkpoint behavior;
- `.github/workflows`: CPU-only CI plus compile and hardware-gated CUDA jobs.

## Concrete API and storage decisions

The public surface should preserve the existing `Tensor::to_device(Device)`
entry point, but it must produce storage physically owned by the requested
device. Add explicit `copy_to_host`/synchronization APIs if returning a CPU
tensor would otherwise block unexpectedly.

The backend-neutral interface must be able to:

1. report available device count and properties;
2. allocate/free an opaque allocation with checked byte length;
3. copy host bytes to/from a device allocation;
4. synchronize a stream or event and surface async execution failures;
5. dispatch an operation using dtype, shape, strides, scalar attributes, and
   input/output allocations.

Keep CUDA handles opaque to `rustorch-tensor`. Store a backend allocation handle
with device ordinal and allocation metadata; do not make `as_f64_vec`,
`get`, or CPU mutation APIs read a device pointer. Each such API must either
perform an explicit copy or return a typed error.

Before selecting the binding, implement a small feasibility prototype that
checks runtime loading, device discovery, allocation, H2D/D2H copy, a pointwise
kernel, cuBLAS GEMM, Windows/Linux build support, and license compatibility.
Record the selected binding/toolkit matrix in this plan before adding permanent
dependencies.

## Ordered engineering tickets

1. **Backend boundary:** add the backend API and a fake in-memory backend test
   implementation; verify tensor code has no direct CUDA dependency.
2. **Runtime lifecycle:** add initialize/shutdown, device query, context guard,
   stream ownership, and typed error conversion. Test no-driver and invalid
   device behavior.
3. **Storage/transfer:** add CUDA storage variants, checked allocation size,
   CPU/CUDA copy, same-device copy, and safe drop. Test zero-size, large-size
   rejection, repeated clone/drop, and copy round trips.
4. **Pointwise operations:** implement add/sub/mul/div/neg/ReLU for float32,
   followed by float64 and float16 only when supported. Add shape, alias,
   broadcast, and CPU-reference cases for every operation.
5. **Reductions/GEMM:** define accumulation and output dtype, implement sum and
   rank-2/batched GEMM, then test transposed inputs, odd dimensions, empty
   dimensions, and numerical tolerances.
6. **Autograd:** wire backward operations and stream dependencies; test
   gradients against CPU and finite differences before enabling optimizer use.
7. **Graph/runtime:** only after tensor dispatch works, route supported compiled
   graphs to CUDA; update lowering reports to distinguish compile acceptance
   from execution device.
8. **Training/checkpoint:** run deterministic Linear training, optimizer
   updates, and save/load with explicit device remapping.
9. **Performance gates:** add allocator pooling or asynchronous transfers only
   after the unpooled synchronous path passes correctness and lifetime tests.

## Required test matrix

For each supported operation, test float32 at minimum on:

- scalar, empty, singleton, non-square, and odd-sized tensors;
- contiguous inputs and each documented non-contiguous case;
- broadcasting cases or a typed rejection;
- same-device success and mixed-device rejection;
- NaN, infinity, signed zero, and near-overflow values where applicable;
- CPU reference output and first-order gradient;
- repeated execution, allocation failure, stream synchronization, and teardown.

Keep hardware tests in a separate CI lane marked by detected hardware. A
passing compile-only job must never satisfy the native-support gate.

## Initial implementation progress

The first C1 slice is implemented: the optional `cuda` Cargo feature now uses
`cudarc` 0.19.10 with its CUDA 12.1 (`cuda-12010`) driver bindings and fallback
dynamic loading. `available_devices()` returns a typed result and `device()`
validates the requested ordinal. CPU-only builds do not enable or load the
binding. The crate reports no operation capabilities until actual native
allocation and kernels exist.

Validation in the current Windows environment: CUDA Toolkit 12.1 is installed,
but `nvcuda.dll`, `nvidia-smi`, and an NVIDIA GPU are absent. Both default and
`--features cuda` crate tests compile and pass; the feature-enabled test confirms
the absent driver is reported as `DeviceUnavailable`. This is compile/runtime
error-path validation only, not hardware support. Linux behavior, device
enumeration on NVIDIA hardware, allocation, transfers, kernels, and cuBLAS have
not yet been validated.

The next C2 slice adds `CudaRuntime` and opaque byte-oriented `CudaBuffer`
primitives behind the same feature. They provide zero-initialized allocation,
host-to-device, device-to-host, same-runtime device-to-device copies, and
explicit stream synchronization, with typed size/device/driver errors.
Zero-byte buffers are supported without issuing a device allocation. These
primitives are not yet integrated into `Tensor::Storage` or `Tensor::to_device`;
the tensor crate still rejects CUDA devices, and capability reporting remains
unavailable until dispatch uses these allocations. Hardware transfer,
allocation-pressure, repeated-drop, and device-to-device tests are blocked on
an NVIDIA driver and GPU.

The umbrella crate's `cuda` feature forwards to `rustorch-cuda/cuda`, so
enabling `rustorch/cuda` activates the optional driver binding rather than
exposing only the software reference API.

The first C3 kernel slice adds one NVRTC-compiled float32 pointwise kernel for
Add, Sub, Mul, Div, Neg, and ReLU over contiguous, equal-length byte buffers.
It validates float32 byte alignment, operand count/length, runtime ownership,
and CUDA's u32 element-count limit before launch. The unsafe launch call is
isolated behind a private wrapper whose argument types, byte bounds, and kernel
signature are fixed together. CUDA 12.1 NVRTC successfully compiles the kernel
source in this environment. Kernel execution and numerical comparisons remain
unverified because no NVIDIA driver/GPU is present; these operations are not
yet wired into `Tensor` or autograd.

The next C3 slice adds a two-stage float32 sum reduction with block partials and
a final reduction kernel. `sum_f32` returns a one-element device buffer, uses
float32 accumulation, handles empty input as zero, and documents that the
parallel order is not bit-identical to sequential CPU summation. A GPU-gated
differential test covers 513 values (multiple blocks), all six pointwise
operators, and the reduction. NVRTC compilation and argument-validation tests
run locally; the GPU-gated numerical test remains unrun here. Rank-2/batched
GEMM and Tensor/autograd dispatch are still outstanding.

Pointwise/reduction buffer APIs define float32 payload bytes as little-endian,
matching CUDA device representation; host fixtures must encode/decode with
little-endian byte conversion rather than relying on host-native endianness.

The user-facing status, setup requirements, API semantics, examples, errors,
validation state, and release gates are documented in
[docs/backends/cuda.md](./docs/backends/cuda.md). Keep that guide synchronized
whenever public CUDA APIs or their support status change.
