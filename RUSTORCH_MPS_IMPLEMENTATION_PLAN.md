# Native Apple MPS Backend: Design and Implementation Plan

## Status and scope

`rustorch-mps` currently provides a CPU-backed software reference runtime.
Native devices are not enumerated, and `device()` returns
`DeviceUnavailable`. This plan is for Apple Metal/MPS execution on macOS and
does not treat CPU emulation as MPS.

## Design contract

- Keep MPS optional and compile it only on supported Apple targets.
- Use Apple-supported Metal/MPS APIs through a maintained binding where
  possible; isolate Objective-C/Metal unsafe code behind a narrow adapter.
- Store tensors in real device allocations and identify device ownership.
- Make command-queue ordering, synchronization, and resource lifetimes explicit.
- Reject unsupported dtype, shape, layout, or operation combinations with
  typed errors; no silent CPU fallback.
- Preserve autograd and no-grad semantics on every advertised operation.

## Proposed architecture

1. Add a macOS-only runtime layer for device discovery, command queues,
   libraries, pipelines, buffers, and resource cleanup.
2. Introduce MPS-owned tensor storage and explicit host/device transfer APIs.
3. Define MPS kernel registration and capability tables independently of the
   CUDA implementation; share only backend-neutral contracts.
4. Use MPSGraph or Metal Performance Shaders for supported graph and matrix
   operations. Use custom Metal kernels only for missing operations.
5. Dispatch tensor operations to MPS only when all operands and output policy
   satisfy capability requirements.
6. Ensure async command completion errors reach the originating tensor
   operation and are not swallowed.

## Implementation phases

### M1. Platform/toolchain baseline

- Choose minimum macOS and Apple hardware generations.
- Define Rust target support and dependency/build requirements.
- Add macOS compile CI and Apple Silicon runtime CI.
- Keep Linux and Windows builds unaffected by Apple-only dependencies.

### M2. Runtime and storage

- Enumerate supported MPS devices and report capabilities.
- Create command queues and Metal buffer allocation with checked sizing.
- Implement host-to-device, device-to-host, and device-to-device copies.
- Add lifetime tests for buffers, command buffers, and runtime teardown.

### M3. Initial kernels

- Implement float32 add, multiply, ReLU, reductions, and matrix multiplication.
- Add float16 only after precision and accumulation rules are specified.
- Define contiguous-layout support; reject other layouts until tested.
- Differential-test outputs against the CPU backend across edge shapes.

### M4. Autograd and module execution

- Add backward kernels for the supported forward operations.
- Validate repeated backward, saved-value mutation detection, and leaf
  gradient accumulation.
- Execute a small linear model and optimizer update on Apple hardware.
- Keep unsupported operations explicit in capability reports.

### M5. Release readiness

- Add hardware benchmarks, profiling, and device/runtime diagnostics.
- Test device loss, allocation failure, command errors, and shutdown.
- Document platform version, hardware family, dtype, and op support.

## Acceptance criteria

- A macOS hardware test proves that data resides in MPS buffers and operations
  execute through MPS rather than the CPU reference runtime.
- CPU-only and non-macOS builds remain functional.
- Every advertised operation passes numerical and gradient tests on Apple
  hardware.
- Device discovery and unavailable-device errors are accurate.
- Software MPS and native MPS are reported as distinct capabilities.

## Risks and dependencies

MPS requires macOS and supported Apple hardware. Linux/Windows CI cannot prove
native execution. Apple SDK availability, Metal binding support, and minimum
deployment target must be settled before promising release compatibility.

## Repository integration map

The same backend-boundary issue as CUDA applies: `rustorch-tensor` owns CPU
`Storage` and `rustorch-mps` currently depends on tensor. Add the common backend
interface before either backend adds device storage, so tensor code does not
depend cyclically on MPS or CUDA crates.

Expected touchpoints:

- `rustorch-core/src/lib.rs`: `Device::Mps`, capability metadata, typed errors;
- `rustorch-tensor/src/lib.rs`: opaque device storage, transfer, dispatch,
  synchronization, and CPU-access behavior;
- `rustorch-mps/Cargo.toml` / `src/lib.rs`: macOS-only runtime and capability
  discovery;
- root `Cargo.toml`: target-specific optional dependencies and feature wiring;
- `rustorch-compile/src/lib.rs`: separate software lowering from native
  execution;
- CI workflows: non-Apple compile checks and Apple hardware runtime jobs.

## Concrete runtime/API contract

Retain `Tensor::to_device(Device::Mps(index))` as the entry point, but require
that returned tensors own Metal/MPS buffers. Provide explicit synchronization
or host-copy operations when an API needs CPU-visible values. Do not have
`Tensor::get`, `as_f64_vec`, or debug formatting silently copy the entire
device allocation.

Define a runtime object responsible for:

- enumerating devices and reporting family, memory limits, and supported
  operations/dtypes;
- owning command queues and command buffers;
- allocating buffers with explicit storage mode and hazard policy;
- compiling/loading Metal shader functions and caching pipeline states;
- waiting for completion and retrieving asynchronous command errors;
- freeing all resources without requiring global process shutdown.

The implementation must choose whether to use `MPSGraph`, MPS matrix
primitives, custom Metal compute pipelines, or a mix on a per-operation basis.
Record for each op which implementation is used; do not treat MPSGraph support
as evidence that arbitrary Rust tensor operations execute on-device.

## Ordered engineering tickets

1. **Platform feasibility:** select minimum macOS and hardware versions,
   validate the Rust binding and native build/link path, and prove a Metal
   device can be created on Apple CI.
2. **Runtime/capabilities:** enumerate devices, report capabilities, compile a
   trivial kernel, and test unavailable runtime/device errors.
3. **Storage/transfers:** add opaque Metal allocations, checked size limits,
   host-to-device/device-to-host copies, and deterministic resource ownership.
4. **Pointwise kernel:** implement float32 add and ReLU as the first supported
   kernels; add multiply and reductions only after shader validation.
5. **GEMM:** implement rank-2 float32 matrix multiply through a supported
   Apple primitive and specify transposition/leading-dimension behavior.
6. **Autograd:** add derivative kernels and ensure command ordering covers
   forward values and backward reads.
7. **Module path:** train a small Linear model and perform optimizer updates
   with all parameters, gradients, and outputs on the device.
8. **Hardening/performance:** test allocation pressure, command failure,
   device removal, queue synchronization, and teardown; profile before adding
   command-buffer batching or memory reuse.

## Required tests and platform gates

- Every operation gets CPU differential tests for singleton, odd, empty, and
  non-square shapes.
- Device tests verify actual device allocation and command submission, not only
  matching output values from the software runtime.
- Add gradient checks for all training-eligible ops.
- Test repeated allocation/drop, synchronization errors, and host-copy
  visibility.
- Linux/Windows jobs must compile with the MPS feature disabled; macOS jobs
  test feature-enabled compilation; Apple hardware jobs are required before
  declaring native support.

## Release boundary

The initial supported MPS matrix should list exact macOS version, chip family,
dtype, layout, and op. Unsupported combinations remain typed errors. No
transparent CPU fallback is permitted in the native MPS path.
