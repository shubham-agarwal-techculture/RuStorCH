# Native CUDA Backend

This guide describes the native CUDA slice currently present in `rustorch-cuda`.
It is a low-level experimental API, not CUDA support for the framework's
`Tensor` type.

## Status at a glance

| Capability | Current state |
|---|---|
| Optional Cargo feature | Implemented |
| CUDA driver/device discovery | Implemented behind `cuda` |
| Runtime/context and default stream | Implemented |
| Opaque byte allocation | Implemented |
| Synchronous host/device and same-runtime device copies | Implemented |
| Float32 pointwise kernels | Implemented; requires actual device to execute |
| Float32 sum reduction | Implemented; requires actual device to execute |
| NVRTC kernel compilation | Implemented; validated with CUDA Toolkit 12.1 |
| `Tensor::to_device(Device::Cuda(_))` | Not implemented |
| Tensor operation dispatch or CUDA autograd | Not implemented |
| Float64/float16, broadcast, non-contiguous kernels | Not implemented |
| GEMM, cuBLAS, CUDA NN/optimizer path | Not implemented |
| Linux and NVIDIA-hardware validation | Not yet completed |

`capabilities()` deliberately returns `BackendCapabilities::unavailable()`.
This prevents callers from interpreting the experimental buffer kernels as a
complete tensor backend. The `SoftwareCudaRuntime` is a separate CPU reference
helper and must not be used as evidence of native CUDA execution.

## Prerequisites and Cargo features

The CUDA dependency is optional. CPU-only builds do not compile cudarc, load a
CUDA driver, or require CUDA headers and libraries.

Use the umbrella feature to activate native CUDA support:

```toml
[dependencies]
rustorch = { path = "../rustorch", features = ["cuda"] }
```

Or depend on the backend crate directly:

```toml
[dependencies]
rustorch-cuda = { path = "../rustorch-cuda", features = ["cuda"] }
```

The feature currently enables cudarc 0.19.10 with CUDA 12.1 bindings
(`cuda-12010`), the driver API, NVRTC, and fallback dynamic loading. Runtime
creation needs the NVIDIA driver library and a visible CUDA device. It also
compiles the embedded kernels through NVRTC when constructing `CudaRuntime`.
Installing only the CUDA compiler toolkit does not provide the NVIDIA driver
or a CUDA device.

## Device discovery and runtime lifecycle

With the feature enabled, `available_devices()` returns
`Result<Vec<Device>, Error>`. A successful empty vector means the driver was
queryable but no devices were visible. A `DeviceUnavailable` error means driver
initialization or enumeration failed. `device(ordinal)` validates an ordinal
against the discovered devices.

`CudaRuntime::new(ordinal)` then creates a cudarc CUDA context, selects its
default stream, compiles and loads the pointwise/reduction module, and retains
the loaded functions. The runtime keeps the stream and context alive for all
buffers it creates. Drop the runtime and its buffers normally; resource
ownership is RAII-managed by cudarc.

Construction is currently all-or-nothing: even a caller that only needs a byte
buffer requires NVRTC and the embedded kernel module to load. Runtime construction
does not silently fall back to CPU execution.

## Buffer representation and transfer semantics

`CudaBuffer` owns an opaque device allocation represented internally as
`CudaSlice<u8>`. It exposes the owning `Device`, byte length, and empty-state
metadata, but no host pointer or typed view.

- `allocate_bytes(n)` creates `n` zero-initialized bytes. A zero-byte buffer is
  valid and avoids issuing a CUDA allocation.
- `copy_from_host(bytes)` allocates an appropriately sized buffer, copies all
  bytes, and waits for transfer completion.
- `CudaBuffer::copy_from_host(bytes)` updates an existing buffer and requires
  an exact byte-length match.
- `copy_to_host()` copies the complete buffer to a new `Vec<u8>` and waits for
  completion.
- `copy_from_device(source)` requires equal byte lengths and buffers from the
  same `CudaRuntime` instance. Cross-runtime copies are rejected even if both
  contexts refer to the same ordinal.
- `synchronize()` waits for work submitted to the runtime's default stream.

Host-to-device and device-to-host copies are synchronous in this API. There is
no pinned-memory transfer, asynchronous transfer handle, peer copy, or
cross-device transfer contract yet.

### Float32 byte contract

Pointwise operations and `sum_f32` interpret the buffer payload as packed,
contiguous, little-endian IEEE-754 binary32 values. For `n` values, buffers
must contain exactly `4 * n` bytes. On Rust callers, encode/decode with
`f32::to_le_bytes` and `f32::from_le_bytes`; do not rely on host-native
endianness.

The buffer itself has no dtype, shape, strides, or autograd metadata. The
caller is responsible for ensuring the bytes represent the intended values.

## Supported native kernels

### Pointwise float32

`CudaRuntime::pointwise_f32(op, left, right)` supports:

| Operation | Right operand | Per-element behavior |
|---|---|---|
| `Add` | required | `left + right` |
| `Sub` | required | `left - right` |
| `Mul` | required | `left * right` |
| `Div` | required | `left / right` using IEEE float behavior |
| `Neg` | forbidden | `-left` |
| `Relu` | forbidden | `left < 0 ? 0 : left` |

Binary operands must have equal lengths. Unary operators reject an unexpected
right operand. Broadcasting, shape inference, aliasing, and non-contiguous
inputs are not supported. The operation returns a newly allocated device
buffer. Empty inputs return a zero-byte output without launching a kernel.

Element count is limited to `u32::MAX`, which matches the kernel argument
contract. Non-multiple-of-block-size inputs are supported by an explicit bounds
check; the GPU-gated comparison fixture uses 513 elements.

### Float32 sum

`CudaRuntime::sum_f32(input)` returns a four-byte buffer containing one
little-endian float32 result. Empty input returns `+0.0`. Non-empty input uses
a two-stage reduction:

1. A grid of 256-thread blocks accumulates partial sums.
2. One 256-thread block reduces the partials to the output.

Accumulation is float32. Since the reduction order is parallel, its result is
not guaranteed to be bit-identical to sequential CPU accumulation. Tests
should use an appropriate absolute/relative tolerance for larger or
ill-conditioned inputs.

## Minimal usage example

This example shows the byte-oriented API. It is intentionally not a `Tensor`
example:

```rust,ignore
use rustorch_cuda::{CudaPointwiseOp, CudaRuntime};

fn add_on_cuda(left: &[f32], right: &[f32]) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    assert_eq!(left.len(), right.len());
    let runtime = CudaRuntime::new(0)?;
    let left_bytes: Vec<u8> = left.iter().flat_map(|x| x.to_le_bytes()).collect();
    let right_bytes: Vec<u8> = right.iter().flat_map(|x| x.to_le_bytes()).collect();
    let left_device = runtime.copy_from_host(&left_bytes)?;
    let right_device = runtime.copy_from_host(&right_bytes)?;
    let output = runtime.pointwise_f32(
        CudaPointwiseOp::Add,
        &left_device,
        Some(&right_device),
    )?;
    let bytes = output.copy_to_host()?;
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("four-byte chunk")))
        .collect())
}
```

The snippet requires a working NVIDIA driver, a visible CUDA device, and a
working NVRTC installation. It will return a typed error if those requirements
are not met. The API does not transfer a RuStorCH `Tensor` or attach gradients.

## Errors and caller responsibilities

The backend maps failures to the core error categories:

- `UnsupportedBackend`: native CUDA feature is disabled or NVRTC initialization
  is unavailable;
- `DeviceUnavailable`: driver, device, transfer, synchronization, or launch
  failure;
- `Allocation`: allocation failure or a byte count outside the supported
  range;
- `DeviceMismatch`: an input buffer belongs to a different runtime;
- `InvalidShape`: byte-length mismatch, non-float32-aligned input, invalid
  operand arity, or element count outside the kernel argument range;
- `UnsupportedOperator`: embedded PTX/module or function loading/compilation
  failure;
- `InternalInvariant`: an internal non-empty allocation unexpectedly lacks
  device storage.

Errors are returned rather than converted to CPU results. cudarc's dynamic
loader can panic when the driver library is absent; the narrow driver
initialization boundary is caught and converted to `DeviceUnavailable`.

The caller must validate semantic shape and dtype independently because raw
buffers do not carry that metadata. Keep host/device conversion explicit.

## Validation and support gates

Validated locally on Windows with CUDA Toolkit 12.1:

- default-feature crate tests pass without loading CUDA;
- `--features cuda` compiles against the CUDA 12.1 cudarc binding;
- the no-driver path reports `DeviceUnavailable` instead of unwinding;
- the embedded pointwise and reduction source compiles through NVRTC;
- byte count, operator arity, and element-count guards are covered by tests;
- workspace all-features tests, rustfmt, and `git diff --check` pass.

Not validated locally: actual device enumeration, allocation, transfers,
kernel launches, numerical output, allocation pressure, or teardown on NVIDIA
hardware. The numerical differential test is marked ignored and requires a
CUDA-capable machine. Compile-only and NVRTC checks are not a substitute for
hardware execution.

Do not advertise a CUDA tensor backend until device-owned storage is integrated
with `Tensor`, supported operators dispatch without CPU fallback, operation and
gradient tests pass on hardware, and capability reporting accurately describes
the implemented matrix.

## Next implementation milestones

1. Run the existing allocation/copy/pointwise/reduction differential tests on
   an NVIDIA Windows host and a separately configured Linux host.
2. Add rank-2 float32 GEMM, preferably through the selected maintained cuBLAS
   binding; define row-major layout and accumulation behavior first.
3. Extract a backend-neutral boundary so `rustorch-tensor` can use CUDA storage
   without depending cyclically on `rustorch-cuda`.
4. Integrate `Tensor::to_device`, CPU copy-back, dtype/shape/stride validation,
   mixed-device rejection, and operation dispatch.
5. Add first-order autograd for supported operators; do not enable optimizer
   training before gradient and model-level hardware tests pass.
6. Publish per-operation, dtype, layout, toolkit, OS, and architecture
   capability metadata only after the corresponding runtime tests pass.
