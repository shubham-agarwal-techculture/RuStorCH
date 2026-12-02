# Phase 7 Milestone Report

## Status

Partial implementation. Phase 7 now provides public COO sparse and per-tensor
quantized tensor substrates, but the complete sparse, quantized, complex,
float8, and accelerator matrices remain bounded or unsupported.

## Implemented

- Added sparse layout and sparse-format capability types.
- Added validated quantization scheme and metadata types.
- Added per-tensor affine/symmetric metadata validation.
- Added COO construction, duplicate coalescing, dense conversion, sparse
  sum, and rank-2 sparse matmul.
- Added per-tensor int8/uint8 quantize, dequantize, and fake-quantize APIs.
- Added dtype-promotion helper contracts.
- Added complex64/complex128 capability types.
- Added explicit float8 E4M3/E5M2 format types.
- Added autocast and loss-scale state contracts.
- Updated compatibility documentation for supported and unsupported Phase 7
  surfaces.

## Explicitly Unsupported

- CSR/CSC storage and kernels.
- Sparse GPU kernels and distributed sparse collectives.
- Per-channel quantization metadata execution.
- Quantized linear and convolution kernels.
- Quantized training backward/autograd.
- Complex tensor storage and arithmetic.
- Float8 tensor storage and arithmetic.
- Hardware-accelerated mixed precision.
- Quantized and sparse accelerator serialization.

## Validation

- Phase 7 implementation must pass formatting, workspace tests, all-feature
  tests, and strict Clippy.
- Cross-backend, hardware, and pinned low-precision differential tests require
  unavailable accelerator/runtime support.

## Remaining Work

- CSR/CSC representations and pointer validation.
- Sparse autograd backward nodes.
- Per-channel quantization.
- Quantized linear and convolution.
- Complex storage, arithmetic, and conjugate gradients.
- Float8 emulation and backend-supported operations.
- Autocast operation dispatch and mixed-precision optimizer integration.
- Sparse/quantized format serialization and checksums.
- Stable benchmark reports for every implemented subset.

## Sign-Off

Phase 7 is **not complete** until the remaining exit criteria in
[RUSTORCH_PHASE_7_PLAN.md](./RUSTORCH_PHASE_7_PLAN.md) are implemented and
validated.
