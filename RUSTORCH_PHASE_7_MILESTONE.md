# Phase 7 Milestone Report

## Status

Partial implementation. Phase 7 now provides COO/CSR/CSC CPU sparse operations,
bounded sparse serialization, first-order CSR-by-dense autograd, and per-tensor
and per-channel quantization execution. The complete sparse-autograd, quantized
operator/training, complex, float8, and accelerator matrices remain incomplete.

## Implemented

- Added sparse layout and sparse-format capability types.
- Added validated quantization scheme and metadata types.
- Added per-tensor affine/symmetric metadata validation.
- Added COO construction, duplicate coalescing, dense conversion, sparse
  sum, and rank-2 sparse matmul.
- Added validated CSR/CSC construction and COO conversion, sparse arithmetic,
  reductions, transpose, and CSR/CSC-by-dense matmul.
- Added bounded, versioned CSR/CSC serialization.
- Added first-order autograd for CSR-by-dense matmul through a caller-supplied
  differentiable values tensor and the dense right operand.
- Added per-tensor and per-channel int8/uint8 quantize, dequantize, and
  inference-style fake-quantize APIs.
- Added dtype-promotion helper contracts.
- Added complex64/complex128 capability types.
- Added explicit float8 E4M3/E5M2 format types.
- Added autocast and loss-scale state contracts.
- Updated compatibility documentation for supported and unsupported Phase 7
  surfaces.

## Explicitly Unsupported

- Sparse GPU kernels and distributed sparse collectives.
- Quantized linear and convolution kernels.
- Sparse elementwise autograd, CSC matmul autograd, higher-order sparse
  gradients, and sparse-layout gradient accumulation.
- Straight-through fake-quant autograd and quantized training behavior.
- Complex tensor storage and arithmetic.
- Float8 tensor storage and arithmetic.
- Hardware-accelerated mixed precision.
- Quantized accelerator serialization and state-dict integration.

## Validation

- Phase 7 implementation must pass formatting, workspace tests, all-feature
  tests, and strict Clippy.
- Cross-backend, hardware, and pinned low-precision differential tests require
  unavailable accelerator/runtime support.

## Remaining Work

- Complete sparse autograd and sparse-layout gradient semantics.
- Per-channel observer/calibration integration.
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
