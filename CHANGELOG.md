# Changelog

## Unreleased

- Added a bounded TCP coordinator and process groups for framed, checksummed
  barrier and floating-point all-reduce collectives with timeouts.
- Added an explicit DDP wrapper that synchronizes CPU gradients with sum/mean
  and treats missing local gradients as zeros.
- Expanded graph and ONNX export with Exp, Log, Sqrt, Tanh, and Reshape.
- Added validated CSR/CSC conversion, sparse arithmetic/reductions/transposes,
  first-order CSR-by-dense autograd, and bounded sparse serialization.
- Added per-channel affine/symmetric quantization metadata and quantize,
  dequantize, and fake-quantize execution.
- Added bounded background-worker prefetch for map-style and iterable data
  loaders, with cancellation-aware shutdown and ordering tests.
- Hardened graph shape inference, ONNX protobuf metadata/initializer encoding,
  and the flattened-value-count C ABI contract; validated a float64 export with
  the ONNX checker.
- Replaced the abbreviated license file with the canonical Apache-2.0 text.
- Made the pinned reference script reject mismatched environments and use
  fixed expected values while comparing real Rust outputs against PyTorch.
- Added the Rust workspace and crate boundaries.
- Added status, error, compatibility, and benchmark report foundations.
- Added pinned PyTorch differential-test tooling.
- Added CI and security configuration.
- Added Phase 6 CPU backend capabilities, allocator statistics, blocked GEMM,
  and device/capability contracts.
- Added typed CUDA/MPS unavailable-device APIs and documented experimental
  accelerator boundaries.
- Added Phase 7 COO sparse tensors, per-tensor quantization metadata, fake
  quantization/dequantization, dtype-promotion contracts, complex/float8
  capability types, and mixed-precision state contracts.
