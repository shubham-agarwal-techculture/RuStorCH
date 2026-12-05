# Phase 8 Milestone Report

## Status

Partial implementation. Phase 8 now includes a bounded Rust-native Graph IR,
CPU trace/replay, graph serialization, graph optimization, ONNX protobuf
export, accelerator lowering contracts, C ABI exports, and a C/C++ header.

## Implemented

- Graph IR values, constants, nodes, attributes, validation, and builder APIs.
- Bounded Linear tracing with transpose, matmul, bias, and ReLU operations.
- CPU graph replay and graph caching.
- Dead-node elimination with an optimization report.
- Versioned binary graph encoding and decoding.
- ONNX ModelProto-compatible protobuf writer for the supported operator subset.
- ONNX export for Exp, Log, Sqrt, Tanh, and Reshape, including an int64 shape
  initializer for Reshape.
- ONNX shape inference, ONNX tensor raw-data initializers for float32/float64,
  and a smoke export validated with ONNX 1.18.0's checker.
- Explicit CUDA/MPS lowering rejection with typed backend errors.
- C ABI graph load, run, unload, ABI-version, and error APIs.
- C ABI input/output counts are flattened f64 element counts; multi-input
  execution and count mismatch handling have focused tests.
- C-compatible C++ header for ABI declarations.
- Focused tests for replay, round trips, optimization, ONNX encoding,
  accelerator rejection, malformed graphs, and C ABI execution.

## Explicitly Unsupported

- Native CUDA/MPS hardware kernel lowering and device memory management.
- General convolution trace APIs.
- Full optimization pass implementation.
- General ONNX import and non-float32/float64 constant initializer export.
- Full ONNX operator coverage and runtime differential validation.
- C++ RAII wrapper compilation/runtime integration (no C++ compiler is
  available in the current validation environment).
- TorchScript or `torch.compile` parity.

## Validation

```powershell
cargo test -p rustorch-compile
cargo fmt --all -- --check
```
