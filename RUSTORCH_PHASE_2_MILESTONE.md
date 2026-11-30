# Phase 2 Milestone Report

## Summary

- Phase: 2 - Core CPU Operators and Linear Algebra
- Status: experimental CPU compute substrate
- Rust toolchain: stable 1.100.1
- Reference runtime: Python 3.12, PyTorch 2.8.0, NumPy 2.1.3
- Result: implementation tests, strict lint, and workspace validation passed

## Implemented

### Elementwise and numerical operations

- Negation.
- Scalar power.
- Square root and reciprocal square root.
- Exponential and natural logarithm.
- Sine, cosine, and tanh.
- Floor and ceiling.
- Clamp.
- Less/less-equal/greater/greater-equal comparisons.
- In-place `add_`.
- Scalar addition and scalar multiplication.
- Copy-on-write and independent fill behavior.

### Reductions

- Scalar sum and mean.
- Minimum and maximum.
- Flat argmin and argmax.
- `sum_dim(dim, keepdim)`.
- `mean_dim(dim, keepdim)`.
- Stable softmax.
- Log-softmax.
- Logsumexp.
- Cumulative sum.

### Tensor assembly and indexing

- Cat.
- Stack.
- Where.
- Index select.
- Topk.
- Existing split and chunk operations.

### Linear algebra

- Dot.
- Outer product.
- Matrix-vector/matrix-matrix multiplication.
- Matrix trace.
- Invalid shape and dtype checks.

### Randomness

- Deterministic CPU generator.
- Uniform values.
- Box-Muller normal values.
- Raw state get/set.
- Reproducible state restoration.

### Public API

- `CPUGenerator` exported through the umbrella crate.
- Tensor operations exposed on the public `Tensor` type.
- Tensor and CPU compatibility statuses remain experimental.

## Validation

| Check | Result |
|---|---|
| Rust formatting | Pass |
| Workspace unit and integration tests | Pass |
| Tensor unit tests | 12 pass |
| Strict Clippy | Pass |
| Workspace rustdoc | Pass |
| Cargo-deny | Pass |
| Compatibility matrix validator | Pass |
| PyTorch 2.8.0 differential smoke test | Pass |

## Test coverage

Phase 2 tests cover:

- Cat, stack, and where.
- Dimensional sum and mean.
- Matmul and trace.
- Dot and outer.
- Unary operations.
- Stable softmax.
- Deterministic uniform and normal RNG.
- Logsumexp.
- Index select.
- Topk.
- Cumulative sum.

## Differential status

The pinned PyTorch smoke test remains the machine-independent Phase 0/1
matrix-product fixture. The Rust tests are fixed-result unit tests and do not
yet constitute a complete machine-readable Rust/PyTorch differential matrix.

## Benchmarks

No measured PyTorch-comparable benchmark suite was added. The existing
benchmark record remains a placeholder. No performance claim is made.

## Known limitations

- Advanced elementwise operations are incomplete.
- Dimensional reductions do not cover the full statistical reduction set.
- Broadcasting is implemented for existing operations but is not yet backed
  by a shared reusable iterator in every kernel.
- Index select, topk, and cumsum use logical tensor values and are not optimized
  kernels.
- Topk and index select currently operate through public tensor shape/index
  validation, without full sorting and advanced-indexing parity.
- Scatter, gather, searchsorted, unique, histogram, and cumulative min/max are
  not implemented.
- Random distributions do not yet include full Poisson/gamma implementation.
- Matrix multiplication is limited to vectors and 2D matrices.
- Batched GEMM is not implemented.
- Advanced linear algebra is not implemented.
- BLAS integration is not implemented.
- Live view alias mutation remains copy-on-write rather than PyTorch-style
  shared mutation.
- Float16/bfloat16 operation parity is incomplete.
- A complete machine-readable Rust/PyTorch differential harness is incomplete.
- Property/fuzz/ Miri and sanitizer infrastructure is not complete.

## Compatibility

Experimental:

- Tensor API.
- CPU backend.
- Elementwise operations.
- Basic reductions.
- Cat/stack/where.
- Index select/topk/cumsum.
- RNG.
- Dot/outer/matmul/trace.

Unsupported:

- Autograd.
- Neural-network modules.
- Data loaders.
- Optimizers.
- Serialization.
- Compiler.
- Distributed execution.
- CUDA.
- MPS.

## Phase 3 readiness

Before full Phase 3 implementation:

1. Decide and document live view alias semantics.
2. Replace copy-on-write view mutation if PyTorch compatibility is required.
3. Add machine-readable Rust/PyTorch differential coverage.
4. Expand indexing, sorting, and scatter operations.
5. Add batched GEMM or mark it unsupported.
6. Add property tests and Miri coverage for new kernels.
