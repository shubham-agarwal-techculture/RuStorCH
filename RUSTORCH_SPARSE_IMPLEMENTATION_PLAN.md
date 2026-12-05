# Sparse Tensor and Autograd: Design and Implementation Plan

## Status and scope

CPU COO, CSR, and CSC construction/conversion, dense conversion, selected
arithmetic/reductions/transposes, dense matmul, and bounded serialization exist.
CSR-by-dense matmul supports first-order autograd through a caller-supplied
dense values tensor. Sparse-layout gradients, CSC and elementwise autograd,
higher-order sparse gradients, and GPU/distributed kernels remain incomplete.

## Design contract

- Define canonicalization, duplicate, zero-elimination, and sorted-index rules
  for every sparse format.
- Separate logical shape from stored entries and guard all pointer/index
  arithmetic and allocations.
- Preserve dtype/device semantics and reject unsupported format combinations.
- Specify whether gradients are dense or preserve the input sparse pattern.
- Sparse serialization must be versioned, bounded, and validate structure
  before allocation.
- Never densify an operation silently when its complexity could scale with the
  full logical tensor size.

## Proposed architecture

1. Define a shared sparse metadata contract: format, shape, dtype, index width,
   coalescing state, and device.
2. Keep COO as a construction/interchange form and CSR/CSC as compressed
   execution forms.
3. Add kernels directly over compressed arrays for sparse arithmetic and
   reductions; use dense conversion only in explicitly named dense-result APIs.
4. Represent differentiable sparse values as a Tensor with a stable mapping
   from value positions to coordinates.
5. Add sparse gradient containers that preserve coordinates where valid and
   define accumulation/coalescing rules.
6. Reuse versioned serialization with checksums and entry/dimension limits.

## Implementation phases

### S1. Canonical format semantics

- Decide whether direct constructors allow duplicate indices; define behavior
  for conversion, addition, multiplication, and serialization.
- Document sortedness, explicit zeros, and coalescing invariants.
- Add property tests for COO↔CSR↔CSC round trips, empty shapes, duplicate
  entries, and malformed pointers.

### S2. Complete CPU operators

- Add sparse-dense and dense-sparse matmul, sparse transpose variants,
  reductions with keep-dimension options, and selected sparse/dense arithmetic.
- Add sparse-sparse matmul only with a documented output layout and complexity.
- Verify operations do not accidentally allocate full dense shapes.
- Add randomized comparison against dense reference results.

### S3. Sparse autograd

- Make CSR and CSC stored values differentiable without detaching the structural
  coordinate mapping.
- Implement CSR/CSC by dense matmul backward for stored values and dense input.
- Implement sparse-sparse and sparse elementwise gradients for a bounded
  operator allowlist.
- Define duplicate-coordinate gradient coalescing and leaf/non-leaf accumulation.
- Add gradcheck, gradgradcheck where supported, detach/no-grad, and saved
  structure mutation tests.

### S4. Serialization and integration

- Serialize layout, dimensions, indices, values, dtype, and format version.
- Add checksums, resource caps, malformed-data fuzzing, and sparse checkpoint
  coverage.
- Integrate sparse parameters/gradients with optimizers only after their
  accumulation contract is stable.

### S5. Accelerators and distributed

- Add GPU sparse kernels only for formats supported by the native backend.
- Add distributed sparse collectives only with a stable wire representation.
- Publish a per-op, per-layout, per-dtype, per-device capability matrix.

## Acceptance criteria

- Every advertised sparse op passes dense differential and structural tests.
- Sparse memory use scales with stored entries for operations advertised as
  sparse-preserving.
- Autograd gradients match numerical references and respect duplicate policies.
- Serialization rejects malformed and oversized payloads before unbounded
  allocation.

## Repository integration map

Sparse tensor code, `SparseCoo`, `SparseCsr`, `SparseCsc`, and
`QuantizedTensor` are defined in `rustorch-tensor/src/lib.rs`; shared `Layout`
and error kinds are in `rustorch-core/src/lib.rs`. Serialization is in
`rustorch-serialize/src/lib.rs`; autograd rules and saved-tensor behavior are
implemented in the tensor/autograd crates; distributed collectives are in
`rustorch-distributed/src/lib.rs`.

Current code already has bounded COO/CSR/CSC construction and conversion,
selected arithmetic/reductions/transposes, dense interactions, bounded
serialization, and first-order CSR-by-dense autograd. This plan extends those
paths; it does not imply sparse-layout gradients, CSC gradients, sparse
elementwise gradients, higher-order sparse gradients, or accelerator kernels
already work.

## Canonical representation contract

Use the following initial policy and test existing behavior before migrating:

- COO input may contain duplicate coordinates and unsorted entries.
- `coalesce()` sorts lexicographically, sums duplicates in source dtype's
  accumulation policy, and returns deterministic coordinates.
- CSR and CSC public constructors require valid, monotonic pointers and
  in-range indices. Canonical compressed output is sorted and has no duplicate
  index within a row/column.
- Conversion to CSR/CSC coalesces duplicates. Exact zero values are retained;
  removing them is an explicit `eliminate_zeros()` operation so gradients and
  round trips do not silently change stored structure.
- Indices are nondifferentiable. A values-gradient is associated with a
  canonicalized structure and duplicate source entries receive the coalesced
  value gradient according to the documented mapping.
- Every dimension, pointer, offset, multiplication, and allocation uses
  checked arithmetic and the current entry/major-dimension limits.

If existing constructor behavior conflicts, document the compatibility impact
and implement normalization explicitly rather than weakening validation.

## Operator and gradient rollout

For each operator, publish supported `(format, operand layout, dtype, device)`
combinations. Initial CPU rollout:

1. Finish CSR/CSC transpose and reductions; keep sparse-preserving results in
   compressed storage.
2. Add sparse-dense and dense-sparse matmul with dense output where mathematically
   required. Establish a work/memory bound before execution.
3. Add sparse elementwise operations only when coordinate union/intersection
   behavior is explicit; do not silently densify.
4. Add sparse-sparse matmul after output format and duplicate coalescing are
   deterministic.
5. Add autograd for CSR-by-dense values and dense operand, then mirror for CSC.
   For `C = A @ B`, stored-value gradient at `(r,c)` is the reduction of
   `grad_C[r,:] * B[c,:]`; dense-input gradient is `A^T @ grad_C` for real
   values. Complex support remains a separate dependency.
6. Add elementwise gradients and higher-order gradients only with a defined
   sparse structure policy. If structure can change discontinuously, reject
   unsupported higher-order paths rather than fabricating a gradient.

## Required tests

- Property tests for COO→CSR→CSC→COO, including empty dimensions, empty rows,
  duplicate coordinates, unsorted coordinates, explicit zeros, and boundary
  indices.
- Malformed pointer tests: wrong pointer count, nonzero first pointer,
  decreasing pointers, final pointer mismatch, and out-of-range indices.
- Random sparse-vs-dense differential tests with controlled density, plus
  allocation instrumentation proving sparse-preserving operations scale with
  `nnz`, not full logical element count.
- Gradcheck for values and dense operands; test missing gradients, duplicate
  coalescing, repeated backward, `no_grad`, detach, and saved-structure
  mutation.
- Serialization tests for every format, version compatibility, checksum,
  truncation, hostile lengths, and invalid index-width metadata.
- Test documented error behavior at each configured size cap and one beyond it.

## Integration boundary

Sparse optimizer support requires a stable gradient container and explicit
optimizer semantics for sparse updates (including momentum/weight decay).
Until then, sparse tensors may be inputs to supported dense layers but must not
be accepted as trainable parameters by optimizers that cannot preserve sparse
semantics. CUDA, MPS, and distributed sparse support each require independent
capability entries and dedicated native/integration tests.
