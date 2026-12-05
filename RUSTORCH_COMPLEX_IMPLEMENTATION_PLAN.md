# Complex Tensor Support: Design and Implementation Plan

## Status and scope

The core currently has complex dtype capability metadata, but `DType`,
`Storage`, `Tensor`, promotion, kernels, serialization, and autograd do not
provide integrated complex64/complex128 tensors. This plan is for first-class
complex tensors, not a standalone pair-of-floats convenience type.

## Design contract

- Define complex64 as two IEEE-754 binary32 components and complex128 as two
  binary64 components.
- Specify construction, extraction, casting, equality, NaN/infinity, and
  serialization semantics.
- Centralize promotion with real floating dtypes; reject unsupported integer,
  quantized, sparse, or accelerator combinations explicitly.
- Implement conjugation and complex arithmetic with tested component formulas.
- Define autograd using a documented complex-gradient convention (Wirtinger
  derivatives or the framework's selected conjugate convention); never reuse
  real backward formulas without proof.

## Proposed architecture

1. Add complex scalar/value types and `DType::Complex64/Complex128`.
2. Extend storage with typed complex buffers rather than encoding components as
   unrelated adjacent real values in public tensor semantics.
3. Extend tensor construction/access, dtype size, casting, promotion, and
   serialization versioning.
4. Add CPU kernels for arithmetic, conjugate, reductions, and rank-2 matmul.
5. Add autograd rules consistent with the chosen convention.
6. Add module/optimizer policy: complex parameters require real-valued loss
   semantics and tested update rules.
7. Add backend capability reports; accelerators remain unsupported until their
   native kernels pass complex tests.

## Implementation phases

### X1. Semantic specification

- Choose gradient convention and document complex loss requirements.
- Specify integer-to-complex and real-to-complex promotion.
- Define comparison, ordering, clipping, reductions, and serialization rules.
- Add reference fixtures from a pinned numerical library.

### X2. Type/storage foundation

- Add dtype metadata and byte sizes.
- Add complex storage allocation, read/write, copy-on-write, and shape support.
- Add constructors from real/imaginary slices and safe accessors.
- Validate round trips, empty tensors, and storage lifetime.

### X3. CPU operations

- Implement add/subtract/multiply/divide, negation, conjugate, absolute value,
  exp/log/sqrt, sum, and matrix multiplication.
- Specify accumulation precision and stable exceptional-value behavior.
- Differential-test against the pinned reference for random and edge inputs.

### X4. Autograd

- Implement and gradcheck complex-valued operations under the selected
  convention.
- Test real-valued losses of complex outputs, conjugate cases, repeated
  backward, and higher-order behavior where supported.
- Return typed unsupported errors for unimplemented backward rules.

### X5. Serialization and integration

- Version tensor/state-dict formats to encode complex components explicitly.
- Add corruption, endian, and cross-version tests.
- Add NN/optimizer policy tests and document unsupported modules.
- Publish compatibility tables per op/dtype/backend.

## Acceptance criteria

- Complex arithmetic and gradients pass independent reference comparisons.
- Serialization is lossless for finite values, signed zero, infinities, and NaNs
  according to the format contract.
- Real/complex promotion is centralized and tested.
- No backend advertises complex support without actual operation and backward
  tests.

## Exact repository integration

The relevant foundations are `rustorch-core/src/lib.rs`,
`rustorch-tensor/src/lib.rs`, `rustorch-serialize/src/lib.rs`,
`rustorch-autograd/src/lib.rs`, `rustorch-nn/src/lib.rs`, and
`rustorch-optim/src/lib.rs`.

Today `ComplexDType` is only capability metadata in core. `DType` currently
ends at Float64; `Scalar` has only real scalar variants; tensor `Storage` is a
private enum of real-valued vectors; and the general tensor path frequently
converts values through `as_f64_vec()`. A complex implementation must audit
all such conversions. They must not silently discard the imaginary component.

## Normative first-release semantics

- Add `Complex64 { re: f32, im: f32 }` and `Complex128 { re: f64, im: f64 }`
  value structs. Their names describe total component width, consistent with
  the matching tensor dtypes.
- Add `DType::Complex64` and `DType::Complex128`; `element_size()` is 8 and
  16 bytes respectively. Append new stable serialization IDs 14 and 15; never
  renumber IDs 1–13.
- Add `Scalar::Complex(ComplexScalar)` and constructors such as
  `Tensor::from_complex64_slice` and `Tensor::from_complex128_slice`, plus
  typed extraction methods. Do not overload `as_f64_vec()` for complex values.
- Promote real floating types to complex when paired with complex: real values
  convert to `(x, +0)`, Complex64 promotes to Complex128 when paired with
  Float64 or Complex128. Integer-to-complex conversion is explicit initially;
  implicit mixed integer/complex arithmetic returns `DtypeMismatch`.
- Equality is component-wise IEEE equality; NaN is unequal, signed zero
  compares equal. Ordering, min/max, clipping, and boolean conversion are
  unsupported and return typed errors.
- Complex division, exp/log/sqrt, conjugate, absolute value, sum, and matrix
  multiplication use documented component formulas and preserve IEEE
  exceptional values. `abs` returns the corresponding real dtype.
- First release supports CPU only. Sparse, quantized, CUDA, and MPS complex
  combinations return `UnsupportedDtype` or `UnsupportedBackend`.

Use the real-inner-product gradient convention
`dL = Re(sum(conj(g) * dz))`, matching the commonly used conjugate-Wirtinger
gradient representation. Require a real-valued scalar loss for backward from
complex outputs; define and test each backward formula against this convention.
Do not advertise optimizer support until updates, weight decay, and optimizer
state use complex arithmetic correctly.

## Dependency-ordered implementation tasks

1. **Spec and fixtures:** pin the reference implementation and add fixtures
   for arithmetic, exceptional values, promotion, and the gradient convention.
2. **Type system:** add value structs, dtype metadata, promotion cases, scalar
   conversions, and exhaustive match coverage. Keep serialization IDs stable.
3. **Storage/access:** add typed complex storage, allocation, clone, views,
   copy-on-write, equality, constructors, accessors, and typed errors for real
   accessors on complex tensors.
4. **CPU operators:** implement elementwise arithmetic, conjugate, abs,
   exp/log/sqrt, sum, and rank-2 matmul. Keep separate typed kernels rather
   than routing through `f64`.
5. **Autograd:** implement only the ops with derived backward formulas; test
   real-valued objectives, conjugation, broadcast reduction, and accumulation.
   Higher-order gradients remain unsupported until separately derived.
6. **Persistence:** add complex byte encoding in tensor serialization and
   state dicts, preserving component bit patterns; reject invalid lengths
   before allocation.
7. **NN/optimizer:** add a minimal complex Linear path and a supported
   optimizer only after complex gradients and state are verified.

## Verification gates

- Table-driven promotion tests for every real/complex pair and unsupported
  integer combination.
- Test component bit preservation for finite values, signed zeros, infinities,
  quiet NaNs, empty tensors, and non-contiguous views.
- Differential arithmetic tests against the pinned reference, including
  division by zero and branch-cut cases for log/sqrt.
- Finite-difference checks use real perturbations in both real and imaginary
  directions and validate the stated gradient convention.
- Test matmul shape errors, transposed operands, and accumulation precision.
- Round-trip serialization tests include truncation, invalid dtype IDs, and
  oversized dimensions.
- Do not change the global supported status until all public entry points
  either support complex or return a typed error without data loss.
