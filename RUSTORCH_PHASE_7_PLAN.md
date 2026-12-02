# Phase 7 Plan: Sparse, Quantized, and Mixed-Dtype Expansion

## Phase Objective

Extend RuStorCH beyond the dense float32/float64 CPU foundation with bounded
sparse representations, quantized tensor metadata and operators, complex
and float8 dtype contracts, and reliable mixed-precision execution.

Phase 7 must deliver:

- COO and bounded CSR/CSC sparse representations;
- sparse/dense conversion and interoperation;
- sparse matmul and reduction APIs;
- sparse autograd or explicit non-gradient status;
- quantized storage with scale and zero-point metadata;
- quantize/dequantize and fake-quantization APIs;
- observer modules and static/dynamic quantization entry points;
- quantized linear and bounded convolution behavior;
- complex arithmetic and gradient/conjugation contracts;
- float8 emulation or backend-supported operations;
- dtype-promotion and overflow tests;
- autocast contexts, loss scaling, overflow detection, and FP16/BF16 updates;
- mixed-precision serialization;
- explicit unsupported dtype/device combinations.

Phase 7 does not implement general sparse distributed collectives, arbitrary
quantization schemes, hardware vendor-specific quantization kernels, or a
complete JIT/accelerator dtype matrix unless a prerequisite phase provides
the required backend.

---

## Phase Inputs

- [RUSTORCH_PHASE_6_MILESTONE.md](./RUSTORCH_PHASE_6_MILESTONE.md)
- [RUSTORCH_PHASE_6_PLAN.md](./RUSTORCH_PHASE_6_PLAN.md)
- [RUSTORCH_PHASED_PLAN.md](./RUSTORCH_PHASED_PLAN.md)
- [PYTORCH_RUST_SYSTEM_PROMPT.md](./PYTORCH_RUST_SYSTEM_PROMPT.md)

Before implementation begins:

- resolve the Phase 6 sign-off or explicitly document CUDA/MPS as unsupported;
- preserve dense tensor shape, stride, offset, aliasing, and copy-on-write rules;
- preserve dtype promotion and overflow behavior;
- retain autograd no-grad and detach semantics;
- keep unsupported dtype/device combinations typed and discoverable;
- reserve `Layout::Sparse` and `Layout::Quantized` for explicit implementations;
- add tests before changing public dtype or layout enums;
- record pinned reference tolerances for each low-precision or complex dtype.

Every format, kernel, layout, dtype, backend, and autograd rule introduced in
Phase 7 must be listed in `compatibility/matrix.yaml`. Silent fallback or
dtype coercion is not permitted.

---

## 1. Scope and Exit State

At the end of Phase 7, RuStorCH should support a documented subset of:

- COO sparse tensors;
- CSR/CSC tensors for a bounded CPU-only operator matrix;
- sparse/dense and dense/sparse arithmetic;
- sparse matmul and reductions;
- sparse tensor copying and serialization;
- quantized 8-bit tensor storage with scale and zero-point metadata;
- per-tensor and bounded per-channel quantization metadata;
- quantize/dequantize and fake-quantize operations;
- observer modules;
- dynamic and static post-training quantization;
- quantized linear behavior;
- quantized convolution or an explicit unsupported entry;
- quantized autograd or explicit non-grad status;
- complex64/complex128 if storage and arithmetic contracts are stable;
- float8 emulation or a backend-supported float8 subset;
- dtype promotion rules across dense, sparse, quantized, complex, and low
  precision types;
- autocast context state;
- loss scaling;
- overflow detection;
- FP16/BF16 optimizer update paths;
- mixed-precision tensor and checkpoint serialization.

Out of scope unless a later phase promotes them:

- general sparse solver support;
- arbitrary sparse layout conversion in all directions;
- sparse GPU kernels;
- arbitrary quantizer classes;
- hardware calibration formats;
- fused vendor quantized operators;
- complete complex LAPACK support;
- float8 backward kernels on every accelerator;
- transparent mixed-precision graph mutation.

---

## 2. Inputs and Known Constraints

Existing contracts already define:

- `Layout::Strided`, `Layout::Sparse`, and `Layout::Quantized`;
- float16, bfloat16, float32, and float64 dtypes;
- integer dtypes and boolean tensors;
- CPU-only dense storage;
- explicit dtype casts;
- autograd through dense tensor operations;
- backend capability discovery;
- disk and state-dict serialization;
- no-unsafe public tensor and core crates.

Missing prerequisites:

- sparse storage types and constructors;
- quantization metadata types;
- complex dtype representations;
- float8 representations;
- dtype promotion tables;
- quantized state-dict formats;
- mixed-precision autocast state;
- overflow counters and loss-scaling state;
- sparse/quantized copy and serialization rules.

Phase 7 must preserve dense behavior and reject an unsupported combination
with `UnsupportedDtype`, `UnsupportedOperator`, `UnsupportedBackend`,
`DeviceMismatch`, or `InvalidShape` rather than guessing.

---

## 3. Workstreams

### 7A: Dtype and Layout Contracts

Extend core contracts before adding implementations.

Required contracts:

- explicit complex64 and complex128 dtype definitions;
- explicit float8 dtype metadata when an implementation is added;
- sparse layout metadata;
- quantized layout metadata;
- quantization scheme and axis metadata;
- quantization scale and zero-point value types;
- quantization dtype and range metadata;
- dtype promotion tables;
- device/layout/dtype compatibility queries;
- typed unsupported errors.

Complex storage must define real/imaginary layout and conjugation behavior.
Float8 storage must define format, exponent/mantissa layout, special values,
rounding, and overflow behavior. Never use an undocumented `u8` reinterpretation
as a public float8 contract.

Exit for 7A:

- public enums and metadata are documented;
- unsupported combinations are discoverable;
- existing dense dtypes remain unchanged;
- serialization can reject or preserve the new metadata explicitly.

### 7B: Sparse Tensor Substrate

Implement sparse tensors behind explicit layout APIs.

COO representation:

- indices as row-major coordinate pairs;
- values with an explicit dtype;
- shape and rank metadata;
- sorted and duplicate policy;
- coalescing and duplicate elimination;
- validation for bounds and overflow;
- CPU-only device and strided storage interoperation.

CSR/CSC representation:

- row/column pointers and column/row indices;
- bounded 32-bit or 64-bit index dtype policy;
- sorted indices policy;
- shape, nnz, and dtype metadata;
- CSR/CSC validation;
- conversion to/from COO;
- unsupported operations remain explicit.

Required operations:

- sparse to dense and dense to sparse;
- sparse plus/minus dense;
- sparse times dense;
- sparse indexing or an explicit unsupported status;
- sparse sum, mean, and bounded reductions;
- COO/CSR/CSC matmul;
- sparse/dense matmul;
- dense/sparse matmul;
- sparse transpose;
- sparse clone, detach, and contiguous/dense copy.

Sparse/dense index and shape mismatches must return typed errors.

### 7C: Sparse Autograd

Choose and document one of these behavior models:

- supported sparse forward and gradient propagation for linear and selected
  elementwise operations; or
- sparse tensors with no graph support and an explicit non-grad status.

If sparse autograd is implemented:

- gradients preserve sparse or dense layout according to the backward contract;
- leaf gradient accumulation follows existing gradient rules;
- indices never mutate after graph attachment;
- sparse matmul gradients preserve shape and dtype;
- sparse/dense mismatch behavior is explicit;
- no-grad and detach apply to sparse tensors.

No implementation may silently convert a sparse gradient to dense unless the
API documents that conversion.

### 7D: Quantized Storage

Add quantized tensor storage with metadata that is independent of dense values.

Required metadata:

- quantization scheme;
- scale and scale list for per-channel metadata;
- zero point and zero-point list;
- quantized dtype;
- quantization axis;
- dequantized dtype;
- device and layout;

Supported initial schemes:

- per-tensor affine;
- per-tensor symmetric;
- per-channel affine;
- per-channel symmetric only if validation is complete.

Quantized storage must reject:

- zero or non-finite scales;
- out-of-range zero points;
- axis equal to or outside rank;
- mismatched scale/axis lists;
- invalid quantized integer ranges;
- cross-device metadata mismatch.

### 7E: Quantization APIs

Implement CPU quantization primitives in bounded slices:

1. quantize float tensor to signed or unsigned integer storage;
2. dequantize to float32 or configured float dtype;
3. fake quantize using scale/zero-point metadata;
4. observer for min/max or moving average;
5. per-tensor calibration;
6. per-channel calibration;
7. dynamic quantization for linear;
8. static quantization for linear and one validated convolution family;
9. quantized linear forward and backend fallback;
10. quantized convolution or explicit unsupported status.

Quantizer, observer, and prepared-module APIs must be documented before they
become public re-exports.

Quantized autograd behavior must be:

- supported fake-quantization backward with a documented STE; or
- explicitly unsupported and non-grad outside fake quantization.

Never claim training support for a quantized real kernel unless backward and
optimizer behavior are tested.

### 7F: Complex and Float8

Complex support should initially cover CPU tensors and bounded arithmetic.

Implement or explicitly defer:

- complex64 and complex128 storage;
- real/imaginary constructors;
- conjugate;
- real and imag extraction;
- abs;
- basic arithmetic;
- complex dtype promotion;
- complex gradient rules;
- conjugate complex backward behavior.

LAPACK-backed complex operations may be added behind the existing optional
linear-algebra feature only after licensing and platform support are recorded.

Float8 support should begin with:

- explicit format selection;
- emulated storage and casts;
- rounding and overflow tests;
- selected elementwise operations;
- selected GEMM or backend-supported kernels;
- explicit backward behavior.

No float8 API may imply a hardware format unless hardware support and reference
semantics are both present.

### 7G: Mixed Precision

Implement mixed precision on the existing CPU tensor foundation.

Required state:

- autocast enabled/disabled;
- desired lower precision;
- operation allow/deny policy;
- loss-scale value;
- overflow flag;
- scale update factor;
- minimum and maximum scale bounds;
- scale update interval;
- FP16/BF16 parameter and gradient policy.

Required behavior:

- autocast selects only documented operations;
- cast policy never changes leaf storage unexpectedly;
- forward casts are correct for dtype-sensitive operations;
- backward restores the gradient dtype required by parameters;
- loss scaling applies only in explicitly enabled regions;
- overflow detection disables unsafe parameter updates;
- FP16/BF16 optimizer updates preserve master weights or document the policy;
- mixed-precision checkpoints preserve policy and scaling state.

An operation with no autocast policy must remain in the current dtype or return
an explicit unsupported error.

---

## 4. Dtype Promotion Rules

Before implementation, add a single promotion table used by:

- elementwise operations;
- matmul and dot;
- reductions;
- casting;
- mixed precision;
- sparse/dense operations;
- quantize/dequantize;
- complex operations.

Initial policy:

- integer and float promotion follow an explicitly documented table;
- float16/bfloat16 combine with float32 according to the policy;
- complex promotes with real dtypes without relying on implicit Rust casts;
- quantized tensors require explicit quantize/dequantize APIs;
- sparse follows value dtype promotion and never promotes indices implicitly;
- unsupported combinations return typed errors.

Promotion tests must include overflow, rank, shape, and dtype output.

---

## 5. Serialization

Sparse and quantized formats require format-specific, versioned metadata.

Sparse serialization must encode:

- layout kind;
- COO/CSR/CSC representation;
- shape;
- index dtype;
- value dtype;
- nnz;
- sorted/coalesced state;
- payload checksums.

Quantized serialization must encode:

- quantization scheme;
- scale/scale-list values;
- zero-point/zero-point-list values;
- quantized dtype;
- quantization axis;
- dequantized dtype;
- device-independent payload metadata.

Mixed-precision state must encode:

- loss-scale value;
- overflow state;
- scale-update policy;
- master-weight policy;
- autocast policy and version.

Malformed metadata must be rejected using resource limits and checksum
validation. Arbitrary Rust objects, Python objects, executable payloads, and
dynamic type replay remain prohibited.

---

## 6. Implementation Slices

### 7.1 Contracts

- add dtype/layout/quantization metadata;
- add promotion and capability tables;
- add sparse/quantized/complex/float8 compatibility entries;
- add explicit unsupported and unavailable paths.

### 7.2 COO and CSR/CSC

- implement COO creation, coalescing, validation, and dense conversion;
- implement CSR/CSC and COO conversion;
- implement selected sparse/dense and sparse matmul operations;
- implement sparse reductions and transpose.

### 7.3 Sparse Autograd

- define sparse gradient behavior;
- attach sparse backward nodes only for supported operations;
- test leaf and non-leaf accumulation;
- document dense/sparse gradient output policy.

### 7.4 Quantization

- add quantized storage and metadata;
- implement quantize/dequantize/fake-quantize;
- add observers and static/dynamic linear quantization;
- implement quantized linear or explicit unsupported status;
- implement or defer quantized convolution.

### 7.5 Complex and Float8

- add complex storage and arithmetic;
- add complex conjugation and gradients;
- add float8 emulation or backend format contracts;
- add reference differential tests.

### 7.6 Mixed Precision

- implement autocast contexts;
- implement loss scaling and overflow detection;
- implement FP16/BF16 optimizer updates;
- integrate mixed-precision checkpoint state.

### 7.7 Validation and Release

- add reference tests;
- add format security tests;
- update compatibility matrix;
- record benchmarks;
- write the Phase 7 milestone and sign-off.

---

## 7. Testing Strategy

### 7.1 Sparse tests

- COO constructor and duplicate/coalescing invariants;
- CSR/CSC pointer and index validation;
- out-of-bounds and overflow rejection;
- sparse/dense shape and dtype compatibility;
- sparse transpose and matmul;
- sparse reductions;
- copy-on-write and view behavior;
- sparse autograd gradients and no-grad behavior;
- randomized differential tests against dense results.

### 7.2 Quantization tests

- scale and zero-point validation;
- signed/unsigned range boundaries;
- per-tensor and per-channel metadata;
- quantize/dequantize round trips;
- fake-quantize edge values;
- observer calibration;
- dynamic and static linear;
- quantized convolution or explicit unsupported status;
- NaN/Inf and overflow behavior;
- quantized serialization round trips and corruption rejection.

### 7.3 Complex tests

- constructor and component extraction;
- conjugate;
- arithmetic identities;
- dtype promotion;
- complex gradients and conjugate backward rules;
- NaN/Inf behavior;
- reference differential tests.

### 7.4 Float8 tests

- format and special-value parsing;
- rounding and overflow;
- selected arithmetic;
- cast round trips;
- selected GEMM if supported;
- reference differential tolerance.

### 7.5 Mixed-precision tests

- autocast policy allow/deny behavior;
- loss scaling and overflow detection;
- FP16/BF16 master-weight update;
- parameter/gradient dtype consistency;
- optimizer state serialization;
- checkpoint scale state resume;
- CPU reference convergence and gradient parity.

---

## 8. Benchmarks

Record stable workloads for:

- COO/CSR/CSC matmul;
- sparse/dense and dense/sparse matmul;
- sparse reductions;
- quantize/dequantize;
- fake quantization;
- quantized linear;
- quantized convolution if supported;
- complex arithmetic;
- float8 casts and selected operations;
- autocast forward/backward;
- mixed-precision optimizer update;
- sparse/quantized serialization.

Benchmark reports must include:

- commit and source revision;
- OS and architecture;
- toolchain;
- CPU and accelerator identity;
- backend and feature flags;
- shape, dtype, nnz, layout, sparse index dtype;
- quantization scheme, scale, zero point, and axis;
- float8 format;
- mixed-precision policy and loss scale;
- median and percentile data;
- reference max absolute and relative error.

---

## 9. Documentation and Compatibility

Update:

- `compatibility/matrix.yaml`;
- tensor, dtype, layout, and serialization documentation;
- sparse format specification;
- quantized storage and format specification;
- complex/float8 support matrix;
- mixed-precision policy documentation;
- benchmark methodology;
- `CHANGELOG.md`;
- `RUSTORCH_PHASE_7_MILESTONE.md`.

The documentation must distinguish:

- experimental versus supported operations;
- CPU versus accelerator support;
- dense versus sparse versus quantized layout behavior;
- sparse gradient policy;
- quantized training and inference support;
- complex and float8 dtype status;
- fallback behavior and errors.

---

## 10. Phase 7 Exit Criteria

Phase 6 is complete only when:

- [ ] the Phase 6 sign-off gate is resolved;
- [ ] sparse layout/dtype contracts are implemented or remain unsupported;
- [ ] COO tensors pass coalesce, conversion, and matmul differential tests;
- [ ] CSR/CSC pass validation and supported operator tests or remain explicit;
- [ ] sparse/dense operations match dense CPU reference tolerances;
- [ ] sparse reductions preserve axis/keepdim behavior;
- [ ] sparse autograd is supported or explicitly non-grad;
- [ ] quantized storage encodes scheme, scale, zero point, axis, dtype, and layout;
- [ ] quantized metadata rejects malformed and out-of-range values;
- [ ] quantize/dequantize/fake-quantize pass reference tests;
- [ ] observers and dynamic/static linear quantization pass supported tests;
- [ ] quantized convolution is implemented or explicitly unsupported;
- [ ] quantized backward behavior is explicit and tested;
- [ ] complex dtypes and arithmetic are implemented or explicitly unsupported;
- [ ] complex gradients preserve conjugation semantics;
- [ ] float8 format and casts are implemented or explicitly unsupported;
- [ ] float8 overflow and rounding behavior is documented;
- [ ] dtype promotion tables cover all implemented dtypes;
- [ ] unsupported dtype/device combinations return typed errors;
- [ ] autocast context and policy are implemented or explicitly unsupported;
- [ ] loss scaling and overflow detection pass tests;
- [ ] FP16/BF16 optimizer updates preserve master/gradient policy;
- [ ] mixed-precision checkpoint state round-trips;
- [ ] sparse/quantized serialization is checksummed and resource-bounded;
- [ ] malformed layouts and metadata are rejected;
- [ ] compatibility matrix identifies every supported and unsupported feature;
- [ ] benchmarks include complete environment and reference metadata;
- [ ] Phase 7 milestone and sign-off are complete.

If a mandatory exit criterion is not met, Phase 7 remains incomplete.

---

## Phase 7 Sign-Off

The sign-off report must contain:

- toolchain and OS details;
- dtype promotion table;
- sparse layout and format summary;
- CSR/CSC index and validation policy;
- sparse autograd behavior;
- quantization schemes and storage metadata;
- observer and quantization calibration results;
- quantized linear/convolution support matrix;
- complex dtype and gradient behavior;
- float8 format and backend support;
- autocast/loss-scaling policy;
- FP16/BF16 optimizer behavior;
- serialization format versions and security tests;
- cross-reference differential test summary;
- benchmark environment and results;
- compatibility matrix diff;
- known limitations;
- unresolved defects;
- approval to proceed to Phase 8.

**Sign-off status:** pending implementation.
