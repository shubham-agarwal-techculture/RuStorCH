# Phase 1 Plan: Tensor Metadata, Storage, Views, and CPU Foundation

## Phase Objective

Implement the first usable vertical slice of RuStorCH:

- a safe public `Tensor` value;
- dense CPU storage;
- dtype and device metadata;
- shape and stride metadata;
- reference-counted copy-on-write storage;
- tensor views and basic transformations;
- a small but correct CPU kernel layer;
- dispatch and validation contracts;
- differential tests against pinned PyTorch;
- benchmark and memory-safety infrastructure.

This phase does not implement autograd, neural-network modules, GPU kernels,
distributed execution, serialization, or sparse/quantized tensors.

The end state should be a CPU tensor library that can:

1. construct scalars and dense tensors;
2. inspect shape, stride, dtype, device, and memory layout;
3. create views and copies;
4. reshape and permute tensors;
5. compare tensor values;
6. perform basic casting and CPU copy operations;
7. execute a validated elementwise and reduction kernel subset;
8. demonstrate copy-on-write and view aliasing correctly;
9. match pinned PyTorch for a documented test matrix.

## Phase Inputs

- [PYTORCH_RUST_SYSTEM_PROMPT.md](./PYTORCH_RUST_SYSTEM_PROMPT.md)
- [RUSTORCH_PHASED_PLAN.md](./RUSTORCH_PHASED_PLAN.md)
- [RUSTORCH_PHASE_0_PLAN.md](./RUSTORCH_PHASE_0_PLAN.md)
- [RUSTORCH_PHASE_0_MILESTONE.md](./RUSTORCH_PHASE_0_MILESTONE.md)

Phase 1 starts only after the Phase 0 workspace, CI, and reference environment
are considered complete.

---

## 1.1 Phase Scope

### 1.1.1 Required implementation

Implement the following in `rustorch-core`, `rustorch-tensor`, and
`rustorch-cpu`:

- dtype enumeration and metadata;
- scalar representation;
- shape and stride types;
- layout and device types;
- storage handles and allocators;
- dense CPU tensor values;
- copy-on-write storage;
- tensor views;
- basic slicing and transformation;
- dtype casting;
- CPU fallback kernels;
- dispatch and operator registry;
- tensor constructors and options;
- shape and index validation;
- memory diagnostics;
- unit, property, and PyTorch differential tests;
- benchmark fixtures for tensor operations.

### 1.1.2 Deferred to later phases

Do not implement in Phase 1 unless a Phase 1 invariant requires a stub:

- requires-grad and autograd nodes;
- reverse-mode or forward-mode AD;
- neural-network modules;
- optimizers;
- data loaders;
- CUDA and MPS execution;
- sparse tensors;
- quantized tensors;
- complex kernels;
- float8 kernels;
- ONNX or state-dict serialization;
- distributed collectives;
- graph compilation;
- advanced linear algebra.

These areas may have unsupported status in the compatibility matrix.

---

## 1.2 Crate Responsibilities

### 1.2.1 `rustorch-core`

Own implementation-neutral metadata and contracts:

- `DType`;
- `Scalar`;
- `Shape`;
- `Strides`;
- `Layout`;
- `Device`;
- `TensorOptions`;
- storage and allocation traits;
- dispatch keys;
- error codes;
- promotion rules;
- memory statistics;
- backend capability types.

Core must not contain CPU-specific memory allocation or kernel implementations.

### 1.2.2 `rustorch-tensor`

Own the public dense tensor type and view operations:

- `Tensor`;
- tensor metadata access;
- constructors;
- view and copy operations;
- casting and device conversion;
- public operator entry points;
- tensor comparison and formatting;
- dispatch calls.

The public API must reject invalid operations with `rustorch_core::Result`
rather than using panics or silent coercion.

### 1.2.3 `rustorch-cpu`

Own CPU storage and kernels:

- CPU allocator;
- CPU storage allocation;
- contiguous iteration;
- broadcasting iteration;
- basic elementwise kernels;
- basic reduction kernels;
- copy and cast kernels;
- CPU synchronization.

Unsafe code must be isolated here or in a small storage boundary crate.

### 1.2.4 Umbrella and CLI

Expose only supported Phase 1 APIs through `rustorch`.

Add CLI commands where practical:

- tensor shape inspection;
- tensor value rendering;
- CPU differential smoke test;
- placeholder benchmark listing.

Do not expose unsupported API methods as functional stubs.

---

## 1.3 Dtype System

### 1.3.1 Supported Phase 1 dtypes

Start with the minimum useful CPU set:

- `bool`;
- `int8`;
- `uint8`;
- `int16`;
- `uint16`;
- `int32`;
- `uint32`;
- `int64`;
- `uint64`;
- `float16`;
- `bfloat16`;
- `float32`;
- `float64`.

Complex64 and complex128 may have metadata-only support but must not claim
functional kernels.

Quantized dtypes may have metadata or explicit unsupported status. They must
not claim operation support.

### 1.3.2 Dtype metadata

Each dtype must expose:

- stable name;
- Rust representation or external storage size;
- byte size;
- alignment;
- floating-point classification;
- integer classification;
- complex classification;
- quantized classification;
- promotion behavior.

Use explicit enums rather than interpreting arbitrary bit patterns.

### 1.3.3 Scalar representation

Implement a `Scalar` enum or equivalent for:

- boolean;
- signed integers;
- unsigned integers;
- float16/bfloat16;
- float32;
- float64.

Scalar conversion must define:

- in-range conversion;
- out-of-range rejection;
- float-to-integer rounding policy;
- NaN and infinity conversion policy;
- dtype-preserving conversion;
- explicit cast behavior.

### 1.3.4 Promotion matrix

Create and test a documented promotion table for the supported dtypes.

The initial policy should be:

- bool promotes according to the documented tensor scalar rule;
- integer/float promotion is explicit;
- float16/bfloat16 with float32 follows the documented rule;
- float32 and float64 preserve or promote float64 appropriately;
- integer signedness does not silently wrap;
- `DType` mismatch requires an explicit cast unless the operation documents
  promotion.

Store promotion data in code, tests, and the compatibility matrix.

### 1.3.5 Casting

Implement `to(dtype)` and `cast(dtype)` with:

- in-place and out-of-place variants;
- overflow checks for integer casts;
- NaN/infinity handling for float-to-integer casts;
- float rounding behavior;
- CPU cross-dtype copy;
- PyTorch differential tests for edge values.

---

## 1.4 Shape and Layout

### 1.4.1 Shape type

Implement a shape type with:

- dimension count;
- dimensions as `usize`;
- scalar shape;
- zero-sized dimensions;
- zero dimensions with rank greater than zero;
- checked indexing;
- checked element-count multiplication;
- `is_empty`;
- `numel`;
- display and debug representation.

The shape type must reject:

- element count overflow;
- byte allocation overflow;
- dimensions that exceed platform addressability;
- inconsistent reshape metadata.

### 1.4.2 Stride type

Implement stride metadata with:

- one stride per dimension;
- signed or represented `isize` strides;
- scalar stride rules;
- contiguous stride calculation;
- zero-size dimension behavior;
- storage-offset-aware logic;
- negative or unusual PyTorch-style stride behavior through views.

The initial implementation should support positive strides. Negative strides
may be deferred and marked unsupported.

### 1.4.3 Layout

Define layout as:

- strided/dense;
- potentially reserved sparse layouts;
- potentially reserved quantized layouts.

Phase 1 must implement dense strided tensors only.

### 1.4.4 Contiguity

Implement accurate:

- contiguous detection;
- channel-last or unusual layout detection if applicable;
- empty-tensor contiguity;
- scalar contiguity;
- singleton-dimension stride equivalence;
- reshape contiguity requirements;
- `contiguous()` copy behavior;
- `is_contiguous()` behavior.

Use tests rather than inferring contiguity solely from rank.

### 1.4.5 Broadcast shape resolution

Implement a broadcast engine for Phase 1 operations:

- rank expansion;
- singleton dimensions;
- zero-size dimensions;
- incompatible shape rejection;
- deterministic output shape;
- no mutation of input shapes.

The first implementation may support elementwise binary operations and views.

---

## 1.5 Storage

### 1.5.1 Storage representation

Implement reference-counted dense storage:

- allocation size;
- dtype-independent byte storage or dtype-tagged storage;
- CPU device identity;
- alignment;
- data pointer managed behind a safe API;
- immutable and mutable access boundaries;
- reference count;
- weak storage handle if practical;
- storage offset in tensor metadata.

Use `Arc` or an equivalent Rust-owned storage abstraction for safe ownership.

### 1.5.2 Copy-on-write

Implement copy-on-write semantics:

- cloning a tensor increments shared storage ownership;
- view creation shares storage with an offset;
- mutating a tensor with multiple owners allocates an independent copy;
- a tensor with one owner may mutate storage in place;
- storage remains valid for all live views;
- mutation of one tensor never unexpectedly changes an unrelated tensor.

Views that share storage must preserve aliasing behavior explicitly.

### 1.5.3 CPU allocator

Create an allocator trait with:

- allocation;
- alignment;
- deallocation;
- cache policy;
- byte count;
- peak allocation count;
- current allocation count;
- allocation failure.

The initial implementation may use Rust heap allocation. It must still expose
allocation statistics and allocation-size checks.

Do not add a production cache until lifetime and fragmentation behavior are
tested.

### 1.5.4 Memory pool

Add a minimal optional memory pool only after:

- pointer lifetime invariants are tested;
- allocation/deallocation accounting is correct;
- stale-pointer reuse is handled;
- device synchronization is explicit.

The default Phase 1 allocator may allocate directly.

### 1.5.5 Aligned storage

Use alignment suitable for dtype and SIMD requirements:

- at least standard Rust type alignment;
- larger alignment when requested by CPU backend;
- allocation size in bytes;
- no integer overflow;
- no uninitialized public reads.

---

## 1.6 Tensor Value and Options

### 1.6.1 Public `Tensor`

Implement a public tensor type containing:

- storage handle;
- shape;
- strides;
- storage offset;
- dtype;
- device;
- layout;
- view information;
- no autograd data.

Do not put requires-grad state on `Tensor` until Phase 3.

### 1.6.2 `TensorOptions`

Implement options for:

- dtype;
- layout;
- device;
- memory format;
- pinned-memory request;
- initialization policy.

The CPU-only implementation should reject unavailable devices.

### 1.6.3 Constructors

Implement:

- scalar tensor constructor;
- slice constructor;
- array constructor;
- nested fixed-array constructor;
- `zeros`;
- `ones`;
- `full`;
- `empty`;
- `arange`;
- `linspace`;
- `eye`;
- tensor from buffer;
- tensor clone;
- tensor copy.

`empty` must not expose uninitialized values to safe public APIs. If
uninitialized allocation is retained internally, provide a documented boundary
and prohibit reads before initialization.

### 1.6.4 Metadata access

Expose:

- `dtype`;
- `device`;
- `shape`;
- `strides`;
- `storage_offset`;
- `layout`;
- `ndim`;
- `numel`;
- `element_size`;
- `nbytes`;
- `is_contiguous`;
- `is_sparse`;
- `is_quantized`;
- `requires_grad` may return false or remain absent.

---

## 1.7 Views and Mutations

### 1.7.1 Required view operations

Implement:

- `reshape`;
- `view`;
- `flatten`;
- `squeeze`;
- `unsqueeze`;
- `transpose`;
- `permute`;
- `narrow`;
- `slice`;
- `select`;
- `split`;
- `chunk`;
- `contiguous`;
- `to_contiguous`.

### 1.7.2 View semantics

Every view must preserve:

- storage identity;
- storage offset;
- shape;
- strides;
- dtype;
- layout;
- device;
- copy-on-write behavior.

Views must not copy by default.

### 1.7.3 Slice semantics

Validate:

- dimension range;
- start and end values;
- positive step;
- negative step if supported;
- overflow;
- storage offset;
- resulting shape and strides.

Initial Phase 1 may support slices only for positive steps and mark negative
steps unsupported.

### 1.7.4 Mutation

Implement:

- scalar assignment;
- slice assignment;
- fill;
- copy;
- copy-on-write mutation;
- in-place casts only if explicitly valid.

Reject in-place operations that change dtype or shape.

---

## 1.8 CPU Kernels

### 1.8.1 Kernel registry

Implement a shared kernel registry with:

- operator name;
- dispatch key;
- layout/dtype/device key;
- backend priority;
- kernel availability;
- in-place and out-of-place handlers;
- fallback policy;
- unsupported-operation result.

The registry must not silently fall back across dtype or device.

### 1.8.2 Validation layer

Before a kernel:

- validate rank;
- validate shape;
- validate dtype;
- validate layout;
- validate device;
- validate contiguous or strided support;
- validate index and stride bounds;
- validate output storage size;
- reject integer overflow.

### 1.8.3 CPU copy and cast

Implement:

- tensor clone;
- storage copy;
- cross-dtype cast;
- cross-layout conversion;
- device copy for CPU-to-CPU;
- `contiguous` copy;
- `copy_`.

### 1.8.4 Basic elementwise kernels

Implement at least:

- `add`;
- `sub`;
- `mul`;
- `div`;
- `neg`;
- `clamp`;
- `equal`;
- `not_equal`;
- `less`;
- `less_equal`;
- `greater`;
- `greater_equal`;
- logical `and`, `or`, `not`;
- scalar-tensor variants.

The first kernel set may be float32/float64/int32/int64/boolean only. The
compatibility matrix must state exact support.

### 1.8.5 Broadcasting

Implement:

- output shape resolution;
- broadcast iterators;
- contiguous and strided fast paths;
- scalar broadcasting;
- zero-size broadcasting;
- optional threading for larger tensors.

Do not implement broadcasting by copying to a dense expanded buffer unless
the operation documents that behavior.

### 1.8.6 Basic reductions

Implement at least:

- `sum`;
- `mean`;
- `min`;
- `max`;
- `argmin`;
- `argmax`;
- `numel`-based checks.

Support:

- optional dimension;
- optional `keepdim`;
- dtype promotion;
- scalar and rank-one results;
- empty-dimension behavior;
- NaN policy.

### 1.8.7 Iteration

Implement:

- contiguous index iteration;
- strided index iteration;
- broadcast iterator;
- output allocation;
- bounds checks;
- overflow-safe offsets.

Parallel iteration may be deferred until the kernel benchmark indicates need.

---

## 1.9 Dispatch

### 1.9.1 Dispatch key

Create a dispatch key containing:

- backend/device;
- layout;
- dtype;
- sparse/dense flag;
- quantized flag;
- autograd mode where applicable.

Phase 1 should leave autograd mode as `disabled` or absent.

### 1.9.2 Registration API

Define registration for:

- operator name;
- device;
- dtype;
- layout;
- in-place/out-of-place variant.

The API must expose which combinations are supported.

### 1.9.3 Fallback rules

No cross-dtype fallback is permitted unless a kernel is explicitly registered
for promotion.

No CPU fallback is permitted for CUDA or MPS without an explicit `.to("cpu")`
operation.

Unsupported operations must return `UnsupportedOperator` or
`UnsupportedDtype`, as appropriate.

### 1.9.4 Autograd dispatch

Reserve autograd dispatch but do not implement it in Phase 1. All tensors
must report no grad or leave `requires_grad` outside the public API.

---

## 1.10 Memory Safety

### 1.10.1 Safe Rust boundary

Safe public APIs must guarantee:

- no uninitialized reads;
- no out-of-bounds access;
- no dangling storage references;
- no data races;
- no invalid alias/mutation behavior;
- no integer-overflow allocation.

### 1.10.2 Unsafe storage boundary

Centralize unsafe code in:

- allocation;
- storage dereference;
- slice and view offset calculation;
- SIMD or CPU kernel pointers;
- copy/cast loops.

Every unsafe block must include:

- pointer validity invariant;
- allocation size invariant;
- initialization invariant;
- aliasing invariant;
- lifetime invariant;
- thread-safety invariant;
- bounds invariant.

### 1.10.3 Copy-on-write synchronization

Define whether storage sharing is thread-safe:

- immutable storage handles are `Send`/`Sync`;
- mutable access is checked before kernel launch;
- Arc/atomic counters handle ownership;
- a mutation lock or exclusive API prevents conflicting writes;
- concurrent read/write behavior is documented and tested.

### 1.10.4 Validation tools

Add:

- Miri CI for supported safe storage and view code.
- sanitizer configuration for CPU kernels.
- allocator stress tests.
- shape overflow property tests.
- view alias tests.
- repeated clone/drop tests.

Do not claim memory safety without testing and an unsafe-code inventory.

---

## 1.11 Differential Testing

### 1.11.1 Pinned environment

Use the existing `.venv` reference environment with pinned:

- Python 3.12;
- PyTorch 2.8.0;
- NumPy 2.1.3;
- ONNX 1.18.0.

The reference environment must emit machine-readable JSON or a stable test
fixture.

### 1.11.2 Required test categories

Add differential tests for:

- scalar and vector construction;
- zeros, ones, full, and empty metadata;
- reshape and view operations;
- transpose and permutation;
- slicing and narrow;
- split and chunk;
- contiguity;
- clone and copy;
- cast behavior;
- elementwise operations;
- broadcasting;
- reductions;
- argmin/argmax;
- dtype and shape errors;
- empty and scalar tensors;
- storage offsets.

### 1.11.3 Test artifacts

For each differential failure, record:

- operation;
- input shapes;
- input dtypes;
- strides;
- storage offsets;
- output shape;
- output dtype;
- output stride;
- expected values;
- actual values;
- tolerance;
- PyTorch version;
- Rust commit.

### 1.11.4 Tolerance policy

Define:

- exact comparison for booleans and integers;
- strict float32/float64 tolerances;
- float16/bfloat16 tolerance if supported;
- cast-specific tolerance;
- NaN and infinity exact semantic checks;
- vendor-independent reduction tolerance.

---

## 1.12 Property Testing

Use property-based tests for:

- shape element count;
- stride consistency;
- reshape equivalence;
- permutation equivalence;
- broadcast shape validity;
- slice shape validity;
- storage offset bounds;
- clone independence;
- copy-on-write behavior;
- cast round trips;
- contiguity detection;
- scalar and rank-zero behavior;
- integer overflow rejection;
- allocation overflow rejection.

Properties must generate valid and deliberately invalid inputs.

---

## 1.13 Benchmarks

### 1.13.1 Required benchmark workloads

Add benchmark cases for:

- tensor construction;
- scalar construction;
- clone;
- reshape;
- transpose;
- permute;
- slice and narrow;
- contiguous conversion;
- copy;
- cast;
- elementwise add;
- elementwise multiply;
- broadcasting;
- sum;
- mean;
- argmin/argmax;
- storage allocation;
- small and large tensor memory.

### 1.13.2 Benchmark report fields

Every benchmark must report:

- commit hash;
- RuStorCH version;
- Rust and LLVM versions;
- OS and architecture;
- CPU model and core count;
- memory and NUMA data;
- dtype;
- shape;
- strides;
- layout;
- workload;
- warmups;
- iteration count;
- median;
- mean;
- standard deviation;
- percentiles;
- throughput;
- peak memory;
- PyTorch baseline.

No benchmark result may be reported without output validation.

### 1.13.3 Benchmark baselines

The first phase should establish baselines only. It must not claim speedup
against PyTorch unless:

- hardware is identical;
- PyTorch is pinned;
- workloads are equivalent;
- warmups are documented;
- outputs are validated;
- repeated runs show acceptable variance.

---

## 1.14 Public API Targets

The following API shape is a target, not a strict implementation requirement:

```rust
use rustorch::{tensor, DType, Device, Tensor, TensorOptions};

let x = tensor![1.0, 2.0, 3.0].to(DType::Float32)?;
assert_eq!(x.shape().dims(), &[3]);
assert_eq!(x.dtype(), DType::Float32);
assert_eq!(x.device(), Device::Cpu);

let y = x.reshape(&[3, 1])?;
let z = y.clone();
assert_eq!(z.shape().dims(), &[3, 1]);
```

The macro, constructor, and options API may differ if the implementation
remains idiomatic Rust and documents the mapping.

Required public behavior includes:

- shape and dtype methods;
- checked operations returning `Result`;
- explicit cast and copy;
- explicit device selection;
- display and debug formatting;
- equality;
- indexing only where safe and complete.

---

## 1.15 Compatibility Matrix Updates

At Phase 1 completion, update `compatibility/matrix.yaml` for:

- tensor status;
- CPU status;
- each supported dtype;
- each constructor;
- each view operation;
- each elementwise operation;
- each reduction;
- cast behavior;
- broadcast behavior;
- copy-on-write behavior;
- unsupported layout and device combinations.

Do not mark any operation as supported without:

- unit tests;
- differential tests;
- documentation;
- known edge-case coverage.

The matrix must distinguish:

- `unstable`;
- `experimental`;
- `supported`;
- `deprecated`;
- `unsupported`.

---

## 1.16 Documentation

Create or update:

- tensor API rustdoc;
- dtype reference;
- shape and stride guide;
- copy-on-write guide;
- CPU backend guide;
- memory safety guide;
- unsupported tensor feature list;
- PyTorch migration notes for the Phase 1 subset;
- benchmark methodology;
- compatibility matrix.

Every public operation must document:

- supported dtype;
- supported layout;
- device;
- shape rules;
- broadcasting behavior;
- mutation behavior;
- out-of-place/in-place behavior;
- overflow behavior;
- errors;
- gradient status.

---

## 1.17 Implementation Sequence

### Slice 1.1: Metadata and dtype foundation

- `DType`;
- scalar types;
- shape;
- strides;
- layout;
- device;
- `TensorOptions`;
- promotion and cast metadata.

### Slice 1.2: CPU storage

- allocator trait;
- CPU storage;
- allocation metadata;
- reference counting;
- copy-on-write;
- memory accounting.

### Slice 1.3: Tensor and constructors

- `Tensor`;
- scalar and slice constructors;
- zeros/ones/full/arange;
- metadata access;
- display and equality.

### Slice 1.4: Views

- reshape;
- squeeze/unsqueeze;
- transpose/permute;
- slice/narrow;
- split/chunk;
- contiguous conversion.

### Slice 1.5: Dispatch

- kernel registry;
- dispatch keys;
- validation;
- unsupported-operation errors;
- CPU kernel registration.

### Slice 1.6: Basic kernels

- copy and cast;
- elementwise add/sub/mul/div;
- comparisons;
- fill;
- sum/mean;
- min/max.

### Slice 1.7: Verification

- property tests;
- PyTorch differential tests;
- Miri or memory-safety audit;
- benchmark baseline;
- compatibility update;
- milestone report.

---

## 1.18 Milestone Acceptance Tests

### Test category 1: Tensor metadata

- scalar tensor rank is zero;
- empty tensor shape and strides are valid;
- element count and byte count never overflow;
- dtype and device metadata are consistent;
- contiguous detection agrees with PyTorch fixtures.

### Test category 2: Storage

- clone shares storage;
- unrelated clone mutation is copy-on-write;
- views remain valid after source drop;
- storage offset survives slicing;
- copy is independent;
- invalid offset is rejected.

### Test category 3: Views

- reshape round trip preserves values;
- transpose and permute preserve values;
- squeeze and unsqueeze preserve rank and shape;
- slice shape and offset match fixtures;
- contiguous conversion preserves values.

### Test category 4: Kernels

- elementwise operations match pinned PyTorch;
- scalar broadcasting matches;
- tensor-tensor broadcasting matches;
- empty tensors return specified behavior;
- cast edge values match or reject explicitly;
- reductions match dtype and keepdim rules.

### Test category 5: Safety

- no public out-of-bounds access;
- no uninitialized public value;
- no allocation overflow;
- no invalid storage offset;
- no data-race in immutable/view operations;
- unsafe blocks pass focused tests.

---

## 1.19 CI Gates

Before merging the Phase 1 milestone:

- `cargo fmt --all -- --check`;
- `cargo test --workspace --all-features --no-fail-fast`;
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`;
- `cargo doc --workspace --no-deps`;
- `cargo-deny check`;
- compatibility matrix validation;
- reference differential smoke tests;
- property test suite;
- allocator stress tests;
- Miri target where applicable;
- sanitizer target for unsafe CPU storage or kernels.

All-feature CI should not enable hardware SDK features on unsupported hosts.
CUDA and MPS remain separate platform gates.

---

## 1.20 Benchmark Exit Conditions

A valid Phase 1 benchmark report must include:

- at least 10 tensor/storage workloads;
- small, medium, and large shapes;
- warmup and repeated-run data;
- mean and median;
- percentiles;
- PyTorch comparison;
- memory data;
- environment metadata;
- output validation.

If a baseline cannot be collected, the benchmark remains an infrastructure
placeholder and must not receive a passing performance status.

---

## 1.21 Phase 1 Exit Criteria

Phase 1 is complete only when:

- [ ] CPU storage and Tensor metadata are implemented.
- [ ] The public API enforces dtype, layout, shape, and device validity.
- [ ] Scalar, bool, integer, float16/bfloat16, float32, and float64 metadata
      exist; functional support is explicitly mapped.
- [ ] Copy-on-write behavior is verified.
- [ ] View storage, offsets, shapes, and strides are verified.
- [ ] Reshape, transpose, permute, slice, narrow, split, chunk, squeeze,
      unsqueeze, and contiguous conversion work.
- [ ] Basic CPU copy and cast kernels work.
- [ ] Basic broadcasting and elementwise operations work.
- [ ] Sum, mean, min, max, argmin, and argmax have documented support.
- [ ] Dispatch validates layout, dtype, and device before kernel execution.
- [ ] Unsupported operations return explicit errors.
- [ ] No public tensor API silently coerces dtype or device.
- [ ] Pinned PyTorch differential tests pass for the supported subset.
- [ ] Property tests cover shape, stride, broadcast, view, and overflow behavior.
- [ ] Unsafe storage code has an invariant inventory and focused tests.
- [ ] Memory safety and Miri policy are documented.
- [ ] Benchmarks emit machine-readable placeholder or real reports.
- [ ] Compatibility matrix reflects only implemented behavior.
- [ ] Rustdoc and examples compile for the supported API.
- [ ] Phase 1 milestone report and sign-off are complete.

No feature marked in the matrix may rely on an untested smoke test alone.

## Phase 1 Sign-Off

The sign-off report must contain:

- toolchain and OS details;
- completed crate inventory;
- implemented dtype matrix;
- implemented operation matrix;
- differential test summary;
- property test summary;
- unsafe-code inventory;
- Miri/sanitizer status;
- benchmark environment and workload results;
- compatibility matrix diff;
- known limitations;
- unresolved defects;
- approval to proceed to Phase 2.

If a mandatory exit criterion is not met, Phase 1 remains incomplete and
Phase 2 work must not begin.
