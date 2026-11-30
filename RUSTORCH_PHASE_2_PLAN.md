# Phase 2 Plan: Core CPU Operators and Linear Algebra

## Phase Objective

Turn the experimental Phase 1 tensor foundation into a complete CPU compute
substrate suitable for core tensor programming, differential testing,
benchmarking, and the first phase of autograd integration.

Phase 2 must deliver:

- a consistent operator API;
- strong dtype promotion;
- arbitrary-dimension broadcasting;
- in-place and out-of-place operators;
- dimensional reductions;
- indexing and tensor assembly;
- sorting and selection;
- deterministic random number generators;
- matrix multiplication and basic linear algebra;
- stable numerical kernels;
- copy-on-write and view-alias correctness;
- a Rust/Python differential harness;
- property tests and benchmarks;
- an explicit compatibility matrix for every implementation.

Phase 2 does not implement autograd, neural-network modules, GPU kernels,
data loaders, distributed execution, compiler capture, sparse tensors, or
quantization.

## Phase Inputs

- [RUSTORCH_PHASE_1_MILESTONE.md](./RUSTORCH_PHASE_1_MILESTONE.md)
- [RUSTORCH_PHASE_1_PLAN.md](./RUSTORCH_PHASE_1_PLAN.md)
- [RUSTORCH_PHASED_PLAN.md](./RUSTORCH_PHASED_PLAN.md)
- [PYTORCH_RUST_SYSTEM_PROMPT.md](./PYTORCH_RUST_SYSTEM_PROMPT.md)

Before implementation begins, review and resolve:

- whether narrow and slice views share live storage;
- copy-on-write behavior for mutation;
- output dtype promotion for integer, float16, bfloat16, float32, and float64;
- the supported float16 and bfloat16 operations;
- the exact PyTorch reference version;
- whether BLAS/LAPACK is a required Phase 2 dependency.

The implementation must state unsupported behavior explicitly.

---

## 1. Scope and Exit State

### 1.1 Required outcomes

At the end of Phase 2, RuStorCH should support a documented CPU subset:

- scalar and tensor elementwise operations;
- tensor-tensor and tensor-scalar broadcasting;
- dimensions and `keepdim`;
- reductions over one or many dimensions;
- stable logsumexp and variance;
- cat, stack, where, gather, scatter, and basic indexing;
- sorting, topk, argmin, and argmax;
- deterministic uniform and normal generators;
- matrix-vector and matrix-matrix multiplication;
- batched matrix multiplication;
- dot and outer products;
- trace and transpose-matrix operations;
- basic BLAS-backed linear algebra;
- float32 and float64 numerical parity within documented tolerances;
- integer and boolean operations for their supported subset;
- machine-readable differential tests;
- machine-readable benchmark reports.

### 1.2 Explicitly deferred outcomes

Do not claim support for:

- CUDA or MPS kernels;
- autograd;
- sparse or quantized tensors;
- complex arithmetic;
- float8 arithmetic;
- FFT;
- convolution;
- RNN or transformer operations;
- ONNX execution;
- graph compilation;
- distributed collectives;
- SafeTensors serialization;
- advanced decompositions unless explicitly added behind an exit gate.

## 2. Architectural Work

### 2.1 Move storage and dtype logic behind stable boundaries

Separate concerns:

- `rustorch-core`: shape, dtype, layout, device, dispatch, and errors;
- `rustorch-tensor`: public tensor metadata and operation wrappers;
- `rustorch-cpu`: storage access and kernels;
- `rustorch-profiling`: benchmarks and reports.

Avoid backend implementations depending on the umbrella crate.

### 2.2 Kernel registry

Create or complete an internal registry for:

- operator name;
- dtype;
- layout;
- device;
- input/output count;
- in-place and out-of-place variants;
- shape validation;
- backend priority;
- fallback status.

Every dispatch entry must return an explicit result:

- implemented;
- dtype unsupported;
- shape unsupported;
- layout unsupported;
- device unsupported;
- backend unavailable.

Do not dispatch to another dtype silently.

### 2.3 Dispatch keys

Represent a dispatch key as:

- `Device`;
- `Layout`;
- `DType`;
- dense/sparse layout;
- autograd mode;
- backend.

Autograd mode remains disabled or absent in Phase 2.

### 2.4 CPU iteration

Implement reusable CPU iterators:

- contiguous forward iteration;
- strided forward iteration;
- broadcast iteration;
- output-coordinate to input-coordinate mapping;
- empty and scalar tensors;
- dimensional reduction iteration;
- batched matrix index iteration.

Use checked arithmetic for every linear index conversion.

---

## 3. Dtype and Promotion Contract

### 3.1 Complete dtype metadata

For every Phase 2 dtype:

- byte size;
- alignment;
- signedness;
- floating-point category;
- exact `Scalar` conversion;
- cast behavior;
- promotion behavior;
- PyTorch compatibility status.

### 3.2 Promotion matrix

Create a tested promotion matrix.

For tensor-tensor operations:

- bool + bool may produce bool or reject, based on the exact documented
  PyTorch-compatible operation;
- integer + integer follows signed/unsigned promotion;
- integer + floating-point promotes according to the operation policy;
- float16 and bfloat16 promotion must be explicit;
- float32 + float64 produces float64;
- uint64 must not silently wrap into signed types;
- complex is unsupported unless separately implemented.

For scalar-tensor operations:

- preserve tensor dtype unless documented promotion requires otherwise;
- reject out-of-range integer scalars;
- reject NaN or infinity for integer casts;
- reject float overflow for narrowing casts;
- preserve bool behavior for logical and comparison operations.

### 3.3 Promotion tests

Test a matrix of at least:

- bool;
- int8;
- uint8;
- int16;
- uint16;
- int32;
- uint32;
- int64;
- uint64;
- float16;
- bfloat16;
- float32;
- float64.

Each test must document both the return dtype and whether the operation was
out-of-place or in-place.

---

## 4. Storage, Views, and Mutation

### 4.1 Resolve view semantics

Phase 2 must define one of these models and use it consistently:

**Preferred:** live view aliasing:

- view and source share storage;
- mutation of a view mutates the source;
- mutation of the source mutates the view;
- copy-on-write protects independent clones;
- overlapping views are tracked safely.

**Alternative:** copy-on-write view mutation:

- mutate a view copies only that view;
- source remains unchanged;
- behavior is explicitly incompatible with PyTorch.

The preferred model is live storage sharing.

### 4.2 Copy-on-write invariants

For every tensor:

- Arc storage must remain valid for the tensor lifetime;
- offset must remain in bounds;
- view shape must remain in storage bounds;
- mutation must acquire exclusive storage access;
- independent clone mutation must not affect source;
- mutation must not invalidate unrelated views;
- slice and transposed-view mutation must use correct physical offsets.

### 4.3 In-place operation policy

Implement safe in-place operations with:

- matching dtype or explicit cast policy;
- matching or broadcast shape validation;
- output shape equal to the receiver shape;
- overlap detection for source/view alias;
- no shape or dtype change;
- copy-on-write where storage is shared;
- explicit rejection for unsupported alias patterns.

### 4.4 Initial in-place operations

Priority:

- `fill_`;
- `copy_`;
- `add_`;
- `sub_`;
- `mul_`;
- `div_`;
- `clamp_`;
- scalar variants.

Do not implement in-place non-contiguous kernels until strided alias tests exist.

---

## 5. Broadcast Engine

### 5.1 Broadcasting contract

Implement a single broadcast engine used by every tensor-tensor operation.

It must resolve:

- scalar shapes;
- rank expansion;
- singleton dimensions;
- zero-sized dimensions;
- non-contiguous input strides;
- output shape;
- output contiguity;
- dtype.

### 5.2 Broadcast rules

For aligned dimensions from the right:

- equal dimensions match;
- one may expand;
- incompatible dimensions return `InvalidShape`;
- zero dimensions follow explicit rules;
- scalar tensors use rank zero.

### 5.3 Iteration strategy

Implement:

1. contiguous fast paths;
2. strided single-input fast paths;
3. general broadcast iterator;
4. scalar expansion;
5. in-place broadcasting.

Avoid materializing broadcasted views into expanded storage.

### 5.4 Property tests

Test:

- ranks 0 through 8;
- zero dimensions;
- singleton dimensions;
- permuted tensors;
- sliced tensors;
- transposed tensors;
- broadcasted scalar tensors;
- invalid shape combinations;
- integer overflow in dimension arithmetic.

---

## 6. Elementwise Operations

### 6.1 Arithmetic

Implement and test:

- `add`;
- `sub`;
- `mul`;
- `div`;
- `neg`;
- `positive`;
- `pow`;
- `sqrt`;
- `rsqrt`;
- `square`;
- `reciprocal`;
- `abs`;
- `sign`;
- `remainder`;
- `fmod`;
- `clamp`;
- `lerp`;
- `addcmul`;
- `addcdiv`;
- `where`.

### 6.2 Comparison

Implement:

- equal;
- not equal;
- less;
- less equal;
- greater;
- greater equal;
- `is_nan`;
- `is_inf`;
- `is_finite`;
- boolean elementwise conversion.

### 6.3 Logical

Implement:

- logical and;
- logical or;
- logical xor;
- logical not;
- boolean masks.

### 6.4 Exponential and logarithmic

Implement:

- exp;
- exp2;
- log;
- log2;
- log10;
- log1p;
- sigmoid;
- softplus;
- tanh;
- sin;
- cos;
- tan;
- asin;
- acos;
- atan;
- sinh;
- cosh;
- tanh;
- erf;
- erfc.

Numerical implementation must guard domain, overflow, and underflow behavior.

### 6.5 Rounding

Implement:

- floor;
- ceil;
- trunc;
- round;
- frac;
- rint.

Define tie behavior and differential-test against PyTorch.

### 6.6 Fused operations

Add at least:

- multiply-add;
- scalar-fused add/multiply;
- layer-operation patterns where practical.

Do not claim fused kernel performance until benchmarked.

---

## 7. Dimensional Reductions

### 7.1 Reduction API

Implement a common reduction interface supporting:

- `dim`;
- optional `keepdim`;
- dtype;
- output dtype;
- scalar output;
- empty dimensions;
- NaN policy;
- integer dtype promotion.

Define and test `dim = -1` if negative dimensions are publicly exposed.

### 7.2 Basic reductions

Implement:

- sum;
- mean;
- product;
- min;
- max;
- all;
- any;
- argmin;
- argmax.

### 7.3 Statistical reductions

Implement:

- variance;
- standard deviation;
- norm;
- median;
- mode;
- topk;
- kthvalue;
- logsumexp;
- softmax;
- logsoftmax.

### 7.4 Reduction semantics

Test:

- scalar tensor;
- zero-size dimensions;
- singleton dimensions;
- multiple dimensions;
- negative dimensions;
- `keepdim=true`;
- `keepdim=false`;
- dtype promotion;
- NaN and infinity;
- integer and boolean types;
- non-contiguous inputs.

### 7.5 Stable kernels

Implement numerically stable:

- logsumexp;
- softmax;
- logsoftmax;
- variance;
- standard deviation;
- Lp norm;
- mean for large float64 values.

Where practical, use compensated summation or two-pass algorithms.

---

## 8. Indexing and Manipulation

### 8.1 Cat and stack

Implement:

- cat;
- stack;
- split;
- chunk;
- repeat;
- tile;
- expand;
- flatten;
- unflatten;
- pad where practical.

Validate:

- output shape;
- dtype;
- device;
- layout;
- dimension;
- zero-size inputs;
- alias behavior.

### 8.2 Gather and scatter

Implement:

- gather;
- scatter;
- scatter_add;
- index_select;
- masked_select;
- masked_fill.

For scatter operations:

- reject invalid indices;
- reject rank mismatches;
- define duplicate-index behavior;
- document whether out-of-bounds indices wrap;
- test overlapping source and destination storage.

### 8.3 Advanced indexing

Implement a first subset:

- integer index vectors;
- boolean masks;
- single-axis selection;
- vectorized integer indexing;
- `where`;
- mask assignment.

Define which combinations remain unsupported in the compatibility matrix.

### 8.4 Sorting

Implement:

- sort;
- argsort;
- topk;
- kthvalue;
- unique;
- unique_consecutive;
- searchsorted;
- bucketize.

Sorting must define:

- stable/unstable behavior;
- NaN ordering;
- signed and unsigned values;
- negative dimension;
- non-contiguous input;
- output indices dtype.

### 8.5 Cumulative operations

Implement:

- cumsum;
- cumprod;
- cummin;
- cummax.

Support dtype promotion and overflow rules explicitly.

### 8.6 Histograms

Implement a bounded histogram subset:

- histogram;
- bincount;
- histc;

Index overflow and range behavior must be checked.

---

## 9. Random Number Generation

### 9.1 Generator API

Implement:

- CPU default generator;
- independent named generators;
- seed;
- manual_seed;
- initial seed;
- state get/set;
- state save/restore;
- fork or clone where practical.

No global mutable generator may be hidden in a public API. Independent
generator state must be explicit.

### 9.2 Distributions

Implement:

- uniform;
- random integer;
- normal;
- Bernoulli;
- multinomial;
- categorical;
- exponential;
- gamma;
- Poisson where practical.

### 9.3 RNG properties

Test:

- reproducibility;
- repeated seeding;
- state restore;
- shape and dtype;
- boundary values;
- distribution moments;
- thread-independent generators;
- empty tensors;
- non-contiguous output kernels.

### 9.4 Determinism

Document:

- algorithm and seed format;
- signed/unsigned output mapping;
- float32/float64 sampling;
- thread behavior;
- state serialization;
- PyTorch parity only for documented distributions.

---

## 10. Linear Algebra

### 10.1 BLAS dependency decision

Before implementation, decide whether to use:

- a pure-Rust matrix implementation;
- a system BLAS/LAPACK adapter;
- an optional vendor library;
- or a staged combination.

Document licenses and platform requirements.

No hidden PyTorch or NumPy process may provide compute.

### 10.2 Matrix multiplication

Implement:

- 1D dot;
- matrix-vector;
- vector-matrix;
- matrix-matrix;
- batched matrix-matrix;
- transpose flags;
- non-contiguous input fast paths;
- zero-size matrices;
- dtype promotion.

### 10.3 Batched GEMM

Implement batch broadcast for:

- batched-vector;
- batched-matrix;
- matrix-batch;
- broadcast batch dimensions.

Test strides and storage offsets.

### 10.4 Basic linear algebra

Implement or explicitly defer:

- dot;
- outer;
- cross;
- trace;
- diagonal;
- diagonal extraction;
- triangular masks;
- determinant;
- inverse;
- solve;
- Cholesky;
- QR;
- SVD;
- eigenvalues.

The minimum Phase 2 gate is matrix multiplication, dot, outer, and trace.
Advanced operations may be marked experimental or unsupported.

### 10.5 Numerical stability

Test:

- identity and zero matrices;
- random float32/float64 matrices;
- ill-conditioned matrices;
- singular matrices;
- near-singular matrices;
- NaN and infinity;
- batch mismatch;
- matrix shape mismatch;
- non-contiguous inputs;
- float16/bfloat16 promotion.

### 10.6 BLAS interface

Define a backend trait for:

- SGEMM;
- DGEMM;
- optional integer and float16 kernels;
- batched operations;
- stream-free CPU execution;
- allocator ownership;
- clear unsupported dtype errors.

---

## 11. Numerical Reliability

### 11.1 Stable kernels

Implement stable variants for:

- softmax;
- logsoftmax;
- logsumexp;
- variance;
- standard deviation;
- norms;
- exp/log on edge values;
- float16/bfloat16 accumulation.

### 11.2 IEEE semantics

Define behavior for:

- NaN;
- positive infinity;
- negative infinity;
- signed zero;
- subnormal values;
- overflow;
- underflow.

Differential tests must include at least:

- `0 / 0`;
- `inf / inf`;
- `0 * inf`;
- `log(0)`;
- `sqrt(-1)`;
- maximum/minimum float values;
- subnormal values.

### 11.3 Integer overflow

Integer kernels must:

- use checked operations or documented wrapping behavior;
- reject out-of-range casts;
- define product and summation promotion;
- test scalar and tensor overflow;
- avoid debug-only overflow bugs.

---

## 12. Differential Harness

### 12.1 Harness architecture

The harness must:

- invoke pinned Python PyTorch;
- generate or load machine-readable test vectors;
- execute RuStorCH in-process or via a Rust test binary;
- serialize shapes, strides, dtypes, values, and errors;
- compare using operation-specific tolerances;
- emit JSON and HTML or Markdown reports.

### 12.2 Input fixtures

Use fixtures for:

- scalar tensors;
- 1D, 2D, 3D, and 4D tensors;
- slices and transposes;
- contiguous and non-contiguous tensors;
- empty dimensions;
- broadcast-compatible shapes;
- invalid shapes;
- integer, boolean, float32, float64, float16, and bfloat16 values;
- special floating-point values.

### 12.3 Differential result fields

Each result must include:

- operation;
- commit;
- PyTorch version;
- Rust version;
- OS;
- CPU;
- input shape/dtype/stride;
- output shape/dtype/stride;
- expected values;
- actual values;
- error category;
- tolerance;
- pass/fail status.

### 12.4 Comparison policy

Use:

- exact comparison for booleans and integers;
- strict `1e-6` comparison for float32 where applicable;
- stricter float64 comparison;
- dtype-specific float16/bfloat16 tolerances;
- exact NaN, signed-zero, and infinity policies;
- relative and absolute tolerances for exponential and BLAS operations.

No differential test may pass solely because values print similarly.

### 12.5 Required differential operator set

Add fixtures for:

- elementwise arithmetic;
- comparisons;
- reductions;
- gather/scatter;
- sorting;
- RNG;
- matrix multiplication;
- stable softmax/logsoftmax/logsumexp;
- cast and promotion;
- empty and scalar tensors.

---

## 13. Property Tests

### 13.1 Property categories

Add property tests for:

- broadcast shape resolution;
- broadcast result shape and values;
- reshape and view equivalence;
- transpose and permute equivalence;
- cat/split round trips;
- stack/unstack round trips;
- gather/scatter index validity;
- sorting order;
- argsort consistency;
- topk membership;
- cumulative result consistency;
- matrix shape invariants;
- batched GEMM shape invariants;
- dtype promotion symmetry;
- cast round trips;
- RNG seed reproducibility;
- scalar and empty tensor behavior.

### 13.2 Fuzz targets

Add fuzz targets for:

- shape and stride parsing;
- broadcast resolution;
- index validation;
- slice and narrow arguments;
- scatter indices;
- reduction dimensions;
- topk parameters;
- RNG shape and dtype;
- matrix dimensions;
- cast values.

Fuzz targets must reject invalid input explicitly and avoid allocation bombs.

---

## 14. Memory Safety and Alias Testing

### 14.1 Unsafe audit

Every unsafe storage or kernel block must document:

- pointer validity;
- allocation length;
- initialization;
- offset;
- aliasing;
- lifetime;
- thread safety;
- bounds;
- cleanup.

### 14.2 Miri

Run Miri or an equivalent memory-safety mode on:

- views;
- copy-on-write;
- slice/permute/narrow;
- contiguous conversion;
- strided iteration;
- broadcast iteration;
- gather/scatter;
- matrix kernels.

Unsafe CPU kernel code must have a focused inventory.

### 14.3 Sanitizers

Add sanitizer jobs for:

- storage offsets;
- strided kernels;
- scatter/gather;
- integer overflow;
- BLAS/FFI boundaries;
- parser and shape overflows.

---

## 15. Benchmarks

### 15.1 Required workloads

Add benchmarks for:

- elementwise add, mul, div;
- scalar-tensor operations;
- broadcasting;
- sum/mean;
- norm/variance/logsumexp;
- softmax/logsoftmax;
- cat/stack;
- gather/scatter;
- indexing;
- sort/topk;
- RNG;
- matrix-vector;
- matrix-matrix;
- batched GEMM;
- non-contiguous inputs;
- cast.

### 15.2 Required sizes

Use at least:

- scalar;
- 1x;
- 64;
- 1K;
- 1M;
- 16M;
- matrix sizes 32, 128, 512, 1024, and available larger values.

Zero-size and singleton cases must be separate fixtures.

### 15.3 Report fields

Each benchmark must include:

- commit;
- engine version;
- Rust and LLVM versions;
- OS and architecture;
- CPU model;
- core count;
- memory;
- NUMA layout;
- BLAS implementation;
- PyTorch version;
- operation;
- dtype;
- shape;
- strides;
- layout;
- warmup count;
- repeat count;
- mean;
- median;
- standard deviation;
- percentiles;
- throughput;
- peak memory;
- validation status.

No benchmark may report a speedup without identical hardware and pinned
PyTorch.

---

## 16. Implementation Slices

### Slice 2.1: Infrastructure and view correctness

- complete live view alias or document copy semantics;
- correct copy-on-write;
- add broadcast iterator;
- improve dtype promotion;
- add machine-readable differential harness.

### Slice 2.2: Elementwise kernels

- arithmetic;
- comparisons;
- logical operations;
- clamp;
- powers and roots;
- trig/log/exp;
- rounding.

### Slice 2.3: Dimensional reductions

- sum/mean/product;
- min/max/argmin/argmax;
- variance/std/norm;
- median/topk;
- logsumexp/softmax.

### Slice 2.4: Indexing and assembly

- cat/stack;
- gather/scatter;
- index_select;
- masked_select;
- sorting/topk;
- where;
- cumulative operations.

### Slice 2.5: Randomness

- generator state;
- uniform and normal;
- random integer;
- Bernoulli;
- multinomial;
- state save/restore.

### Slice 2.6: Linear algebra

- dot;
- outer;
- matrix-vector;
- matrix-matrix;
- batched GEMM;
- trace;
- optional first advanced decomposition.

### Slice 2.7: Verification

- property tests;
- fuzz targets;
- PyTorch differential tests;
- benchmark suite;
- memory-safety audit;
- compatibility matrix update;
- milestone report.

---

## 17. Acceptance Tests

### 17.1 Broadcasting

- scalar plus matrix;
- matrix plus row;
- rank expansion;
- transposed inputs;
- sliced inputs;
- zero-sized inputs;
- incompatible shapes;
- in-place shape mismatch.

### 17.2 Reductions

- scalar;
- all dimensions;
- one dimension;
- multiple dimensions;
- keepdim;
- empty input;
- NaN;
- float16/bfloat16;
- float32/float64.

### 17.3 Indexing

- gather/scatter bounds;
- boolean mask shape;
- cat dtype mismatch;
- sort NaN order;
- topk repeat values;
- cumulative order;
- duplicate scatter indices.

### 17.4 RNG

- identical seed yields identical output;
- state restore repeats output;
- generator isolation;
- shape/dtype;
- distribution moments within a tolerance.

### 17.5 Linear algebra

- identity multiplication;
- zero matrix;
- rectangular matrix;
- batched broadcasting;
- non-contiguous input;
- transpose input;
- invalid dimension;
- float32/float64 differential parity.

### 17.6 Numerical edge cases

- NaN;
- infinity;
- signed zero;
- subnormals;
- overflow;
- underflow;
- stable logsumexp;
- stable variance;
- integer overflow.

---

## 18. CI Gates

Before merge of any Phase 2 implementation slice:

- `cargo fmt --all -- --check`;
- `cargo test --workspace --all-features --no-fail-fast`;
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`;
- `cargo doc --workspace --no-deps`;
- `cargo-deny check`;
- compatibility matrix validation;
- PyTorch differential tests;
- property tests;
- memory-safety checks;
- benchmark smoke tests.

Hardware feature combinations must remain platform-gated. All-feature CPU test
coverage must not depend on CUDA or MPS SDK availability.

---

## 19. Compatibility Matrix

At the end of Phase 2, update `compatibility/matrix.yaml` with:

- status of each elementwise operation;
- status of each reduction;
- status of each indexing operation;
- status of sorting and topk;
- status of each RNG distribution;
- status of dot and GEMM;
- status of advanced linear algebra;
- supported dtype combinations;
- supported layout combinations;
- supported device combinations;
- gradient status;
- in-place status.

Only mark an operation `supported` when:

- unit tests pass;
- differential tests pass;
- property tests cover shape and dtype;
- edge behavior is documented;
- rustdoc is complete;
- benchmark coverage exists.

Use `experimental` for a tested but limited implementation.

---

## 20. Documentation

Create:

- operator reference;
- dtype promotion guide;
- broadcasting guide;
- reduction semantics guide;
- indexing and scatter guide;
- sorting and NaN semantics guide;
- RNG determinism guide;
- linear algebra guide;
- BLAS integration guide;
- numerical edge-case guide;
- benchmark methodology;
- compatibility matrix.

Every operator must document:

- supported dtypes;
- supported layouts;
- broadcasting behavior;
- dim and keepdim semantics;
- in-place behavior;
- aliasing behavior;
- overflow behavior;
- dtype promotion;
- error classes;
- gradient status;
- PyTorch compatibility limits.

---

## 21. Phase 2 Exit Criteria

Phase 2 is complete only when:

- [ ] Broad elementwise operations pass unit and differential tests.
- [ ] Scalar and tensor broadcasting works on arbitrary supported ranks.
- [ ] Non-contiguous broadcast inputs and views are supported or rejected
      explicitly.
- [ ] A single broadcast engine is used across tensor-tensor operations.
- [ ] Dimensional reductions support dim and keepdim.
- [ ] Sum, mean, product, min, max, argmin, argmax, variance, norm,
      logsumexp, and topk have documented support.
- [ ] Stable softmax and logsoftmax pass edge-value tests.
- [ ] Cat, stack, gather, scatter, index_select, and masked_select work.
- [ ] Sort, argsort, topk, unique, searchsorted, and cumulative operations
      have documented support or remain unsupported.
- [ ] Deterministic CPU generators support seed, save, and restore.
- [ ] Uniform and normal distributions pass reproducibility and moment tests.
- [ ] Dot, outer, matrix-vector, matrix-matrix, and batched GEMM pass
      PyTorch differential tests.
- [ ] Matrices and vectors support non-contiguous inputs or explicit rejection.
- [ ] Integer and floating-point casts and promotions are documented.
- [ ] NaN, infinity, signed-zero, overflow, and underflow behavior is tested.
- [ ] View alias and copy-on-write behavior is correct and tested.
- [ ] Unsafe storage and kernel code passes focused memory-safety checks.
- [ ] A machine-readable Rust/PyTorch differential harness is running.
- [ ] Property and fuzz targets cover shape, broadcasting, indexing, RNG, and GEMM.
- [ ] Benchmark infrastructure emits machine-readable reports.
- [ ] Benchmark baselines are marked real only after environment and variance
      reporting is complete.
- [ ] Compatibility matrix reflects the exact implemented subset.
- [ ] No known core operator silently changes dtype or shape.
- [ ] Phase 2 milestone report and sign-off are complete.

## Phase 2 Sign-Off

The sign-off report must contain:

- toolchain and OS details;
- implemented dtype matrix;
- implemented operator matrix;
- implemented index and RNG matrix;
- implemented linear algebra matrix;
- differential test summary;
- property and fuzz summary;
- view alias and copy-on-write test summary;
- memory-safety findings;
- benchmark environment and results;
- PyTorch version and tolerance policy;
- compatibility matrix diff;
- known limitations;
- unresolved defects;
- approval to proceed to Phase 3.

If any mandatory exit criterion is not met, Phase 2 remains incomplete.
