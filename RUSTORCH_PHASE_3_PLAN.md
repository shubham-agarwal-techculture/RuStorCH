# Phase 3 Plan: Autograd and Higher-Order Differentiation

## Phase Objective

Implement a Rust-native dynamic reverse-mode automatic-differentiation engine
and integrate it with the Phase 2 CPU tensor and operator system.

Phase 3 must deliver:

- tensors that can track gradients;
- a dynamic computation graph;
- leaf and non-leaf tensors;
- reverse-mode graph execution;
- gradient accumulation;
- no-grad and inference-mode scopes;
- retain-graph and retain-gradient behavior;
- saved tensors for backward passes;
- gradient hooks;
- higher-order gradients for a documented subset;
- custom forward/backward operations;
- gradient checking;
- anomaly detection;
- in-place/view mutation safeguards;
- a CPU training proof using linear operations and MSE loss.

Phase 3 does not implement neural-network modules, optimizers, data loaders,
distributed execution, GPU autograd, or graph compilation. It may expose
primitives used later by `rustorch-nn` and `rustorch-optim`.

## Phase Inputs

- [RUSTORCH_PHASE_2_MILESTONE.md](./RUSTORCH_PHASE_2_MILESTONE.md)
- [RUSTORCH_PHASE_2_PLAN.md](./RUSTORCH_PHASE_2_PLAN.md)
- [RUSTORCH_PHASED_PLAN.md](./RUSTORCH_PHASED_PLAN.md)
- [PYTORCH_RUST_SYSTEM_PROMPT.md](./PYTORCH_RUST_SYSTEM_PROMPT.md)

Before implementation begins, Phase 3 must account for the following Phase 1
and Phase 2 constraints:

- the Tensor storage type is currently dense and copy-on-write;
- view mutation does not yet provide PyTorch-style live alias mutation;
- float16 and bfloat16 operations are not fully implemented;
- matrix multiplication supports vector and 2D matrix cases;
- batched matrix multiplication is not implemented;
- machine-readable Rust/PyTorch differential coverage is incomplete;
- advanced indexing and scatter are incomplete.

These constraints must not be silently hidden by autograd. Unsupported
gradient paths must return explicit errors and compatibility entries.

---

## 1. Scope and Exit State

### 1.1 Required outcomes

At the end of Phase 3, RuStorCH should support:

- `requires_grad`;
- `grad`;
- `grad_fn`;
- `is_leaf`;
- `retain_grad`;
- `backward`;
- `grad` for requested inputs;
- no-grad and inference-mode scopes;
- accumulation and set-to-none gradient behavior;
- reverse-mode computation for core CPU operators;
- higher-order gradients for a bounded operation subset;
- custom operations;
- gradient hooks;
- gradient check against finite differences;
- anomaly and alias detection;
- a CPU MSE/linear training loop.

### 1.2 Minimum operator surface

The first implementation should support gradients for:

- scalar and tensor addition;
- subtraction;
- multiplication;
- division;
- negation;
- power;
- square root;
- exp;
- log;
- sin;
- cos;
- tanh;
- clamp;
- reshape and contiguous conversion;
- transpose and permute;
- squeeze and unsqueeze;
- narrow and slice;
- cat and stack;
- split and chunk;
- sum and mean;
- sum_dim and mean_dim;
- dot;
- outer;
- 2D matrix multiplication;
- trace;
- softmax and log-softmax;
- logsumexp;
- elementwise where;
- index selection;
- topk where practical;
- cumulative sum where practical.

The Phase 3 exit matrix must mark unimplemented gradients explicitly.

### 1.3 Explicitly deferred outcomes

Do not claim support for:

- distributed autograd;
- CUDA or MPS autograd;
- sparse gradients;
- forward-mode AD;
- batched Jacobian APIs;
- full JVP/VJP API parity;
- arbitrary higher-order derivatives;
- PyTorch custom-autograd Function parity;
- graph export or compilation;
- TorchScript-style tracing.

Forward-mode AD and sparse gradients may be reserved for later phases.

---

## 2. Tensor and Autograd Integration

### 2.1 Add grad metadata to Tensor

Add a grad-aware Tensor handle or an internal Tensor value containing:

- storage and shape metadata;
- dtype and device;
- layout;
- strides;
- storage offset;
- `requires_grad`;
- `is_leaf`;
- current gradient;
- graph-edge identity;
- grad hook state;
- retain-grad policy.

The public data fields must remain coherent across clones and views.

### 2.2 Autograd handle model

Recommended ownership model:

```text
Tensor -> Arc<TensorData>
TensorData -> Storage, Metadata, AutogradMeta
AutogradMeta -> requires_grad, grad, grad_fn, is_leaf
GradFn -> inputs, backward implementation, node metadata
Engine -> topological traversal and gradient accumulation
```

Use reference counting to keep graph nodes alive where needed.

### 2.3 Leaf semantics

Leaf tensors:

- are created directly from input data;
- have no graph parent;
- accumulate gradients by default;
- are set to none or accumulated according to API policy;
- are not disconnected from graph data while their children retain metadata.

Non-leaf tensors:

- are outputs of differentiable operations;
- have a `grad_fn`;
- do not retain gradients by default;
- may retain gradients with `retain_grad`;
- become leaf-like values only through a detach operation.

### 2.4 Detach semantics

Implement:

- `detach`;
- `detach_` if the mutation model is documented;
- `is_leaf`;
- detached tensor sharing storage;
- no graph edge in detached tensor;
- no backward path through detach;
- retention of dtype, shape, stride, and device.

---

## 3. Graph Representation

### 3.1 Graph node

Define a graph node containing:

- unique node identity;
- stable operator name;
- input IDs;
- output IDs;
- backward function;
- saved tensor handles;
- graph metadata;
- execution state;
- hook state;
- retain/release policy.

### 3.2 Gradient edge

Define edge information for:

- input tensor identity;
- output tensor identity;
- next edge order;
- whether the input requires gradient;
- whether the edge has already received a gradient.

### 3.3 Topological traversal

Implement a dynamic engine that:

- begins at one or more roots;
- visits nodes exactly once;
- executes topological output-to-input order;
- accumulates gradients for shared inputs;
- handles branches;
- handles diamond DAGs;
- detects cycles;
- rejects inconsistent graph state.

The engine must not use a recursive stack as the only path. Document depth and
stack behavior for deep graphs.

### 3.4 Graph lifetime

Implement:

- normal graph release after backward;
- retained graph behavior;
- graph retention for repeated backward;
- saved-tensor lifetime;
- weak references where practical;
- explicit graph reset;
- memory release after graph traversal.

---

## 4. Gradient Engine

### 4.1 Backward API

Implement:

```rust
tensor.backward()?;
tensor.backward_with_grad(gradient)?;
```

Support:

- scalar loss with implicit unit gradient;
- vector or tensor loss with explicit gradient;
- non-scalar output only with explicit gradient;
- multiple roots;
- `retain_graph`;
- create-graph behavior for higher derivatives;
- no-grad behavior.

### 4.2 Gradient accumulation

For every leaf or retained tensor:

- add incoming gradients;
- support dense accumulated gradients;
- support set-to-none policy;
- retain accumulated dtype and shape;
- reject dtype mismatch;
- reject shape mismatch;
- reject rank mismatch;
- support repeated backward.

### 4.3 `grad` API

Implement an API that computes gradients without modifying leaf `.grad`.

Required support:

- requested inputs;
- return in the same input order;
- allow unused inputs;
- allow non-leaf inputs;
- retain graph option;
- create graph option;
- no higher-order optimization before it is tested.

### 4.4 No-grad mode

Implement scoped no-grad mode:

- no graph construction;
- no grad_fn;
- forward operations still execute;
- requires-grad inputs remain metadata, but outputs do not require grad;
- nested scopes return to outer scope;
- thread-local or scoped state must not leak across async tasks.

Avoid process-global mutable grad state.

### 4.5 Inference mode

Implement a bounded inference scope:

- disables graph construction;
- prevents version-invalid mutation;
- avoids unnecessary saved tensors;
- marks outputs with no gradient;
- cannot be nested incorrectly;
- restores normal grad behavior on scope exit.

This is optional if inference behavior is treated as no-grad with memory
optimizations. It must be documented.

---

## 5. Saved Tensors

### 5.1 Saved tensor handles

Implement handles for tensors needed by backward:

- input values;
- output values;
- shape metadata;
- strides;
- dtype;
- storage offset;
- alias version;
- mutation state.

Saved tensor handles must keep storage alive until backward or graph release.

### 5.2 Mutation versioning

Track a tensor version for:

- in-place fill;
- in-place arithmetic;
- view mutation;
- copy-on-write;
- reassignment;
- custom operation mutation.

Saved tensors must be marked invalid if modified after forward.

### 5.3 Version policy

Choose and document one policy:

- reject mutation of tensors that require grad;
- copy-on-write and permit safer operations;
- invalidate saved state and return an explicit error.

The initial implementation may reject in-place operations on tensors requiring
grad. This is safer than silently producing incorrect gradients.

---

## 6. Operator Gradients

### 6.1 Elementwise arithmetic

Implement gradients:

| Operation | Backward |
|---|---|
| add/sub | distribute and reduce broadcast dimensions |
| mul | multiply by the other input |
| div | quotient and negative quotient squared |
| neg | negate gradient |
| pow | power and logarithmic support where practical |
| exp | multiply by output |
| log | divide gradient by input |
| sqrt | gradient by 2 * output |
| rsqrt | formula by input and output |
| sin/cos/tanh | corresponding derivatives |
| clamp | pass gradient only in active interval |

Implement broadcast reduction from output gradient to input shape.

### 6.2 Reductions

Implement:

- sum backward;
- mean backward;
- sum_dim and mean_dim backward;
- min/max backward;
- argmin/argmax backward as zero except selected index where PyTorch semantics
  define it;
- variance and std backward;
- norm backward;
- logsumexp backward;
- softmax backward;
- log-softmax backward;
- topk backward;
- cumsum backward.

Softmax backward must support:

- direct stable formula;
- upstream gradient;
- correct dim;
- keepdim behavior.

### 6.3 Matrix operations

Implement:

- dot;
- outer;
- matrix-vector;
- matrix-matrix matmul;
- trace.

For matmul:

```text
grad_a = grad_c matmul transpose(b)
grad_b = transpose(a) matmul grad_c
```

Handle vector and 2D matrix cases with shape restoration.

### 6.4 Shape operations

Implement backward for:

- reshape;
- squeeze;
- unsqueeze;
- transpose;
- permute;
- narrow;
- slice;
- split;
- chunk;
- contiguous.

Shape operation gradients must restore the exact input shape and storage
semantics.

### 6.5 Cat, stack, and where

Implement:

- cat backward splitting gradients;
- stack backward splitting on inserted dimension;
- where backward route masks;
- split and chunk backward concatenating gradients.

### 6.6 Index and gather

Implement backward for:

- index_select;
- topk;
- gather if implemented;
- scatter if implemented;
- masked select if implemented.

Indexing gradients must:

- accumulate duplicate indices;
- zero unselected positions;
- reject unsupported duplicate semantics explicitly;
- preserve output dtype.

---

## 7. Broadcasting Gradients

Implement a broadcast gradient utility that:

- maps an output gradient to an input shape;
- sums extra leading dimensions;
- sums singleton dimensions;
- restores rank;
- handles scalar inputs;
- handles zero-sized dimensions;
- handles non-contiguous output/input strides.

Test every elementwise gradient across ranks 0 through 4.

No backward implementation may accidentally keep a broadcast output shape.

---

## 8. Loss Functions

Phase 3 should implement a bounded set of loss primitives used to validate
autograd:

- mean squared error;
- L1 loss;
- binary cross entropy;
- negative log likelihood;
- cross entropy;
- KL divergence.

Start with MSE and add other losses only after closed-form gradcheck.

Loss backward must define:

- reduction modes;
- non-reduced loss behavior;
- mean denominator;
- broadcast behavior;
- dtype behavior;
- ignore-index behavior if implemented.

---

## 9. Higher-Order Gradients

### 9.1 Create graph

Implement a backward option that constructs gradients and permits a second
backward:

- preserve forward graph;
- keep intermediate nodes;
- retain required saved tensors;
- distinguish create-graph from `retain_graph`;
- restrict unimplemented second derivatives.

### 9.2 Higher derivatives

Start with:

- second derivative of square;
- gradient of `sum(x * x)`;
- Hessian-vector for a small 2D polynomial;
- double backward of exp;
- double backward of sin/cos;
- double backward of matmul.

Report unsupported second derivatives instead of returning incorrect values.

### 9.3 Nested grad contexts

Test:

- no-grad inside grad;
- grad inside no-grad;
- inference inside grad;
- scope exit behavior;
- nested gradient graphs.

---

## 10. Custom Forward and Backward

### 10.1 Custom operation API

Provide a way to register custom forward/backward operations:

- unique operator name;
- forward inputs and outputs;
- backward inputs and upstream gradient;
- saved tensors;
- shape/dtype validation;
- forward mode no-grad behavior;
- backward mode no-grad behavior.

### 10.2 Custom backward test

Support one square custom operation:

```text
forward(y = x^2)
backward(grad_x = 2*x*grad_y)
```

Test that custom operations compose in larger graphs.

### 10.3 Custom backward restrictions

Reject:

- shape-changing backward outputs;
- dtype-changing backward outputs;
- missing gradient rules;
- mutation of forward inputs;
- graph construction outside create-graph mode;
- undeclared saved tensors.

---

## 11. Hooks

### 11.1 Tensor hooks

Implement forward or backward tensor hooks:

- register hook;
- remove hook;
- replace or modify gradient;
- keep hook identity;
- preserve order;
- handle leaf and retained grad.

### 11.2 Module hooks

Module hooks are deferred to Phase 4. Autograd hooks may support only tensor
and node internals.

### 11.3 Hook safety

Hooks must:

- execute in a stable order;
- receive a valid gradient shape;
- reject dtype/shape mismatch;
- remain scoped to a graph lifetime;
- remove all handles on graph release.

---

## 12. In-place and View Mutations

### 12.1 Mutation policy

Phase 3 should initially reject in-place mutation of tensors that:

- require grad;
- are views;
- are saved for a backward pass;
- participate in an active graph;
- may change values used for backward.

Allow in-place mutation for:

- no-grad tensors;
- inference tensors;
- tensors not saved or not graph-connected.

### 12.2 Version check

Implement a version counter for:

- fill;
- copy;
- elementwise in-place operations;
- view mutation;
- slice assignment;
- reshape internals.

Saved tensor access must verify that the version matches forward execution.

### 12.3 View backward

Implement gradients for reshape and slice views through copy-back to the input
shape. If live aliasing is absent, reject gradient paths through mutations.

Do not silently create incorrect view gradients.

---

## 13. Anomaly Detection

Implement anomaly diagnostics for:

- NaN gradient;
- infinity gradient;
- backward on a freed graph;
- backward on a released graph;
- unexpected alias mutation;
- cycle detection;
- missing saved tensor;
- mismatched gradient shape;
- mismatched gradient dtype;
- backward invoked twice without retain graph;
- leaf gradient for non-leaf tensor.

Anomaly mode may return detailed errors in addition to standard results.

---

## 14. Numerical and Gradcheck

### 14.1 Gradcheck

Implement finite-difference gradient checking:

- central difference;
- per-element perturbation;
- dtype float32/float64;
- configurable epsilon;
- configurable relative and absolute tolerance;
- aggregate and per-element results;
- input shape/dtype report.

### 14.2 Closed-form tests

Add closed-form derivatives for:

- polynomial;
- dot;
- outer;
- matmul;
- sum;
- mean;
- softmax;
- logsoftmax;
- MSE;
- view and cat operations.

### 14.3 Differential tests

Compare with pinned PyTorch:

- forward values;
- backward values;
- gradient shape;
- gradient dtype;
- repeated backward;
- higher-order derivative;
- leaf and non-leaf grad behavior.

### 14.4 Edge values

Test:

- scalar output;
- vector output;
- matrix output;
- zero-size tensor;
- broadcasting;
- NaN;
- infinity;
- zero gradients;
- disconnected inputs;
- singleton dims;
- repeated inputs.

---

## 15. Graph and Engine Internals

### 15.1 Engine status

Define engine states:

- idle;
- evaluating;
- complete;
- retained;
- released;
- anomalous.

Reject invalid state transitions.

### 15.2 Thread safety

Graph and engine state must be:

- thread-safe if shared;
- scoped for independent threads;
- guarded against concurrent backward;
- safe with no-grad scopes;
- separated from global mutable state.

Async no-grad/inference scope behavior must be scoped, not global.

### 15.3 Memory management

Track:

- graph node count;
- saved-tensor count;
- retained tensor count;
- peak graph memory;
- leaf grad memory;
- graph release count.

Add diagnostics for graph retention leaks.

### 15.4 Cycles and graph validation

The engine must reject:

- child without valid input edge;
- duplicate node output;
- cycle;
- missing backward implementation;
- missing saved tensor;
- gradient shape mismatch;
- gradient dtype mismatch.

---

## 16. CPU Training Proof

### 16.1 Linear training example

Train a simple linear expression:

```text
y = x * w + b
loss = mean((y - target)^2)
```

For Phase 3, use primitive backward calls and manual parameter updates.
Optimizer implementation remains deferred to Phase 4.

### 16.2 Required loop

The proof must demonstrate:

- requires-grad parameters;
- forward;
- MSE backward;
- parameter gradients;
- set-to-none behavior;
- manual update under no-grad;
- next iteration;
- loss decreases over a fixed dataset.

### 16.3 Repeated backward

Test two backward passes:

- normal graph release;
- retain graph;
- second pass with same graph;
- graph state reset;
- gradient accumulation.

---

## 17. Benchmarks

Add benchmarks for:

- backward graph construction;
- 10-, 100-, and 1,000-node graphs;
- branch and diamond graphs;
- elementwise backward;
- matmul backward;
- reduction backward;
- cat backward;
- reshape/view backward;
- linear training iteration;
- retain graph and graph release;
- gradient hooks;
- higher-order backward.

Benchmark reports must include:

- graph node count;
- graph edge count;
- saved tensor count;
- forward time;
- backward time;
- peak graph memory;
- accumulated gradient memory;
- retain/release behavior;
- PyTorch baseline where comparable.

No benchmark may claim PyTorch parity without identical operator coverage and
hardware.

---

## 18. Documentation

Create:

- autograd overview;
- Tensor requires-grad guide;
- backward and grad API guide;
- no-grad/inference guide;
- saved-tensor guide;
- custom backward guide;
- hook guide;
- higher-order gradient guide;
- mutation and view guide;
- anomaly guide;
- gradcheck guide;
- CPU linear training example;
- compatibility matrix.

Document every differentiable operator with:

- forward signature;
- backward formula;
- broadcast behavior;
- dtype behavior;
- supported layout;
- higher-order support;
- mutation restrictions;
- PyTorch compatibility.

---

## 19. Implementation Slices

### Slice 3.1: Tensor grad metadata

- requires-grad;
- leaf/non-leaf;
- grad storage;
- retain-grad;
- detach.

### Slice 3.2: Graph and engine

- node and edge structures;
- topological traversal;
- backward and grad;
- retain graph;
- no-grad and inference scope.

### Slice 3.3: Core backward rules

- arithmetic;
- unary functions;
- reductions;
- matmul and trace;
- cat/stack/where.

### Slice 3.4: Shape and indexing backward

- reshape/view;
- transpose/permute;
- narrow/slice;
- split/chunk;
- index select/topk.

### Slice 3.5: Hooks and custom operations

- backward hooks;
- custom forward/backward;
- saved tensors;
- anomaly detection.

### Slice 3.6: Higher-order gradients

- create graph;
- second derivatives;
- Hessian-vector proof;
- nested grad scopes.

### Slice 3.7: Numerical and training verification

- finite-difference gradcheck;
- PyTorch differential gradients;
- linear MSE training loop;
- benchmark baseline;
- milestone report.

---

## 20. Testing Matrix

### 20.1 Unit tests

- leaf/non-leaf identification;
- grad_fn presence;
- detach;
- backward;
- grad accumulation;
- set to none;
- retain graph;
- no-grad;
- inference;
- hooks;
- custom backward;
- higher-order derivatives.

### 20.2 Property tests

- broadcast gradient shape;
- reshaped gradient shape;
- cat gradient partition;
- matmul gradient shape;
- sum/mean gradient consistency;
- leaf accumulation shape;
- graph DAG traversal;
- repeated backward state.

### 20.3 Differential tests

Compare with pinned PyTorch:

- first gradient;
- second gradient;
- leaf grad;
- non-leaf grad;
- branching graph;
- matmul;
- softmax;
- log-softmax;
- MSE;
- view and reshape;
- cat;
- where.

### 20.4 Failure tests

- backward twice;
- no grad_fn;
- missing explicit gradient;
- shape mismatch;
- dtype mismatch;
- cycle;
- mutation after saved tensor;
- retained graph misuse;
- hook mismatch.

---

## 21. CI and Quality Gates

Before merging Phase 3 slices:

- `cargo fmt --all -- --check`;
- `cargo test --workspace --all-features --no-fail-fast`;
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`;
- `cargo doc --workspace --no-deps`;
- `cargo-deny check`;
- compatibility matrix validation;
- finite-difference gradcheck;
- PyTorch gradient differential tests;
- graph property tests;
- memory-release tests;
- linear training smoke test;
- benchmark smoke test.

GPU feature combinations remain platform-gated.

---

## 22. Compatibility Matrix

Update `compatibility/matrix.yaml` with:

- autograd status;
- grad metadata status;
- backward status;
- grad API status;
- no-grad/inference status;
- retain graph status;
- custom backward status;
- higher-order status;
- hooks status;
- mutation policy;
- status for each differentiable operator;
- supported dtype/layout/device combinations.

Mark an operator `supported` only when:

- forward behavior is tested;
- backward behavior is gradchecked;
- higher-order behavior is documented if claimed;
- alias/mutation behavior is tested;
- rustdoc is complete;
- PyTorch differential test exists or closed-form evidence is documented.

---

## 23. Phase 3 Exit Criteria

Phase 3 is complete only when:

- [ ] Tensors expose requires-grad, grad, grad_fn, is_leaf, detach, and retain-grad.
- [ ] A dynamic reverse-mode graph is implemented.
- [ ] Backward passes execute in topological order.
- [ ] Shared branches accumulate gradients correctly.
- [ ] Scalar backward works without an explicit gradient.
- [ ] Non-scalar backward requires an explicit gradient.
- [ ] Retain-graph behavior is tested.
- [ ] Set-to-none and accumulated-gradient behavior are tested.
- [ ] No-grad and inference scopes are isolated and nested safely.
- [ ] Core arithmetic gradients pass gradcheck.
- [ ] Matrix and reduction gradients pass closed-form or differential tests.
- [ ] Shape gradients restore input shape.
- [ ] Cat, stack, where, and where masks have backward rules.
- [ ] Index and topk backward rules are bounded and documented.
- [ ] Saved tensors and mutation versions prevent stale gradients.
- [ ] In-place graph mutation is rejected or copy-safe.
- [ ] Hooks execute deterministically.
- [ ] Custom forward/backward operations work.
- [ ] Higher-order gradients work for the documented subset.
- [ ] Anomaly detection reports invalid graph behavior.
- [ ] MSE linear training decreases loss over a fixed dataset.
- [ ] Pinned PyTorch gradient differential tests pass for supported operators.
- [ ] Benchmark infrastructure reports graph memory and backward cost.
- [ ] Compatibility matrix reflects exact autograd support.
- [ ] Unsupported forward-mode, sparse, and distributed AD is explicit.
- [ ] Phase 3 milestone report and sign-off are complete.

## Phase 3 Sign-Off

The sign-off report must contain:

- toolchain and OS details;
- Tensor grad metadata design;
- graph representation;
- engine implementation;
- gradient operator matrix;
- higher-order support matrix;
- gradcheck summary;
- PyTorch differential summary;
- mutation/version findings;
- graph memory and benchmark data;
- anomaly and hook tests;
- linear-training proof;
- compatibility matrix diff;
- known limitations;
- unresolved defects;
- approval to proceed to Phase 4.

If any mandatory exit criterion is not met, Phase 3 remains incomplete.
