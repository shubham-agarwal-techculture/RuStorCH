# Phase 3 Milestone Report

## Summary

- Phase: 3 - Autograd and Higher-Order Differentiation
- Status: experimental reverse-mode autograd
- Rust toolchain: stable 1.100.1
- Reference runtime: Python 3.12, PyTorch 2.8.0, NumPy 2.1.3
- Result: implementation, gradient tests, strict lint, docs, and dependency audit passed

## Implemented

### Tensor gradient metadata

- `requires_grad`
- `is_leaf`
- `grad`
- `grad_fn`
- `retain_grad`
- `detach`
- `zero_grad`
- Gradient and graph-node identifiers
- Scoped `no_grad` and `enable_grad`

### Dynamic graph

- Dynamic graph nodes.
- Operator names and input tensors.
- Postorder graph collection.
- Reverse node traversal.
- Leaf gradient accumulation.
- Shared-branch gradient accumulation.
- Scalar and tensor upstream gradients.
- Explicit shape and dtype checks.

### Backward rules

- Add.
- Subtract.
- Multiply.
- Divide.
- Negate.
- Power.
- Exp.
- Log.
- Sin.
- Cos.
- Tanh.
- Sqrt.
- Scalar add and scalar multiply.
- Sum.
- Sum over a dimension.
- Matmul for 2D matrices.
- Matmul for vectors.
- Dot.
- Reshape.

### Loss and training

- Mean squared error composition.
- Manual MSE backward proof.
- Matmul and weight-gradient proof.

### Public integration

- `rustorch-autograd` now exposes:
  - `Tensor`
  - `GradNode`
  - `GradOp`
  - `no_grad`
  - `enable_grad`
  - `grad_enabled`
- The autograd crate status is experimental.

## Validation

| Check | Result |
|---|---|
| Rust formatting | Pass after final rustfmt |
| All-feature workspace tests | Pass |
| Tensor unit tests | 15 pass |
| Autograd gradient tests | Pass |
| Strict Clippy | Pass |
| Workspace rustdoc | Pass |
| Cargo-deny | Pass |
| Compatibility matrix validator | Pass |

## Autograd tests

Added tests for:

- `x * x` leaf gradient.
- MSE/matmul weight gradient.
- No-grad operation suppression.
- Detached tensor graph state.
- Reshape backward shape restoration.
- Existing tensor and CPU behavior.

## Differential status

The implementation does not yet include a complete machine-readable
Rust/PyTorch autograd differential harness. The pinned PyTorch smoke test
remains a forward matrix multiplication fixture.

## Known limitations

- Retain-graph repeated backward is not implemented.
- Higher-order gradients and create-graph are not implemented.
- Custom forward/backward operators are not implemented.
- Backward hooks are not implemented.
- Inference mode is not implemented as a separate mode.
- Softmax, log-softmax, where, cat, split, and indexing backward rules are not
  yet registered in the dynamic graph.
- Mean-dimension backward is not fully integrated.
- View/transpose backward is incomplete beyond reshape.
- Mutation/version checks are not implemented.
- Anomaly detection is limited to explicit shape/dtype and graph-gradient errors.
- Scalar backward and non-scalar explicit-gradient behavior are not fully
  exposed by separate APIs.
- In-place operations reject graph mutation only through explicit mutation
  policy; a complete saved-tensor version system is not present.
- A PyTorch gradient comparison suite is incomplete.
- Finite-difference gradcheck is not implemented.
- Benchmark and graph-memory diagnostics are not implemented.

## Compatibility

Experimental:

- Tensor autograd metadata.
- Arithmetic backward.
- Unary backward.
- Sum/sum-dimension backward.
- 2D/vector matmul backward.
- Dot and reshape backward.
- MSE composition.
- No-grad/enable-grad scopes.

Unsupported or incomplete:

- Forward-mode AD.
- Higher-order AD.
- Retain graph.
- Custom autograd functions.
- Backward hooks.
- Sparse gradients.
- Distributed autograd.
- GPU autograd.
- Complete indexing/view backward.

## Next phase

Phase 4 should begin only after:

1. Adding retain-graph and repeated-backward behavior.
2. Adding gradcheck and PyTorch first/second-gradient differential tests.
3. Completing cat/where/index/transpose backward.
4. Adding saved-tensor mutation versions.
5. Implementing module and optimizer APIs.
