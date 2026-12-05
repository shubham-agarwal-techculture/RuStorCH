# Distributed Data Parallel: Design and Implementation Plan

## Status and scope

The current `DistributedDataParallel` wrapper forwards module operations and
offers explicit gradient synchronization using sum or mean. Missing local
gradients are zero-filled. It does not install backward hooks, bucket gradients,
synchronize initial parameters, or manage optimizer/checkpoint state.

## Design contract

- All ranks must agree on model parameter names, order, shapes, dtypes, and
  reduction policy before training.
- Make initialization/broadcast semantics explicit; do not assume separately
  initialized model replicas are equal.
- Define whether gradients are summed or averaged and how uneven local batch
  sizes affect averaging.
- Missing/unused parameters have an explicit policy and are not silently
  confused with transport failures.
- Preserve optimizer and autograd ownership; never mutate a gradient while
  autograd is still producing it.
- Support CPU in-process/TCP first. GPU DDP follows only after native device
  collectives exist.

## Proposed architecture

1. Add a DDP wrapper with model metadata validation and a deterministic
   named-parameter traversal.
2. Add initialization synchronization and a preflight model-signature
   collective.
3. Provide a correct explicit `synchronize_gradients` path as the reference.
4. Add gradient hooks or a `backward_step` orchestration API only when the
   autograd engine exposes a reliable completion boundary.
5. Bucket compatible gradients by dtype/device/size; launch reductions and
   overlap communication with backward only after correctness is established.
6. Integrate optimizer state, no-sync accumulation, clipping, and checkpoint
   restore without coupling the DDP module to a single optimizer type.

## Implementation phases

### D1. Replica contract

- Validate matching named-parameter manifests across ranks.
- Broadcast or load initial weights and buffers from an explicit root rank.
- Report mismatched parameter names, shapes, dtypes, and devices before the
  first training step.
- Add deterministic tests with differently initialized replicas.

### D2. Correct reduction semantics

- Add sum/mean and sample-count-weighted mean.
- Define missing-gradient behavior: error, zero-fill, or explicitly configured
  unused-parameter policy.
- Ensure every rank takes the same collective sequence and errors identify the
  parameter name and generation.
- Validate linear-model convergence over multiple processes.

### D3. Autograd integration

- Add safe post-backward hooks or an explicit training-step API.
- Prevent duplicate synchronization and synchronization during graph execution.
- Support gradient accumulation and `no_sync` windows.
- Test hooks with exceptions, retained graphs, repeated backward, and no-grad.

### D4. Buckets and overlap

- Group gradients with compatible dtype/device into bounded buckets.
- Track readiness and deterministic order; handle unused parameters.
- Launch asynchronous all-reduce and wait before optimizer update.
- Compare bucketed and unbucketed gradients exactly within documented
  floating-point tolerances.

### D5. Optimizer/checkpoint integration

- Preserve optimizer state per rank or document replicated optimizer state.
- Save DDP configuration, rank/world metadata, model manifest, optimizer, RNG,
  and scheduler state.
- Test stop/resume and changed-world-size behavior; reject unsupported
  resharding instead of guessing.

## Acceptance criteria

- Two- and multi-process runs converge to the same reference model.
- Initialization, gradient reduction, missing gradients, uneven batches,
  gradient accumulation, and failure cases are tested.
- Communication overlap changes performance only, not results or ordering.
- DDP exposes exact limitations for unsupported sparse, quantized, mixed
  precision, and accelerator gradients.

## Repository touchpoints and API contract

Current code lives in `rustorch-distributed/src/lib.rs` and wraps the
`rustorch_nn::Module` trait. `synchronize_gradients` is manually called and
reduces parameters in deterministic vector order. `Module::parameters_mut()`
returns references, while the optimizer API consumes mutable parameter slices;
avoid changing optimizer ownership as a shortcut.

Related implementation locations:

- `rustorch-nn/src/lib.rs`: `Module`, `Parameter`, named parameters, buffers,
  state dict, and `Linear`;
- `rustorch-tensor/src/lib.rs`: `backward`, gradient storage, hooks, and
  no-grad semantics;
- `rustorch-optim/src/lib.rs`: optimizer step and optimizer state;
- `rustorch-distributed/src/lib.rs`: process groups and collectives;
- `rustorch-serialize/src/lib.rs`: checkpoint and state serialization.

Keep the current explicit API as the correctness baseline:

```rust
ddp.forward(&input)?;
loss.backward()?;
ddp.synchronize_gradients()?;
```

Add later APIs only if they can guarantee the same order and cannot race
backward. `synchronize_gradients` must document whether it averages by rank or
weights by local sample count. Do not infer sample count from arbitrary tensor
shapes.

## Model preflight and initialization

Create a deterministic manifest from `named_parameters()` and registered
buffers. Each entry contains name, shape, dtype, device, trainability, and
stable ordinal. Before training:

1. compare manifest hashes across ranks;
2. if requested, broadcast parameters/buffers from a designated source rank;
3. validate that every peer acknowledges the same manifest version;
4. return a structured mismatch listing names and metadata without exposing
  parameter contents.

RNG synchronization is a separate opt-in policy. It must define whether ranks
share identical RNG streams or receive rank-derived independent streams.

## Gradient policy

Define these policies explicitly:

- **Mean by rank:** current behavior; each rank contributes equal weight.
- **Mean by sample count:** each rank contributes weighted by its local batch
  count; requires the caller to provide count.
- **Sum:** retain the raw sum for callers whose loss is already normalized.
- **Unused parameter:** `Error`, `ZeroFill`, or `IgnoreByAgreedManifest`.

A missing gradient on one rank and present gradient on another must not be
silently treated as universally unused. Ensure ranks agree on the selected
policy before entering the first gradient collective.

## Hook and bucket design

Do not implement hooks until autograd provides a stable callback after each
parameter gradient is finalized. Hook requirements:

- exactly-once notification per parameter per backward generation;
- support gradients accumulated from multiple graph paths;
- handle exceptions and graph release;
- prevent a second backward from reusing stale readiness state;
- allow `no_sync` to defer communication while retaining accumulation.

Buckets group gradients by dtype, device, and compatible communication layout.
The bucket plan must be deterministic and bounded by a configurable byte cap.
All ranks must use the same bucket manifest. The optimizer step waits for all
bucket handles; failures must prevent a partial optimizer update.

## Integration/test sequence

1. Test manifest mismatch before gradient traffic.
2. Test root initialization with different starting weights on two ranks.
3. Compare explicit DDP gradients with local concatenated-batch reference for
   mean-by-rank and weighted mean.
4. Test no-gradient, unused parameter, tied/shared parameters, and repeated
   backward.
5. Test `no_sync` accumulation over multiple microbatches.
6. Test bucket/non-bucket parity and error cancellation.
7. Test a multi-process Linear training run and report loss/convergence.
8. Save/restore module, optimizer, scheduler, and RNG; test world-size change
   rejection unless resharding is implemented.

The first release is CPU-only. DDP over native accelerators is blocked on
device-aware tensors and accelerator collectives and must not be advertised
before both exist.
