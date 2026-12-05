# Quantization and Quantized Training: Design and Implementation Plan

## Status and scope

Per-tensor and per-channel affine/symmetric metadata, int8/uint8 quantize,
dequantize, and inference-style fake quantization exist. Fake quantization has
no straight-through gradient. Observers, calibration flows, quantized
linear/convolution kernels, training policy, and state-dict integration remain.

## Design contract

- Make quantized storage dtype, expressed dtype, scale, zero-point, axis, and
  rounding policy explicit.
- Validate channel axis and metadata length against the actual tensor shape.
- Define saturation, ties, NaN/infinity, and zero-scale behavior.
- Separate inference quantized kernels from fake-quant training behavior.
- Decide explicitly whether each quantized operation has no autograd, a
  straight-through estimator, or a separately derived gradient.
- Serialize quantized data and metadata together; never restore values without
  their quantization parameters.

## Proposed architecture

1. Keep `QuantizedMetadata` immutable after validated construction or revalidate
   it at every public boundary.
2. Add observer interfaces for min/max, moving-average min/max, and per-channel
   statistics with mergeable state.
3. Add calibration APIs that produce immutable metadata and record observer
   configuration and sample counts.
4. Implement quantized linear as a reference kernel with explicit accumulator
   width, bias scale, requantization, and saturation.
5. Add convolution only after dimension/layout and accumulator semantics are
   fixed.
6. Add fake-quant STE as an opt-in autograd policy with documented clipping
   mask; do not silently change current no-gradient behavior.
7. Integrate quantized tensors into state dicts/checkpoints with versioned
   metadata.

## Implementation phases

### Q1. Quantization contract and observers

- Define supported schemes, dtypes, axes, rounding, and saturation.
- Implement per-tensor/per-channel observers and reset/merge/state APIs.
- Test constant, empty, non-finite, extreme, and channel-wise calibration data.
- Generate metadata and compare quantization error to reference fixtures.

### Q2. Inference kernels

- Implement int8/uint8 quantized linear with int32 or wider accumulation.
- Specify symmetric/asymmetric zero-point correction and bias representation.
- Add CPU kernels, overflow tests, and output-scale calibration.
- Add convolution only as a separate phase with its own boundary and layout tests.

### Q3. Fake quant and autograd

- Preserve inference quantize/dequantize semantics.
- Add optional STE semantics with forward clamping and backward mask rules.
- Test gradients at interior, saturation boundaries, and out-of-range values.
- Validate higher-order behavior or return typed unsupported errors.

### Q4. Model conversion and persistence

- Add static calibration, dynamic activation quantization, and conversion
  reports.
- Add quantized module wrappers and explicit unsupported-module diagnostics.
- Extend state dict/checkpoint formats for scales, zero points, axis, and
  quantization scheme.
- Test save/load, metadata corruption, dtype mismatch, and version upgrades.

### Q5. Backend and training integration

- Add optimizer/master-weight policy and loss-scaling interaction.
- Add backend-specific quantized kernels only where capability is confirmed.
- Benchmark accuracy, latency, and model size against float references.

## Acceptance criteria

- Quantization/dequantization matches exact reference rounding and saturation.
- Observers produce stable, serializable metadata.
- Quantized linear/convolution pass differential tests and bounded error checks.
- Fake-quant gradients follow the documented policy and pass gradcheck where
  mathematically applicable.
- Checkpoints restore quantized tensors and modules without metadata loss.

## Repository integration map

Core quantization descriptors and tensor metadata are in
`rustorch-core/src/lib.rs`; `QuantizedTensor` and its int8/uint8 storage paths
are in `rustorch-tensor/src/lib.rs`. Model parameters/modules and state dicts
are in `rustorch-nn/src/lib.rs`; optimizer behavior is in
`rustorch-optim/src/lib.rs`; checkpoint serialization is in
`rustorch-serialize/src/lib.rs`.

Existing support is metadata plus per-tensor/per-channel quantize,
dequantize, and inference-style fake quantization. It does not include
observers, quantized linear/convolution, fake-quant STE gradients, or complete
state-dict integration.

## Quantization equations and policy

For affine quantization, define integer range `[qmin, qmax]` from the storage
dtype and use:

`scale = max((max_value - min_value) / (qmax - qmin), min_scale)`

`zero_point = clamp(round_to_nearest_even(qmin - min_value / scale), qmin, qmax)`

Quantize as `clamp(round_to_nearest_even(x / scale) + zero_point, qmin, qmax)`;
dequantize as `(q - zero_point) * scale`. Include zero in calibrated min/max.
For symmetric signed int8 weights use `[-127, 127]`, zero point 0, and
`scale = max(abs(min), abs(max)) / 127`; define a positive minimum scale for
the all-zero case. Reject non-finite calibration samples and quantize inputs
with NaN/Inf unless a later explicit policy says otherwise.

Per-channel metadata has one scale and zero point per channel along a validated
axis. The channel count must exactly equal the selected tensor dimension.
Metadata is immutable once attached to a quantized tensor.

## Proposed public API shapes

Add observer types with explicit state and configuration, for example:

```rust
MinMaxObserver::new(scheme, axis)
observer.observe(&tensor)?;
let metadata = observer.calculate_qparams()?;
observer.reset();
```

Observers must expose serializable configuration, sample count, and merge
behavior. Calibration must return a report describing observed range,
quantization scheme, clipping/error estimate, and unsupported modules.

Quantized modules should be explicit wrappers/conversions (for example
`QuantizedLinear::from_float`), not hidden changes to `Linear::forward`.
`QuantizedLinear` records input/weight/output metadata, bias representation,
and accumulator policy. `FakeQuantConfig` is opt-in and selects the STE policy.

## Kernel and training semantics

- Reference quantized matmul accumulates centered integer products in int64;
  prove int32 safe bounds before adding an optimized int32 path.
- For per-tensor scales, accumulator scale is `input_scale * weight_scale`.
  Bias is represented in accumulator units or validated float32 and converted
  explicitly; never add a raw integer bias without scale conversion.
- Requantization applies the output scale and zero point once after the
  accumulator; clamp only at the declared output boundary.
- Fake-quant forward uses the same quantize/dequantize formula. The opt-in STE
  passes gradients for values inside the representable pre-clamp range and
  returns zero outside it. Test exact boundaries and document whether equality
  at the boundary passes the gradient.
- Quantized inference tensors do not receive gradients. Training retains
  Float32 master parameters and optimizer state; updates regenerate quantized
  weights explicitly.

## Ordered implementation tickets

1. Lock rounding, saturation, non-finite, zero-range, and per-channel axis
   behavior with exact fixtures.
2. Add min/max and moving-average observers, state reset/merge, and calibration
   reports.
3. Implement int8/uint8 quantized Linear reference execution with int64
   accumulation and bias conversion.
4. Add conversion wrappers and module-level calibration/evaluation; report
   unsupported modules rather than silently leaving them quantized.
5. Add opt-in fake-quant STE and gradient tests; leave the existing default
   inference behavior unchanged.
6. Add checkpoint/state-dict encoding for integer payload plus scheme, scales,
   zero points, axis, and observer/conversion version.
7. Add convolution in a separate phase with explicit padding, stride,
   dilation, groups, layout, and accumulator tests.
8. Add optimized CPU/device kernels only after reference correctness and
   overflow bounds pass.

## Verification and release gates

- Exact quantize/dequantize fixtures for ties, endpoints, clipping, negative
  ranges, constants, all-zero channels, and each storage dtype.
- Observer tests for empty input, repeated observe, reset, merge order, and
  per-channel axes including invalid/negative axes.
- Randomized quantized Linear differential tests against float32, with explicit
  absolute/relative error bounds and worst-case accumulator values.
- STE gradient tests inside, outside, and exactly on both clipping boundaries;
  verify optimizer updates alter master weights and regenerate quantized data.
- Checkpoint round trips preserve integer bytes and every metadata field;
  corrupt or missing metadata must fail instead of defaulting.
- Do not claim quantized training from inference kernels or fake-quant forward
  alone; require backward, optimizer, checkpoint, and model-level tests.
