# Float8 Support: Design and Implementation Plan

## Status and scope

The project has float8 format capability descriptors but no float8 `DType`,
storage, casts, kernels, or integrated autograd. This plan covers E4M3FN and
E5M2 emulation first; hardware mapping is a later backend-specific capability.

## Design contract

- Specify exact encodings, exponent bias, mantissa bits, finite range,
  subnormals, infinities, NaNs, signed zero, and rounding behavior.
- Distinguish E4M3FN from E4M3 variants with infinity encodings; do not use the
  ambiguous label “E4M3” alone in public metadata.
- Use float32 accumulation for selected low-precision operations unless a
  kernel contract explicitly specifies otherwise.
- Define saturation, overflow, and underflow behavior and test it bitwise.
- Do not imply native hardware execution from CPU emulation.

## Proposed architecture

1. Implement small, independently tested encode/decode codecs for each format.
2. Add explicit float8 dtypes/storage only after codec semantics are stable.
3. Make casts and operation policy explicit: storage dtype versus accumulation
   dtype.
4. Add selected CPU reference kernels that decode, compute in float32, and
   quantize according to the documented rounding policy.
5. Add hardware backend mappings only when device capability queries and
   native differential tests pass.
6. Integrate autocast/loss scaling as a policy layer, not implicit conversion
   inside arbitrary tensor operations.

## Implementation phases

### F8-1. Codec conformance

- Implement E4M3FN and E5M2 encoding/decoding from the written bit-level spec.
- Exhaustively test all 256 byte patterns for decoding.
- Test ties, subnormals, signed zero, saturation, NaN, and infinity conversion.
- Compare bit patterns to pinned reference implementations.

### F8-2. Dtype and storage integration

- Add exact dtype IDs, sizes, promotion rules, scalar conversion, and storage
  serialization.
- Add round-trip casts and resource-bound tests.
- Keep integer, complex, quantized, and float8 promotion combinations explicit.

### F8-3. Reference operations

- Add add/mul, reductions, and matrix multiply with float32 accumulation.
- Specify output dtype and rounding point per operation.
- Add numerical error bounds and randomized differential tests.
- Add backward behavior only for operations with a tested derivative policy.

### F8-4. Mixed precision and hardware

- Connect autocast policy, loss scaling, non-finite detection, and master
  weights.
- Map to CUDA/MPS hardware only by queried capability and verified kernel.
- Test overflow, skipped optimizer steps, checkpoint restore, and gradients.

## Acceptance criteria

- Codec is exhaustive and bit-accurate against the selected reference.
- Every operation documents storage, accumulation, and result dtypes.
- Backward is either gradchecked or explicitly unsupported.
- Hardware support is reported per format, operation, and device generation.

## Repository integration and stable IDs

Touchpoints are `rustorch-core/src/lib.rs`, `rustorch-tensor/src/lib.rs`,
`rustorch-serialize/src/lib.rs`, `rustorch-autograd/src/lib.rs`,
`rustorch-optim/src/lib.rs`, and the CUDA/MPS capability modules. Core currently
has `Float8Format::{E4M3,E5M2}` descriptors, but `DType`, storage, casts,
serialization, kernels, and autograd remain real-dtype-only.

Name the first format `Float8E4M3Fn` in public dtype metadata, not ambiguous
`E4M3`. Append dtype serialization IDs 16 and 17 for E4M3FN and E5M2; IDs 14
and 15 are reserved by the complex plan. Keep the existing IDs 1–13 unchanged.

## Normative codec contract

Use the OCP-style E4M3FN and E5M2 encodings and pin the exact specification
revision in the implementation. E4M3FN has finite-only encoding with maximum
finite magnitude 448 and NaN encodings; E5M2 supports infinities and has
maximum finite magnitude 57,344. Both formats preserve signed zero and
subnormals. Decode all 256 byte patterns according to the selected revision.

Use round-to-nearest, ties-to-even for float32-to-float8 conversion. Expose
conversion behavior explicitly:

- finite overflow defaults to saturation at the largest finite representable
  value;
- an opt-in non-saturating conversion may produce the format's infinity where
  representable, otherwise NaN/overflow behavior follows the pinned spec;
- NaN input remains NaN;
- underflow rounds according to ties-to-even, including signed zero.

These policies must be represented by named conversion options, not implicit
global behavior. Integer conversion is explicit only in the first release.

## Tensor and compute contract

- Store each element as one raw `u8`; retain format in `DType` so byte values
  cannot be interpreted with the wrong codec.
- `as_f64_vec()` may decode float8 for inspection, but every arithmetic kernel
  must state whether it decodes to float32 and where it rounds back to storage.
- For add/mul/reduction/matmul, use float32 accumulation; default output is
  float8 only where the operator contract explicitly returns low precision.
  Reductions return float32 by default.
- Promotion to Float32 occurs when float8 mixes with Float32/Float64; combining
  E4M3FN with E5M2 produces Float32. Unsupported integer and complex mixtures
  fail explicitly.
- Trainable parameters remain Float32 master weights. Gradients and optimizer
  state remain Float32; float8 parameter storage is an inference/communication
  representation until optimizer semantics are separately specified.
- Autograd is initially unsupported for direct float8 leaves. Autocast may
  lower eligible forward operations while retaining Float32 master values.

## Ordered implementation tickets

1. Implement pure codec functions and exhaustive decode/encode tests before
   modifying `DType` or tensor storage.
2. Add dtype names, sizes, promotion, stable IDs, storage allocation, typed
   constructors, and round-trip casts.
3. Add float32-accumulating CPU add/mul/sum/matmul with per-op output dtype and
   rounding rules.
4. Add fake-quant/autocast only after `AutocastState` has an explicit supported
   dtype set and each op declares eligibility.
5. Add loss-scale overflow detection and skipped optimizer-step behavior for
   Float32 master weights; checkpoint both master and low-precision state.
6. Add device mappings only after CUDA/MPS report exact native format support
   and pass device-specific codec/kernel tests.

## Verification matrix

- Exhaustively test decode for every `u8` bit pattern and encode all representable
  values back to the same bit pattern, except NaN payload canonicalization as
  specified.
- Test ties-to-even on both signs, subnormal boundaries, normal boundaries,
  max finite, overflow, NaN, infinities, and signed zero.
- Compare randomized conversions with the pinned reference and enforce exact
  encoded bytes, not a loose numeric tolerance.
- For arithmetic, measure absolute/relative error after the specified single
  output quantization; separately verify accumulation is float32.
- Test serialization round trips and malformed/oversized payload rejection.
- Test autocast overflow, skipped update, master-weight preservation, and
  checkpoint resume before claiming mixed-precision training support.
