# RuStorCH

RuStorCH is a Rust-native deep-learning framework project based on the
[implementation specification](./PYTORCH_RUST_SYSTEM_PROMPT.md).
The repository has implemented through Phase 5. Phase 6 implementation and
sign-off begin only after the remaining Phase 5 sign-off work is explicitly
resolved.

## Project status

| Area | Status |
|---|---|
| Workspace and crate boundaries | unstable |
| Tensor and CPU kernels | experimental |
| Autograd | experimental |
| Neural networks | experimental |
| Data and serialization | unsupported |
| Native CUDA | experimental low-level buffers and float32 kernels; no Tensor dispatch |
| Native MPS | unsupported |
| Compiler | unsupported |
| Distributed execution | unsupported |

## Prerequisites

- Rust stable with rustfmt and Clippy.
- Python 3.11 or 3.12 for the optional pinned PyTorch reference environment.
- Optional CUDA 12.1 toolkit, NVRTC, NVIDIA driver, and NVIDIA GPU for native
  CUDA execution tests.
- Optional macOS SDK and Apple hardware for native MPS work.

## Local build

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo build --workspace --all-targets
cargo test --workspace --no-fail-fast
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo doc --workspace --no-deps
```

The default workspace build does not enable native CUDA. The `cuda` feature
requires CUDA Toolkit/NVRTC at runtime and an installed NVIDIA driver for
device access. See the [native CUDA backend guide](./docs/backends/cuda.md)
before enabling it. MPS requires a supported macOS environment.

## Reference environment

The pinned reference environment is described in
`tools/reference/pyproject.toml` and run with
`python tools/reference/differential.py`.

The environment currently performs a 2x3 matrix product comparison when PyTorch
is available. If PyTorch is unavailable, the script exits with a clear skip
status rather than claiming a passing result.

## Roadmap

- [Detailed implementation plan](./RUSTORCH_PHASED_PLAN.md)
- [Phase 0 implementation plan](./RUSTORCH_PHASE_0_PLAN.md)
- [Phase 1 implementation plan](./RUSTORCH_PHASE_1_PLAN.md)
- [Phase 2 implementation plan](./RUSTORCH_PHASE_2_PLAN.md)
- [Phase 3 implementation plan](./RUSTORCH_PHASE_3_PLAN.md)
- [Phase 4 implementation plan](./RUSTORCH_PHASE_4_PLAN.md)
- [Phase 5 implementation plan](./RUSTORCH_PHASE_5_PLAN.md)
- [Phase 6 implementation plan](./RUSTORCH_PHASE_6_PLAN.md)
- [Phase 7 implementation plan](./RUSTORCH_PHASE_7_PLAN.md)

Phase 6 must not begin until the Phase 5 milestone and sign-off gate is
resolved. Phase 7 begins only after the Phase 6 sign-off gate is resolved.

Phase 8 provides an experimental CPU Graph IR, trace, replay, serialization,
ONNX protobuf export, C ABI, C++ RAII header, and software-reference CUDA/MPS
lowering. The CUDA crate now includes an experimental low-level native driver,
buffer transfer, float32 pointwise, and sum-reduction slice; CUDA tensors,
Tensor dispatch, autograd, and GEMM remain unavailable. For exact capabilities,
setup, examples, validation, and limitations, see the
[native CUDA backend guide](./docs/backends/cuda.md).
For the dependency-ordered completion roadmap covering remaining earlier and
later work, see [RUSTORCH_REMAINING_IMPLEMENTATION_PLAN.md](./RUSTORCH_REMAINING_IMPLEMENTATION_PLAN.md).
