# RuStorCH

RuStorCH is a Rust-native deep-learning framework project based on the
[implementation specification](./PYTORCH_RUST_SYSTEM_PROMPT.md).
The repository is currently in Phase 0: it provides the workspace, engineering
contracts, compatibility metadata, reference-test harness, and CI/release
foundation. Tensor computation is intentionally not implemented until the
Phase 0 exit criteria are satisfied.

## Project status

| Area | Status |
|---|---|
| Workspace and crate boundaries | unstable |
| Tensor and CPU kernels | experimental |
| Autograd | experimental |
| Neural networks | experimental |
| Data and serialization | unsupported |
| CUDA and MPS | unsupported |
| Compiler | unsupported |
| Distributed execution | unsupported |

## Prerequisites

- Rust stable with rustfmt and Clippy.
- Python 3.11 or 3.12 for the optional pinned PyTorch reference environment.
- Optional CUDA or MPS SDKs for accelerator differential tests.

## Local build

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo build --workspace --all-targets
cargo test --workspace --no-fail-fast
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo doc --workspace --no-deps
```

GPU feature combinations require their platform SDK and should not be enabled
without that SDK.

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

Phase 1 must not begin until every Phase 0 exit criterion passes.
