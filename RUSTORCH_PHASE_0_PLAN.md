# Phase 0 Plan: Governance, Toolchain, and Repository Foundation

## Phase Objective

Create a reproducible Rust workspace and validation system before implementing tensor storage or kernels.

At the end of Phase 0, the repository must:

- Build cleanly on the stable Rust toolchain.
- Have a documented crate structure and dependency graph.
- Have pinned local and CI reference environments.
- Include working unit, integration, doctest, property, differential, benchmark, and security targets.
- Be able to compare a real operation against pinned PyTorch.
- Publish an initial compatibility matrix and benchmark-report schema.
- Contain no implementation code that bypasses the intended safety or dispatch architecture.

This phase produces infrastructure and contracts. It does not implement core tensor operations.

## Phase Inputs

- [PYTORCH_RUST_SYSTEM_PROMPT.md](./PYTORCH_RUST_SYSTEM_PROMPT.md)
- [RUSTORCH_PHASED_PLAN.md](./RUSTORCH_PHASED_PLAN.md)
- [.gitignore](./.gitignore)

## Phase Duration and Sequencing

Use four sequential workstreams:

1. Repository and workspace.
2. Engineering contracts and public status model.
3. Pinned reference and differential environment.
4. CI, quality gates, and release templates.

Do not begin core tensor implementation until all Phase 0 exit criteria pass.

---

## 0.1 Repository Structure

### 0.1.1 Create the workspace

Create the following initial structure:

```text
rustorch/
  Cargo.toml
  rust-toolchain.toml
  deny.toml
  Makefile.toml
  README.md
  CHANGELOG.md
  CONTRIBUTING.md
  SECURITY.md
  LICENSE

  rustorch-core/
  rustorch-tensor/
  rustorch-autograd/
  rustorch-nn/
  rustorch-data/
  rustorch-optim/
  rustorch-cpu/
  rustorch-cuda/
  rustorch-mps/
  rustorch-compile/
  rustorch-distributed/
  rustorch-serialize/
  rustorch-io/
  rustorch-profiling/
  rustorch-cli/
  rustorch/

  tests/
    differential/
    integration/
    property/
    fixtures/
  benches/
  examples/
  docs/
    architecture/
    design/
  tools/
    reference/
    report/
  compatibility/
  docker/
  scripts/
  .github/workflows/
```

Crates may be added or consolidated only if the resulting dependency graph remains documented and acyclic.

### 0.1.2 Configure the workspace manifest

Define:

- The workspace package list.
- A default-members list.
- Shared Rust edition and minimum supported Rust version.
- Shared lint levels.
- Shared build profiles.
- Shared release metadata.
- Workspace dependency versions.
- Feature names and descriptions.

Use workspace inheritance for package metadata, lints, and dependency declarations where appropriate.

Recommended initial feature names:

- `std`
- `cpu`
- `cuda`
- `mps`
- `complex`
- `sparse`
- `quantized`
- `mixed_precision`
- `compile`
- `distributed`
- `serialize`
- `io`
- `profiling`
- `cli`

Do not enable GPU, distributed, or acceleration backends by default until their crates have meaningful implementations.

### 0.1.3 Create placeholder crate APIs

Each crate must contain:

- A public crate-level rustdoc page.
- A compile-only module skeleton.
- A crate-specific README.
- Unit test discovery.
- An initial status in the compatibility matrix.

The umbrella `rustorch` crate must expose only APIs that are intentionally implemented. Do not export placeholder APIs merely to suppress missing names.

### 0.1.4 Pin the toolchain

Add `rust-toolchain.toml` using a stable Rust release. Do not require nightly in the default build.

Document separately:

- Minimum supported Rust version.
- Tested stable Rust versions.
- Required VS Code and IDE settings.
- Optional CUDA and Apple SDK requirements.
- LLVM and BLAS requirements.
- Windows, Linux, and macOS shell requirements.

Rust configuration must remain compatible with stable-only builds.

### Acceptance checks

- `cargo metadata --no-deps` succeeds.
- `cargo build --workspace --all-targets` succeeds.
- `cargo test --workspace --no-fail-fast` succeeds.
- Every crate has rustdoc and test discovery.
- Every crate dependency is listed in the architecture graph.

---

## 0.2 Engineering Contracts

### 0.2.1 Error model

Create a root error type and a common result alias in `rustorch-core`.

Define categories for:

- Invalid shape.
- Invalid stride or layout.
- Dtype mismatch or unsupported dtype.
- Device mismatch or unavailable device.
- Storage or allocation failure.
- Invalid index or axis.
- Autograd graph or alias violation.
- Serialization or checksum failure.
- Unsupported operator or backend.
- Distributed process-group or collective failure.
- I/O, timeout, and cancellation failure.
- Internal invariant violation.

Error types must support:

- Stable machine-readable error codes.
- Human-readable context.
- Source-chain preservation.
- Backend/operator context.
- Shape, dtype, and device summaries when applicable.
- Non-allocating construction where practical.

Do not expose `unwrap`, `expect`, or panic as a public contract except for documented programming invariants.

### 0.2.2 Status model

Add a status model with these values:

```text
unstable
experimental
supported
deprecated
unsupported
```

Document the meaning of each status:

- `unstable`: changing behavior may occur between patches.
- `experimental`: API exists and is tested, but limited guarantees apply.
- `supported`: test, documentation, and compatibility requirements pass.
- `deprecated`: scheduled for removal.
- `unsupported`: no implementation or no correctness guarantee.

Every public API and backend capability must map to one status.

### 0.2.3 Feature contract

Each Cargo feature must define:

- What is enabled.
- Platform restrictions.
- Required system dependencies.
- Default status.
- Implied features.
- Runtime failure behavior.

Document the default feature set as CPU plus serialization-compatible tensor primitives. Do not enable proprietary or hardware-specific dependencies by default.

### 0.2.4 Safety contract

Create an unsafe-code policy in `docs/architecture/unsafe-code.md`:

- Unsafe code is prohibited in safe public APIs.
- Each unsafe block must document allocation, aliasing, lifetime, initialization, and synchronization invariants.
- Unsafe helper APIs must be private unless a documented external ABI requires public visibility.
- Unsafe code must be concentrated in storage, allocator, kernel, and FFI boundaries.
- Every unsafe block must have a corresponding safety test or Miri/ sanitizer target.
- A review checklist is required for every unsafe-code pull request.

### 0.2.5 Dispatch contract

Define initial dispatch types and keys:

- Device.
- Layout.
- Dtype.
- Backend.
- Sparse or dense flag.
- Quantized or unquantized flag.
- Autograd mode.

Specify:

- Registration priority.
- Kernel fallback behavior.
- Explicit unsupported-operation behavior.
- Validation before kernel execution.
- Out-of-place and in-place registration conventions.
- Deterministic-kernel requirements.

Do not implement fallback through Python or an existing PyTorch process.

### 0.2.6 Public API conventions

Define naming, ownership, and mutation conventions:

- Out-of-place operations return a new tensor.
- In-place operations end in `_`.
- Gradients are explicit unless a function documents otherwise.
- Device or dtype conversions are explicit.
- Shape and dtype errors return `Result`.
- Tensor constructors document allocation and initialization behavior.
- Unsupported behavior is an error, not silent fallback.

---

## 0.3 Workspace Dependency Graph

### 0.3.1 Initial crate responsibilities

Define and enforce these responsibilities:

- `rustorch-core`: dtype, device, shape, layout, storage abstraction, error model, dispatch types.
- `rustorch-tensor`: public Tensor and basic tensor metadata.
- `rustorch-autograd`: graph, engine, saved tensors, grad mode.
- `rustorch-nn`: modules, parameters, buffers, layers, losses.
- `rustorch-data`: datasets, samplers, collators, loaders.
- `rustorch-optim`: optimizers and schedulers.
- `rustorch-cpu`: CPU kernels and allocation.
- `rustorch-cuda`: optional CUDA implementation.
- `rustorch-mps`: optional MPS implementation.
- `rustorch-compile`: graph IR and lowering.
- `rustorch-distributed`: process groups and collectives.
- `rustorch-serialize`: safe model and tensor formats.
- `rustorch-io`: format adapters.
- `rustorch-profiling`: traces and counters.
- `rustorch-cli`: command-line tools.
- `rustorch`: umbrella API.

### 0.3.2 Dependency policy

No dependency may:

- Silently perform dtype coercion.
- Execute arbitrary Python code.
- Change tensor storage semantics without an adapter.
- Perform network or file access outside an I/O subsystem.
- Register hidden global runtime state.
- Reinterpret tensors as an arbitrary Python object.

Third-party dependencies require a design record containing:

- Purpose.
- License.
- Maintenance status.
- Platform support.
- Security impact.
- Whether unsafe code is exposed.
- Replacement or removal cost.

### 0.3.3 Cyclic dependency review

Prohibit cyclic crate dependencies. The initial allowed path is:

```text
core -> tensor -> cpu -> autograd -> nn -> optim
                                      -> data
                                      -> serialize
                                      -> compile
                                      -> distributed
                                      -> rustorch
```

Backend crates must implement core interfaces rather than importing the umbrella crate.

---

## 0.4 Pinned Reference Environment

### 0.4.1 Pin PyTorch

Choose and document:

- PyTorch version.
- NumPy version.
- ONNX version.
- ONNX Runtime version, if used.
- Python version.
- CUDA or CPU package variant.
- OS and architecture.

Store pinned versions in:

- A lockfile or Conda environment.
- A Dockerfile or container recipe.
- A script for local setup.
- CI environment configuration.

The test suite must report the exact reference versions used.

### 0.4.2 Differential harness

Add a test harness that executes the same operation in:

1. RuStorCH.
2. Pinned PyTorch.
3. NumPy or ONNX where relevant.

The first required differential test should be a nontrivial operation such as:

- Matrix multiplication.
- Elementwise reduction.
- A simple linear forward pass.
- Two scalar tensor values with an expected result.

The harness must define:

- Input serialization.
- Output serialization.
- Tensor dtype and layout.
- Numerical tolerances.
- Shape and stride checks.
- NaN and infinity handling.
- Runtime and environment metadata.

Do not compare printed values only. Compare tensor values and metadata from machine-readable files.

### 0.4.3 Numerical tolerance policy

Create separate tolerance profiles:

- Exact: integer, boolean, and deterministic index operations.
- Strict float: float64 and simple float32 operations.
- Relaxed float: nondeterministic or hardware-specific kernels.
- Mixed precision: float16 and bfloat16.
- Complex: real and imaginary components.
- Linear algebra: operations using vendor implementations.

Tolerance values must be explicit and documented for each test family.

### 0.4.4 Reference container

Provide a container or script that:

- Uses pinned OS packages.
- Installs pinned Python dependencies.
- Starts the reference test server or script.
- Exposes CPU and optional GPU test modes.
- Records environment metadata.
- Returns machine-readable differential output.

The container is optional for local development but required for reproducible CI unless a controlled environment provides equivalent pinning.

---

## 0.5 Test Infrastructure

### 0.5.1 Unit tests

Each crate must contain unit tests under normal Rust test discovery.

Initially cover:

- Workspace crate loading.
- Feature configuration.
- Status and compatibility data.
- Error construction and formatting.
- Reference harness configuration.
- Report serialization.

Later, every public tensor primitive must have unit tests.

### 0.5.2 Integration tests

Create integration test targets for:

- Crate boundaries.
- Umbrella API exposure.
- Reference differential tests.
- Report and benchmark generation.
- Example compilation.

### 0.5.3 Property tests

Add a property-testing dependency and initial properties for infrastructure:

- Report JSON is serializable and deserializable.
- Shape dimensions never become negative.
- Feature combinations do not create cyclic metadata.
- Status matrix entries are unique.

Tensor properties are added in Phase 1.

### 0.5.4 Differential tests

Place pinned-PyTorch tests behind an explicit feature or environment gate.

Differential tests must:

- Skip clearly with a reason if PyTorch is unavailable.
- Fail in required CI if the reference environment was expected.
- Preserve expected and actual values.
- Report shape, dtype, layout, tolerance, and backend.

Never turn an unavailable reference environment into a passing test.

### 0.5.5 Benchmark target

Create benchmark targets that produce machine-readable output even before meaningful kernels exist.

The benchmark schema must include:

- Engine name.
- Engine version.
- Commit hash.
- Rust, LLVM, OS, and CPU metadata.
- GPU metadata when applicable.
- Backend.
- Workload name.
- Dtype and shape.
- Warmup count.
- Iteration count.
- Repeated-run data.
- Median and percentile latencies.
- Throughput.
- Peak memory.
- PyTorch baseline, when available.

Phase 0 may report infrastructure benchmark stubs only. The stubs must clearly be marked as placeholders.

### 0.5.6 Fuzz targets

Create initial fuzz target shells for:

- Report deserialization.
- Configuration parsing.
- Compatibility manifest parsing.
- Shape metadata parsing.

Do not run fuzz targets against tensors until storage and shape implementations exist.

### 0.5.7 Memory-safety infrastructure

Add:

- A documented Miri policy.
- A CI job for supported crate subsets.
- Sanitizer scripts for supported platforms.
- An unsafe-code inventory.
- A requirement for reviewing new unsafe blocks.

Memory safety of future unsafe storage code is not complete merely because a build passes.

---

## 0.6 CI and Quality Gates

### 0.6.1 Pull-request workflow

The pull-request workflow must run:

- Rust formatting.
- Clippy with warnings denied for production targets.
- Default-feature workspace tests.
- Rustdoc and doctests.
- License and advisory checks.
- Secret scanning.
- Dependency review.
- Documentation link checks.
- Compatibility matrix validation.

### 0.6.2 Linux reference workflow

The Linux workflow must:

- Use the pinned toolchain.
- Start or prepare the pinned PyTorch environment.
- Run differential tests.
- Produce machine-readable test and benchmark metadata.
- Upload relevant reports as artifacts.

### 0.6.3 Platform workflows

Add separate workflows for:

- Windows CPU.
- Linux CPU.
- macOS CPU.
- Optional CUDA.
- Optional MPS.

Unsupported platform features must be skipped with explicit capability reporting rather than silently passed.

### 0.6.4 Nightly workflow

The nightly workflow must include:

- Extended property tests.
- Fuzz smoke runs.
- Long-running stability tests.
- Benchmark baseline collection.
- Dependency advisory checks.
- Differential test runs.

Nightly failures must be reported with an issue or artifact rather than silently ignored.

### 0.6.5 Release workflow

Create a release workflow skeleton that verifies:

- Clean release build.
- Release tests.
- Rustdoc generation.
- SBOM creation.
- License inventory.
- Artifact checksums.
- Optional signing.
- Compatibility matrix export.
- Benchmark report export.

Signing keys must not be stored in source or ordinary CI variables.

---

## 0.7 Dependency and Security Configuration

### 0.7.1 cargo-deny

Configure:

- License policy.
- Advisory policy.
- Duplicate-dependency policy.
- Source and registry policy.
- Banned crates where necessary.

Initial third-party dependencies should be minimal. The dependency list must be justified for each crate.

### 0.7.2 Supply-chain policy

Add:

- Dependency pinning policy.
- Update cadence.
- Advisory response procedure.
- SBOM generation.
- Provenance or signing plan.
- Secret scanning.
- License inventory.

For the initial workspace, do not include unnecessary ML, network, or image dependencies.

### 0.7.3 Safe serialization policy

Although implementation begins later, define now:

- Deserialization is deny-by-default.
- Arbitrary Rust/Python object loading is prohibited.
- Manifests must be size bounded.
- Checksum mismatch is fatal.
- Unsupported operators are explicit errors.
- Tensor allocation sizes must be validated before allocation.

---

## 0.8 Documentation and Governance

### 0.8.1 Required root documentation

Create or update:

- `README.md`: purpose, status, setup, supported platforms, and roadmap.
- `CONTRIBUTING.md`: build, test, style, and safety requirements.
- `SECURITY.md`: reporting and response policy.
- `CHANGELOG.md`: keep-a-changelog format.
- `LICENSE`: chosen repository license.
- `docs/architecture/overview.md`: crate structure and dependency graph.
- `docs/architecture/unsafe-code.md`: unsafe-code policy.
- `docs/benchmarks/methodology.md`: benchmark rules.
- `docs/release/process.md`: release and signing process.

### 0.8.2 Compatibility matrix

Create a machine-readable matrix, for example:

```yaml
schema_version: 1
api:
  tensor:
    status: unstable
    operations:
      add:
        status: unsupported
  autograd:
    status: unsupported
backends:
  cpu:
    status: unstable
  cuda:
    status: unsupported
  mps:
    status: unsupported
```

The matrix must be validated in CI. Public APIs may not change status without an updated matrix entry and test evidence.

### 0.8.3 Benchmark report template

Define JSON and HTML report templates with:

- Schema version.
- Environment.
- Engine identity.
- Commit.
- Workload.
- Samples.
- Statistics.
- Reference comparison.
- Warnings and confidence indicators.

All benchmark reports must be unambiguous about whether a result is a placeholder.

### 0.8.4 Milestone report template

Every workstream ends with a report containing:

- Files changed.
- Implemented capabilities.
- Tests added and run.
- Benchmark or smoke-test results.
- Differential environment details.
- Known limitations.
- Security findings.
- Next actions.

---

## 0.9 Initial Implementation Tasks

Execute in this order:

### Task 1: Repository skeleton

- Create workspace and all crate directories.
- Add manifests and status metadata.
- Add root documentation.
- Run formatting and workspace builds.

### Task 2: Toolchain and lint policy

- Pin stable Rust.
- Configure Clippy and rustfmt.
- Configure profiles and minimum Rust version.
- Add local validation scripts.

### Task 3: Core type and error stubs

- Add only foundational types needed for infrastructure.
- Add root error and context types.
- Add status and feature metadata types.
- Add no tensor implementation yet.

### Task 4: Reference environment

- Pin Python, PyTorch, NumPy, and ONNX packages.
- Add setup script or container.
- Capture environment metadata.
- Add one differential smoke test.

### Task 5: Report and compatibility schemas

- Add compatibility matrix parser or validator.
- Add benchmark report JSON types.
- Add report serialization tests.
- Add report HTML or Markdown generation stub.

### Task 6: CI configuration

- Add formatting and lint workflow.
- Add test workflows.
- Add differential workflow.
- Add security and advisory workflows.
- Add benchmark artifact collection.

### Task 7: Repository validation

- Run clean checkout build.
- Run tests and rustdoc.
- Run cargo-deny.
- Run differential smoke test.
- Produce the first milestone report.

---

## 0.10 Recommended File Additions

Required first-pass files:

```text
rust-toolchain.toml
Cargo.toml
deny.toml
clippy.toml
rustfmt.toml
CHANGELOG.md
CONTRIBUTING.md
SECURITY.md
README.md
.github/workflows/pr.yml
.github/workflows/reference.yml
.github/workflows/nightly.yml
.github/workflows/release.yml
docker/reference.Dockerfile
tools/reference/pyproject.toml
tools/reference/differential.py
compatibility/matrix.yaml
docs/architecture/overview.md
docs/architecture/unsafe-code.md
docs/benchmarks/methodology.md
docs/release/process.md
scripts/check.sh
scripts/check.ps1
scripts/setup_reference.sh
scripts/setup_reference.ps1
```

Use a PowerShell script for Windows setup and a POSIX script for Linux/macOS setup.

---

## 0.11 Validation Commands

The exact script names may differ, but local validation must cover:

```text
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features --no-fail-fast
cargo test --workspace --doc
cargo deny check
cargo metadata --no-deps
cargo doc --workspace --no-deps
```

Do not run `--all-features` for a GPU environment that lacks the required SDK. The CI policy must separate supported feature combinations from unavailable hardware.

The differential smoke test must use a reproducible command documented in `tools/reference`.

---

## 0.12 Phase 0 Exit Criteria

Phase 0 is complete only when all of the following are true:

- [ ] A clean checkout builds on the pinned stable Rust toolchain.
- [ ] The workspace contains all planned crates or documented replacements.
- [ ] Crate responsibilities and dependency direction are documented.
- [ ] Rust, Clippy, rustfmt, rustdoc, and test targets pass.
- [ ] Cargo advisories and licenses are configured and passing or explicitly remediated.
- [ ] Public API status labels and compatibility schema exist.
- [ ] Unsafe-code policy and review requirements exist.
- [ ] Pinned PyTorch and NumPy environments can start reproducibly.
- [ ] One nontrivial operation can be compared between RuStorCH infrastructure and PyTorch.
- [ ] Differential tests report shape, dtype, metadata, tolerance, and environment.
- [ ] Benchmark JSON and report templates exist.
- [ ] Linux, Windows, macOS, and optional accelerator CI strategy is documented.
- [ ] CI can format, lint, test, document, scan, and collect artifacts.
- [ ] `.gitignore` prevents generated targets, reports, datasets, models, and secrets.
- [ ] The compatibility matrix validates in CI.
- [ ] Unsupported APIs are not claimed or exposed accidentally.
- [ ] A Phase 0 milestone report is complete.

## Phase 0 Sign-Off

The sign-off report must contain:

- Toolchain and platform details.
- Workspace build status.
- Crate inventory.
- Dependency graph.
- Security and advisory status.
- Reference environment versions.
- Differential smoke-test result.
- Benchmark schema state.
- CI job state.
- Known limitations.
- Approval to proceed to Phase 1.

If any mandatory exit criterion is not met, Phase 0 remains incomplete. Phase 1 work must not start.
