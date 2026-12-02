# Benchmark Methodology

Benchmarks are not valid until they include a pinned commit and environment,
warmups, repeated runs, output validation, and variance or percentile data.

Every report must identify the engine, Rust and LLVM versions, operating system,
CPU or accelerator, memory and topology, workload, shape, dtype, and backend.

PyTorch comparisons require the pinned reference environment and identical
hardware. Placeholder records must be clearly marked as placeholders.

## Phase 6 backend reports

Backend benchmark reports must also identify:

- CPU thread count and parallel-work threshold;
- CPU buffer-pool retained-byte limit;
- SIMD or BLAS implementation used, or an explicit portable-loop fallback;
- backend feature flags;
- CUDA SDK/runtime and driver versions, or explicit unavailable status;
- MPS/macOS/Apple hardware versions, or explicit unavailable status;
- tensor stride, offset, dtype, shape, and copy direction;
- median and percentile latency or throughput;
- max absolute and relative differential error against a CPU reference.
