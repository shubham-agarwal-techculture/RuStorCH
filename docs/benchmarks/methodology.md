# Benchmark Methodology

Benchmarks are not valid until they include a pinned commit and environment,
warmups, repeated runs, output validation, and variance or percentile data.

Every report must identify the engine, Rust and LLVM versions, operating system,
CPU or accelerator, memory and topology, workload, shape, dtype, and backend.

PyTorch comparisons require the pinned reference environment and identical
hardware. Placeholder records must be clearly marked as placeholders.
