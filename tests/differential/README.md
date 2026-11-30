# Differential tests

PyTorch differential tests live under `tools/reference` for Phase 0. The first
test compares a pinned 2x3 matrix multiplication against a fixed NumPy result.

Later phases must add Rust test targets that invoke or share these cases through
a reproducible machine-readable harness.
