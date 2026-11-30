# Contributing

## Development workflow

1. Create a focused change.
2. Run formatting and Clippy.
3. Run the workspace tests.
4. Add differential tests for behavior compared with PyTorch.
5. Update the compatibility matrix and documentation.
6. Add a benchmark or benchmark placeholder for performance-sensitive code.

## Safety rules

- Unsafe code must be minimal and documented with allocation, aliasing,
  lifetime, initialization, and synchronization invariants.
- Safe public APIs must not expose uninitialized memory or invalid aliasing.
- Unsupported operations must return an explicit error.
- Never silently change dtype, layout, shape, or device semantics.
