# PyTorch Reference Environment

Install the pinned environment with Python 3.11 or 3.12. The script runs the
Rust fixture example from the repository root and compares its output against
both pinned PyTorch results and fixed expected values:

```powershell
python -m pip install .
python tools/reference/differential.py
```

The differential script exits with:

- `0` when the pinned PyTorch and Rust results match the fixtures.
- `1` when versions are incompatible, the Rust fixture fails, or values differ.
- `2` when PyTorch is unavailable, with a machine-readable skip report.

CI reference jobs must treat status `2` as a missing required environment unless
the job explicitly labels itself as an optional local run.
