# PyTorch Reference Environment

Install the pinned environment with Python 3.11 or 3.12:

```powershell
python -m pip install .
python tools/reference/differential.py
```

The differential script exits with:

- `0` when the pinned PyTorch result matches.
- `1` when the reference result differs.
- `2` when PyTorch is unavailable, with a machine-readable skip report.

CI reference jobs must treat status `2` as a missing required environment unless
the job explicitly labels itself as an optional local run.
