"""Pinned PyTorch differential smoke test for the RuStorCH reference environment."""

import json
import platform
import sys


def unavailable() -> int:
    report = {
        "status": "skip",
        "reason": "PyTorch is not installed in the active reference environment",
        "python": sys.version,
        "platform": platform.platform(),
    }
    print(json.dumps(report, indent=2))
    return 2


def main() -> int:
    try:
        import torch
        import numpy as np
    except ImportError as error:
        print(json.dumps({"status": "skip", "reason": str(error)}))
        return 2

    left = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    right = torch.tensor([[2.0, 0.0], [1.0, 2.0], [3.0, 4.0]])
    result = torch.matmul(left, right)
    expected = np.array([[13.0, 16.0], [31.0, 34.0]], dtype=np.float32)
    actual = result.numpy()

    if not np.allclose(actual, expected, rtol=1e-6, atol=1e-6):
        print(json.dumps({
            "status": "fail",
            "expected": expected.tolist(),
            "actual": actual.tolist(),
        }, indent=2))
        return 1

    report = {
        "status": "pass",
        "operation": "torch.matmul",
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "python": sys.version,
        "platform": platform.platform(),
        "shape": list(actual.shape),
        "dtype": str(result.dtype),
        "expected": expected.tolist(),
        "actual": actual.tolist(),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
