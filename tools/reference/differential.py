"""Validate pinned PyTorch reference fixtures for RuStorCH."""

import json
import platform
import subprocess
import sys
from pathlib import Path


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

    actual_versions = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "torch": torch.__version__.split("+", maxsplit=1)[0],
        "numpy": np.__version__,
    }
    expected_versions = {"python": ("3.11", "3.12"), "torch": "2.8.0", "numpy": "2.1.3"}
    version_errors = []
    if actual_versions["python"] not in expected_versions["python"]:
        version_errors.append(
            f"Python {actual_versions['python']} is outside "
            f"{expected_versions['python'][0]}..{expected_versions['python'][1]}"
        )
    for package in ("torch", "numpy"):
        if actual_versions[package] != expected_versions[package]:
            version_errors.append(
                f"{package} {actual_versions[package]} != {expected_versions[package]}"
            )
    if version_errors:
        print(json.dumps({
            "status": "incompatible",
            "errors": version_errors,
            "expected_versions": expected_versions,
            "actual_versions": actual_versions,
        }, indent=2))
        return 1

    repository = Path(__file__).resolve().parents[2]
    command = [
        "cargo",
        "run",
        "--quiet",
        "--package",
        "rustorch",
        "--example",
        "reference_differential",
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        )
        rust_results = json.loads(completed.stdout)
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
        print(json.dumps({
            "status": "rust_reference_failed",
            "reason": str(error),
            "stderr": getattr(error, "stderr", ""),
        }, indent=2))
        return 1

    cases = []
    left = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
    right = torch.tensor([[2.0, 0.0], [1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)

    fixtures = {
        "matmul": (torch.matmul(left, right), np.array([[13.0, 16.0], [31.0, 34.0]], dtype=np.float32)),
        "add": (left + torch.tensor([1.0, 2.0, 3.0]), np.array([[2.0, 4.0, 6.0], [5.0, 7.0, 9.0]], dtype=np.float32)),
        "sum_dim": (left.sum(dim=0), np.array([5.0, 7.0, 9.0], dtype=np.float32)),
        "softmax": (
            torch.softmax(left, dim=1),
            np.array(
                [[0.09003057, 0.24472848, 0.66524094],
                 [0.09003057, 0.24472848, 0.66524094]],
                dtype=np.float32,
            ),
        ),
    }
    for operation, (tensor, expected) in fixtures.items():
        torch_values = tensor.detach().numpy()
        if not np.allclose(torch_values, expected, rtol=1e-6, atol=1e-6):
            print(json.dumps({
                "status": "fail",
                "operation": operation,
                "expected": expected.tolist(),
                "torch_actual": torch_values.tolist(),
            }, indent=2))
            return 1
        rust_result = rust_results.get(operation)
        if (
            not isinstance(rust_result, dict)
            or rust_result.get("shape") != list(torch_values.shape)
            or not isinstance(rust_result.get("values"), list)
        ):
            print(json.dumps({
                "status": "fail",
                "operation": operation,
                "expected_shape": list(torch_values.shape),
                "rust_result": rust_result,
            }, indent=2))
            return 1
        try:
            actual = np.asarray(rust_result["values"], dtype=np.float64).reshape(
                rust_result["shape"]
            )
        except (TypeError, ValueError) as error:
            print(json.dumps({
                "status": "fail",
                "operation": operation,
                "rust_result": rust_result,
                "reason": str(error),
            }, indent=2))
            return 1
        if not np.allclose(torch_values, actual, rtol=1e-6, atol=1e-6):
            print(json.dumps({
                "status": "fail",
                "operation": operation,
                "torch_actual": torch_values.tolist(),
                "rust_actual": actual.tolist(),
            }, indent=2))
            return 1
        cases.append({
            "operation": operation,
            "shape": list(actual.shape),
            "dtype": "float64",
            "max_abs_error": float(np.max(np.abs(actual - torch_values))),
        })

    report = {
        "status": "pass",
        "operations": [case["operation"] for case in cases],
        "cases": cases,
        "torch_version": actual_versions["torch"],
        "numpy_version": actual_versions["numpy"],
        "python": sys.version,
        "platform": platform.platform(),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
