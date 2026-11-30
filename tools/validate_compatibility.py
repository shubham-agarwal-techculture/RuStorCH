"""Lightweight Phase 0 compatibility-matrix validator."""

import pathlib
import sys


MATRIX = pathlib.Path("compatibility/matrix.yaml")
VALID_STATUSES = {"unstable", "experimental", "supported", "deprecated", "unsupported"}


def main() -> int:
    if not MATRIX.exists():
        print(f"missing {MATRIX}")
        return 1

    text = MATRIX.read_text(encoding="utf-8")
    if "schema_version: 1" not in text:
        print("compatibility matrix schema_version must be 1")
        return 1

    statuses = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("status:"):
            statuses.append(stripped.split(":", 1)[1].strip())

    invalid = sorted(set(statuses) - VALID_STATUSES)
    if invalid:
        print(f"invalid statuses: {invalid}")
        return 1
    if not statuses:
        print("compatibility matrix contains no statuses")
        return 1

    print(f"validated {MATRIX}: {len(statuses)} status entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
