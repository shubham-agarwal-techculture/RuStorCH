# Release Process

A release is blocked unless formatting, Clippy, tests, rustdoc, dependency
audit, license inventory, reference differential tests, SBOM generation,
artifact checksum, compatibility matrix, and benchmark reports pass.

Sign release artifacts separately from source control. Never store signing
keys in the repository or ordinary environment variables.
