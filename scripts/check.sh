#!/usr/bin/env sh
set -eu
cargo fmt --all -- --check
cargo test --workspace --no-fail-fast
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo doc --workspace --no-deps
