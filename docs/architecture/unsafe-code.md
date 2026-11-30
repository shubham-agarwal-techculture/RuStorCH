# Unsafe Code Policy

Unsafe code is limited to storage, allocation, kernel, interop, and verified
FFI boundaries.

Every unsafe block or unsafe function must document:

- Validity of pointer and reference inputs.
- Allocation and initialization state.
- Lifetime and storage ownership.
- Aliasing and mutation rules.
- Synchronization and thread-safety behavior.
- Cleanup and error behavior.

New unsafe code requires:

- A focused unit test or property test.
- A Miri or sanitizer target where applicable.
- A reviewer familiar with Rust aliasing and `Send`/`Sync` invariants.
