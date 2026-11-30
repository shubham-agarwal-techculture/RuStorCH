# Security Policy

Report suspected vulnerabilities privately to the repository maintainer.
Include affected versions, reproduction steps, impact, and a minimal proof of
concept. Do not publish sensitive details before a fix is available.

Serialization must be deny-by-default. Arbitrary Rust or Python object loading
is prohibited. Deserializers must validate manifests, offsets, sizes, ranks,
operators, and checksums before allocation or execution.
