# ONNX Import and Export: Design and Implementation Plan

## Status and scope

The exporter currently emits a bounded ModelProto subset for the graph IR,
including common arithmetic, matrix operations, transpose, reductions, ReLU,
Exp, Log, Sqrt, Tanh, and Reshape. Float32/float64 constant initializers and an
int64 Reshape shape initializer are supported. General import, broad dtype
initializers, comprehensive metadata validation, and runtime differential
coverage remain incomplete.

## Design contract

- Treat ONNX as a versioned external format, not a string or ad-hoc protobuf
  approximation.
- Pin and report ONNX IR/opset versions.
- Maintain an explicit operator/type/attribute support table.
- Validate protobuf structure, names, references, shapes, dtypes, attributes,
  and resource limits before execution.
- Reject unsupported operators and custom domains with clear typed errors.
- Do not silently coerce data types, layouts, broadcasting, or opset semantics.

## Proposed architecture

- Use generated ONNX protobuf types or a tested protobuf layer rather than
  hand-encoding each field indefinitely.
- Add normalized internal import/export representations for nodes, attributes,
  tensor initializers, symbolic dimensions, and opset imports.
- Keep conversion from ONNX to `Graph` separate from graph execution.
- Maintain a versioned operator registry containing schema version, arity,
  attribute rules, dtype rules, shape inference, exporter mapping, and runtime
  support.
- Preserve unsupported ONNX metadata when safe, or reject it explicitly; never
  drop semantic attributes silently.

## Implementation phases

### O1. Specification and validation

- Select supported ONNX IR and opset ranges.
- Add protobuf decoding limits, nesting/size limits, duplicate-name checks,
  initializer limits, and external-data policy.
- Validate graph input/output/value references and topological ordering.
- Add malformed protobuf, unknown field/domain, and resource-exhaustion tests.

### O2. Export completeness for supported graph ops

- Export every supported `GraphOp` with correct ONNX inputs and attributes.
- Add initializers for supported tensor dtypes with exact storage encoding.
- Implement consistent opset-specific reduction, reshape, transpose, and
  broadcasting semantics.
- Emit model metadata, producer identity, opset imports, and value information.
- Run ONNX checker on generated models in CI.

### O3. Import allowlist

- Import a small documented operator subset first: constants, elementwise
  arithmetic, matrix multiply, ReLU, common unary ops, transpose, reshape, and
  reductions.
- Convert ONNX tensor types and shapes with explicit unsupported cases for
  symbolic dimensions or external data not yet supported.
- Preserve node names/annotations for diagnostics.
- Round-trip imported graphs through internal validation and export.

### O4. Differential runtime coverage

- Run ONNX Runtime and RuStorCH on the same fixtures.
- Compare output shapes, dtypes, and values with dtype-appropriate tolerances.
- Include scalar, empty, broadcast, non-contiguous, and boundary cases where
  the graph IR supports them.
- Track each operator/opset/dtype result in a machine-readable support report.

### O5. Release criteria

- Test every claimed operator in checker and runtime suites.
- Pin ONNX and ONNX Runtime versions in reproducible CI.
- Publish unsupported operator/domain and dtype tables.
- Version importer/exporter behavior and add compatibility tests for upgrades.

## Acceptance criteria

- Generated models pass the pinned ONNX checker.
- Imported allowlisted models pass structural validation and runtime
  differential tests.
- Unsupported graphs fail with operator, node, domain, and opset context.
- No test relies only on protobuf byte presence; tests verify decoded model
  structure and executed outputs.

## Current graph mapping and file touchpoints

The graph IR and exporter are in `rustorch-compile/src/lib.rs`. The current
`GraphOp` set is Add, Sub, Mul, Div, MatMul, Transpose, Reshape, Relu, Neg,
Sum/ReduceSum, Exp, Log, Sqrt, and Tanh. New enum variants must be appended or
assigned stable explicit IDs: graph serialization currently records operation
IDs, so reordering variants would break stored graphs.

The existing export example is
`rustorch-compile/examples/export_onnx.rs`; it is checked with ONNX 1.18 when
that validation package is available. `Graph::value_metadata`,
`infer_node_value`, `encode_graph`, `decode_graph`, `onnx_node`,
`onnx_initializer`, and `export_onnx_protobuf` are the key conversion
boundaries. Keep ONNX runtime dependencies in validation tooling, not in the
default library dependency graph.

## Operator registration checklist

For each newly claimed `(operator, opset, dtype)` combination, record:

1. ONNX schema name and supported opset range;
2. exact input/output arity and optional input rules;
3. required/optional attributes and defaults;
4. dtype constraints and promotion behavior;
5. static shape inference and shape error rules;
6. runtime implementation and numerical tolerances;
7. exporter encoding and importer mapping;
8. checker and ONNX Runtime differential fixture.

The support report must be generated from this registry rather than maintained
as an unrelated handwritten list.

## Protobuf/import design decisions

- Pin an ONNX IR version and opset (initially 13 as used by the current
  exporter); add another opset only with version-specific schema tests.
- Evaluate generated protobuf code versus a maintained Rust ONNX crate. The
  selected dependency must not force ONNX into CPU-only runtime users who only
  need graph execution.
- Set limits for model bytes, graph nodes, tensor elements, dimensions, string
  sizes, external-data files, and nested attributes before allocating.
- Reject unknown domains and unsupported custom ops unless explicitly allowed.
- Preserve symbolic dimensions as symbols or reject them. Never substitute 1 or
  another success-shaped concrete size.
- For import, preserve node names and source metadata so errors identify the
  original node.
- For export, ensure generated initializer/value names are unique and
  deterministically derived.

## Concrete staged operator rollout

1. Audit every existing `GraphOp`: fill exporter/importer shape/type checks and
   external checker fixtures.
2. Add common neural operators with well-defined schemas: Sigmoid, Softmax,
   and Clip, each with opset-aware attributes.
3. Add shape/indexing ops only after static shape inference is formalized.
4. Add convolution only after graph IR has typed stride/padding/dilation/group
   attributes and CPU replay can match ONNX semantics.
5. Add import allowlist one operator at a time; do not claim “ONNX import” from
   a parser that only supports the exporter’s own graphs.
6. Add additional initializer dtypes only when their tensor encoding and
   runtime storage are implemented; return a typed error otherwise.

## Validation fixtures

- Tiny models per operator with exact expected node types, attributes, and
  value-info shapes.
- Reshape models for zero dimensions, scalar targets, rank changes, invalid
  element counts, and int64 shape initializer encoding.
- MatMul/Add broadcasting and dtype mismatch cases.
- Unknown opset/domain, duplicate names, missing values, invalid attributes,
  malformed tensors, external data, and over-limit models.
- For each import/export pair, checker validation plus ONNX Runtime output
  comparison against the same Rust graph and fixed expected values.
