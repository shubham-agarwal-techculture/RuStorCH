# Phase 4 Plan: Neural Network Modules and Optimizers

## Phase Objective

Convert the Tensor and autograd foundations into a practical CPU training
framework with reusable modules, parameters, buffers, loss functions,
optimizers, schedulers, hooks, and state handling.

Phase 4 must deliver:

- a `Module` abstraction;
- parameter and buffer containers;
- named parameter traversal;
- nested module registration;
- train/eval state propagation;
- state-dict export/import;
- parameter freezing and dtype conversion;
- module hooks;
- sequential/container modules;
- weight initializers;
- Linear, embedding, activations, dropout, normalization, convolution,
  pooling, recurrent, and attention primitives;
- stable loss functions;
- SGD, Adam, AdamW, RMSprop, and a custom optimizer API;
- learning-rate schedulers;
- gradient clipping;
- optimizer state save/restore;
- end-to-end CPU training and evaluation examples.

Phase 4 does not implement data loaders, serialization formats, distributed
training, CUDA/MPS training, compiler integration, sparse modules, or
quantization. It may define interfaces consumed by later phases.

## Phase Inputs

- [RUSTORCH_PHASE_3_MILESTONE.md](./RUSTORCH_PHASE_3_MILESTONE.md)
- [RUSTORCH_PHASE_3_PLAN.md](./RUSTORCH_PHASE_3_PLAN.md)
- [RUSTORCH_PHASED_PLAN.md](./RUSTORCH_PHASED_PLAN.md)
- [PYTORCH_RUST_SYSTEM_PROMPT.md](./PYTORCH_RUST_SYSTEM_PROMPT.md)

Before implementation begins, account for these constraints:

- autograd is experimental;
- repeated/retain-graph backward is incomplete;
- higher-order gradients are incomplete;
- cat/where/transpose/view backward may be incomplete;
- matrix multiplication is limited to vector and 2D matrix operations;
- convolution and batched GEMM are not implemented;
- data loaders and safe checkpoint formats are incomplete;
- module state dicts cannot rely on Phase 5 serialization yet.

Every unsupported module or gradient path must be explicit.

---

## 1. Scope and Exit State

### 1.1 Required outcomes

At the end of Phase 4, RuStorCH should support:

- a module trait or equivalent typed model abstraction;
- parameters and buffers;
- named module traversal;
- `train` and `eval`;
- state dictionary export/import;
- parameter freezing;
- module hooks;
- Linear and embedding modules;
- common activations;
- dropout and basic normalization;
- basic convolution and pooling;
- basic recurrent modules;
- common loss functions;
- SGD and Adam/AdamW;
- learning-rate schedulers;
- gradient clipping;
- optimizer state save/restore;
- CPU training and evaluation examples.

### 1.2 Minimum implementation surface

#### Neural modules

- `Linear`;
- `Embedding`;
- `ReLU`;
- `LeakyReLU`;
- `GELU`;
- `SiLU`;
- `Sigmoid`;
- `Tanh`;
- `Softmax`;
- `LogSoftmax`;
- `Dropout`;
- `BatchNorm1d` or a clearly bounded equivalent;
- `LayerNorm`;
- `Conv1d`;
- `Conv2d`;
- `ConvTranspose` only if kernels support it;
- `MaxPool1d/2d`;
- `AvgPool1d/2d`;
- `RNN`;
- `GRU`;
- `LSTM`;
- `MultiheadAttention`;
- `TransformerEncoder/Decoder` only where practical.

#### Loss functions

- MSE;
- L1;
- cross entropy;
- NLL;
- BCE;
- BCE with logits;
- KL divergence;
- CTE/CTC only after convolution/recurrent alignment support;
- hinge and triplet ranking losses.

#### Optimizers

- SGD;
- SGD with momentum;
- Adam;
- AdamW;
- RMSprop;
- Adagrad;
- Adadelta;
- custom optimizer interface.

#### Scheduler

- step;
- multistep;
- exponential;
- cosine;
- plateau;
- linear warmup;
- lambda.

### 1.3 Explicitly deferred outcomes

Do not claim support for:

- complete convolution 3D;
- flash attention;
- complete RNN backends;
- distributed optimizers;
- mixed-precision optimizers;
- sparse gradients;
- quantized modules;
- fused optimizers;
- foreach modes;
- full Transformer parity;
- lazy modules unless safely implemented;
- Phase 5 serialization formats.

---

## 2. Module Architecture

### 2.1 Module trait

Provide a Module or equivalent trait with:

- `forward`;
- `parameters`;
- `named_parameters`;
- `buffers`;
- `named_buffers`;
- `modules`;
- `named_modules`;
- `train`;
- `eval`;
- `is_training`;
- `to_device`;
- `to_dtype`;
- `state_dict`;
- `load_state_dict`;
- `zero_grad`;
- `freeze`/`unfreeze`.

The trait must remain object-safe or provide an explicit, documented
alternative.

### 2.2 Forward API

Define how modules accept:

- a single tensor;
- multiple tensor inputs;
- keyword-like options;
- variable argument lists;
- tuple and sequence outputs.

Avoid `Box<dyn Any>` as the public normal forwarding mechanism.

### 2.3 Parameter representation

Implement `Parameter` as:

- a Tensor value;
- requires-grad true by default;
- named in a module;
- freeze/unfreeze support;
- dtype and shape metadata;
- shared-parameter identity;
- state-dict key ownership.

Parameter updates must preserve identity and avoid replacing a parameter with
an unrelated tensor.

### 2.4 Buffer representation

Implement `Buffer` for:

- moving-average state;
- normalizer state;
- dropout RNG state;
- static lookup values;
- tensor constants.

Buffers must:

- follow module dtype/device conversion;
- participate in state dict export;
- not require gradients by default;
- preserve train/eval semantics.

### 2.5 Module registration

Submodules must register in declaration order and expose:

- stable names;
- nested names;
- duplicate/shared module names;
- parameter sharing;
- cycle detection;
- duplicate parameter detection;
- missing/unused submodule diagnostics.

### 2.5 Mode propagation

Train/eval must recursively propagate through:

- sequential containers;
- module lists/dicts;
- custom modules;
- shared submodules;
- inactive branches.

The mode must affect dropout and normalization behavior.

---

## 3. Containers

### 3.1 Sequential

Implement:

- forward chaining;
- named or indexed module names;
- parameter traversal;
- state dict traversal;
- train/eval propagation;
- module insertion/removal.

### 3.2 ModuleList

Implement:

- indexed module storage;
- append/push;
- iteration;
- parameter traversal;
- state dict names.

### 3.3 ModuleDict

Implement:

- named string keys;
- stable key validation;
- insertion/removal;
- iteration;
- state dict names.

### 3.4 Parameter containers

Implement if practical:

- `ParameterList`;
- `ParameterDict`;
- parameter sharing;
- duplicate ownership diagnostics.

If parameter containers are deferred, mark them unsupported in the matrix.

---

## 4. Initializers

### 4.1 Initializer API

Provide:

- fill/uniform;
- normal;
- constant;
- ones;
- zeros;
- Xavier uniform;
- Xavier normal;
- Kaiming uniform;
- Kaiming normal;
- orthogonal;
- sparse initialization if practical.

### 4.2 Shape-aware initialization

Compute fan-in/fan-out for:

- linear;
- embedding;
- convolution;
- recurrent modules.

Reject unsupported shapes.

### 4.3 Reproducibility

Use:

- explicit CPU generator;
- optional module seeding;
- global seed binding;
- deterministic repeat behavior;
- state-dict reproducibility.

Initializers must not mutate parameters through grad-enabled graph operations.

---

## 5. Core Layers

### 5.1 Linear

Implement:

- weight shape `[out_features, in_features]`;
- optional bias;
- 2D and batched input if supported;
- forward matmul/add;
- backward through matmul and add;
- Xavier/Kaiming initialization;
- state dict keys.

If batched matmul is unsupported, reject rank higher than 2 clearly.

### 5.2 Embedding

Implement:

- integer index validation;
- vocabulary range;
- padding index;
- max norm;
- scale grad by frequency if practical;
- sparse gradients remain unsupported.

The forward implementation depends on gather/index implementation.

### 5.3 ReLU family

Implement:

- ReLU;
- ReLU6;
- LeakyReLU;
- ELU;
- GELU;
- SiLU;
- sigmoid;
- tanh;
- softplus.

Each activation must have:

- forward values;
- backward gradients;
- no-learnable parameters;
- dtype behavior;
- train/eval parity.

### 5.4 Softmax

Implement:

- softmax;
- log-softmax;
- stable dimension handling;
- dtype behavior;
- backward from Phase 3 or explicit unsupported status.

### 5.5 Dropout

Implement:

- dropout in train mode;
- identity in eval mode;
- deterministic seed/state;
- 1D/2D/3D shape support;
- in-place/out-of-place policy;
- RNG state in state dict if practical.

### 5.6 Layer Normalization

Implement:

- normalized shape;
- gamma/beta;
- epsilon;
- reduction over normalized dimensions;
- backward.

### 5.7 Batch Normalization

For a bounded implementation:

- 1D input/feature support;
- running mean/variance;
- gamma/beta;
- epsilon;
- momentum;
- train mode;
- eval mode;
- state dict buffers;
- backward.

Defer 2D/3D/complex variants unless kernels exist.

---

## 6. Convolution and Pooling

Phase 4 may implement convolution only if the tensor operation substrate has
unfold/fold, correlation, or an explicit kernel implementation.

### 6.1 Conv1d

Implement:

- weight `[out_channels, in_channels/groups, kernel]`;
- bias;
- stride;
- padding;
- dilation;
- groups;
- shape validation;
- forward.

### 6.2 Conv2d

Implement:

- weight `[out_channels, in_channels/groups, kh, kw]`;
- bias;
- stride and padding pairs;
- dilation;
- groups;
- forward;
- backward through convolution or unfold.

### 6.3 ConvTranspose

Defer until forward/ backward shape semantics are complete.

### 6.4 Pooling

Implement:

- max pool;
- average pool;
- adaptive average pool;
- ceil mode;
- count_include_pad;
- shape validation.

### 6.5 Padding and unfold/fold

Implement if practical:

- zero/constant/reflect padding;
- unfold;
- fold;
- pooling index tracking.

Backward for pooling must route gradients back to input positions.

---

## 7. Recurrent Modules

Phase 4 should implement only CPU-recursive or loop-based implementations
unless a fused kernel is available.

### 7.1 RNN

Implement:

- basic tanh/relu RNN;
- single/multi-layer;
- bidirectional flag;
- batch-first option;
- hidden state;
- packed sequences remain unsupported.

### 7.2 GRU

Implement:

- reset and update gates;
- hidden candidate;
- multi-layer;
- bidirectional;
- batch-first.

### 7.3 LSTM

Implement:

- input/forget/output gates;
- cell state;
- hidden state;
- multi-layer;
- bidirectional;
- bidirectional state.

### 7.4 Backward

Use unrolled graph operations if:

- graph construction is bounded;
- retain graph behavior is complete;
- in-place hidden-state mutation is rejected.

Defer fused recurrent kernels.

---

## 8. Attention and Transformer

### 8.1 Minimum attention

Implement:

- scaled dot-product attention;
- causal mask;
- padding mask;
- stable softmax;
- output reshaping.

### 8.2 MultiheadAttention

Implement:

- in/out projection;
- query/key/value;
- head split;
- attention mask;
- output projection;
- dropout.

### 8.3 Transformer blocks

Defer encoder/decoder stacks until:

- layer norm;
- linear;
- attention;
- residual add;
- dropout;
- shape and mask semantics are complete.

Then implement bounded:

- `TransformerEncoderLayer`;
- `TransformerDecoderLayer`;
- encoder/decoder containers.

---

## 9. Loss Functions

### 9.1 Loss API

Implement common reduction modes:

- mean;
- sum;
- none.

Loss functions must return:

- a differentiable Tensor;
- reduction shape according to mode;
- explicit dtype behavior;
- invalid-shape errors;
- ignore-index behavior if supported.

### 9.2 MSE

Implement:

- broadcast behavior;
- mean/sum/none;
- gradient through subtraction and square.

### 9.3 L1

Implement:

- absolute difference;
- mean/sum/none;
- zero-gradient at zero if defined.

### 9.4 Cross entropy

Implement:

- logits and class index form;
- stable log-softmax;
- ignore index;
- class weights if practical;
- label smoothing if practical.

### 9.5 NLL

Implement:

- log-probabilities;
- class index gathering;
- mean/sum/none;
- ignore index.

### 9.6 BCE

Implement:

- probability form;
- stable BCE-with-logits;
- broadcast behavior;
- mean/sum/none.

### 9.7 KL and ranking losses

Implement after stable core losses:

- KL divergence;
- hinge;
- triplet margin;
- margin ranking;
- cosine embedding.

CTC is deferred until sequence alignment and sum/argmax semantics are complete.

---

## 10. Parameter and Gradient Handling

### 10.1 Zero gradients

Implement:

- `zero_grad(set_to_none)`;
- recursive traversal;
- parameter-only traversal;
- retain other module buffers;
- repeated call behavior.

### 10.2 Freeze/unfreeze

Implement:

- parameter requires-grad false;
- recursive module freezing;
- optimizer exclusion;
- thawing;
- state dict parameter preservation.

### 10.3 Gradient clipping

Implement:

- global norm;
- per-tensor norm;
- max value;
- error handling;
- no-grad updates;
- gradient dtype.

### 10.4 Gradient validation

Before an optimizer step:

- reject missing gradients if policy requires;
- reject dtype mismatch;
- reject shape mismatch;
- reject NaN/inf if configured;
- support sparse gradient rejection.

---

## 11. Optimizers

### 11.1 Optimizer API

Provide:

- parameter groups;
- learning-rate access;
- weight decay;
- state dictionary;
- load state dictionary;
- step;
- zero-grad;
- closure support.

No optimizer may mutate parameters with grad-enabled operations.

### 11.2 SGD

Implement:

- momentum;
- dampening;
- weight decay;
- nesterov;
- foreach and sparse modes remain unsupported.

### 11.3 Adam

Implement:

- first moment;
- second moment;
- bias correction;
- epsilon;
- weight decay;
- AMSGrad if practical;
- state.

### 11.4 AdamW

Implement:

- decoupled weight decay;
- Adam moments;
- bias correction;
- state.

### 11.5 RMSprop

Implement:

- first moment or centered variance;
- alpha;
- momentum;
- epsilon;
- weight decay;
- state.

### 11.6 Adagrad

Implement:

- accumulated squared gradients;
- epsilon;
- initial accumulator;
- weight decay;
- sparse rejection.

### 11.7 Adadelta

Implement:

- average squared gradient;
- average squared update;
- rho;
- epsilon;
- weight decay.

### 11.8 Param groups

Support:

- per-group learning rate;
- per-group weight decay;
- per-group optimizer options;
- adding/removing groups;
- state key stability.

### 11.9 Optimizer state

Store:

- moments;
- step;
- accumulator;
- learning rate;
- per-parameter state.

State loading must validate:

- parameter count;
- parameter shape;
- parameter dtype;
- expected state keys;
- duplicate/missing groups.

---

## 12. Learning-Rate Schedulers

### 12.1 Scheduler API

Provide:

- step/epoch control;
- last epoch;
- base and current learning rates;
- state dict;
- load state dict;
- optimizer binding.

Scheduler behavior must not mutate parameter gradients.

### 12.2 Step schedulers

Implement:

- StepLR;
- MultiStepLR;
- ExponentialLR;
- CosineAnnealingLR;
- LambdaLR;
- Linear warmup;
- ReduceLROnPlateau.

For Phase 4, plateau and one-cycle may be deferred if infrastructure is absent.

---

## 13. State Dict

### 13.1 Export

Create a map-like state dict containing:

- parameter tensors;
- module buffers;
- stable names;
- metadata.

Do not claim safe serialization; state dict export is in-memory in Phase 4.

### 13.2 Import

Implement:

- exact loading;
- strict loading;
- missing-key report;
- unexpected-key report;
- shape mismatch report;
- dtype mismatch policy;
- name remapping policy.

### 13.3 Optimizer state

Implement in-memory state dict for:

- moments;
- accumulators;
- step;
- param groups.

Disk serialization belongs to Phase 5.

### 13.4 Parameter sharing

State dict export must not duplicate shared parameter values incorrectly.
Loading must restore shared parameter identity.

---

## 14. Hooks

### 14.1 Forward hooks

Implement:

- register pre-forward;
- register post-forward;
- hook removal;
- hook count;
- output replacement.

### 14.2 Backward hooks

Implement only as far as autograd hooks allow:

- tensor hook binding;
- gradient replacement;
- hook removal;
- leaf/non-leaf support.

Explicitly defer module full backward hooks until autograd behavior is complete.

---

## 15. CPU Training Verification

### 15.1 Linear classifier

Train a simple model:

```text
Linear(input_features, hidden_features)
ReLU
Linear(hidden_features, classes)
MSE or cross entropy
SGD/Adam
```

Phase 4 may use manual batches until Phase 5 data loading exists.

### 15.2 Convergence

Add tests that:

- start with deterministic weights;
- use a fixed dataset;
- run enough iterations;
- loss decreases;
- gradients are finite;
- parameters update;
- evaluation mode changes behavior.

### 15.3 Optimizer tests

Compare optimizer state and updates against fixed values and pinned PyTorch:

- SGD momentum;
- Adam;
- AdamW;
- RMSprop;
- Adagrad;
- Adadelta.

### 15.4 State dict tests

Verify:

- export and load exact parameters;
- strict missing key;
- strict unexpected key;
- shape mismatch;
- dtype mismatch;
- shared parameter identity;
- optimizer state round trip.

---

## 16. Testing and Property Matrix

### 16.1 Unit tests

- module metadata;
- parameter traversal;
- buffer traversal;
- train/eval propagation;
- Linear forward/backward;
- activations;
- dropout;
- normalizers;
- convolution and pooling;
- recurrent shape;
- attention shape;
- losses;
- optimizer updates;
- scheduler updates;
- state dict.

### 16.2 Property tests

- shape and rank preservation;
- parameter count;
- named parameter uniqueness;
- state dict key uniqueness;
- zero-grad all parameters;
- freeze and unfreeze;
- optimizer parameter shape;
- scheduler learning-rate bounds;
- loss reduction shape.

### 16.3 Differential tests

Compare against pinned PyTorch for:

- Linear;
- SGD;
- Adam;
- AdamW;
- MSE;
- L1;
- cross entropy;
- layer norm;
- dropout with fixed seed;
- Conv1d/2d if implemented;
- max/average pool;
- basic RNN/GRU/LSTM if implemented.

### 16.4 Failure tests

- missing parameters;
- unexpected state keys;
- dtype mismatch;
- shape mismatch;
- invalid dimensions;
- invalid pooling kernel;
- invalid convolution groups;
- invalid LR;
- invalid scheduler state;
- optimizer state mismatch;
- sparse gradient rejection.

---

## 17. Benchmarks

Add benchmarks for:

- Linear forward/backward;
- Adam/SGD updates;
- activation throughput;
- dropout;
- normalization;
- convolution/pooling;
- recurrent iteration;
- attention;
- state dict export/import;
- training step throughput.

Benchmark reports must include:

- batch size;
- input shape;
- dtype;
- device;
- model shape;
- optimizer;
- warmup;
- median and percentiles;
- memory;
- loss/parameter validation;
- PyTorch baseline.

No benchmark may claim parity without pinned PyTorch and identical hardware.

---

## 18. Documentation

Create:

- module authoring guide;
- parameter/buffer guide;
- state dict guide;
- initializer guide;
- layer reference;
- loss guide;
- optimizer guide;
- scheduler guide;
- gradient-clipping guide;
- CPU training example;
- migration guide from PyTorch;
- compatibility matrix.

Every module must document:

- input shape;
- output shape;
- parameters;
- buffers;
- dtype;
- device;
- train/eval behavior;
- gradients;
- unsupported combinations.

---

## 19. Implementation Slices

### Slice 4.1: Module core

- Module trait;
- Parameter;
- Buffer;
- named traversal;
- train/eval;
- hooks;
- Sequential containers.

### Slice 4.2: Initializers and core layers

- initializers;
- Linear;
- Embedding;
- activations;
- dropout;
- softmax;
- layer norm.

### Slice 4.3: Convolution and pooling

- Conv1d/2d;
- padding/unfold;
- pool operations;
- backward rules;
- shape validation.

### Slice 4.4: Loss functions

- MSE;
- L1;
- BCE;
- cross entropy;
- NLL;
- KL/ranking subset.

### Slice 4.5: Optimizers

- SGD;
- Adam;
- AdamW;
- RMSprop;
- Adagrad;
- Adadelta;
- param groups;
- clipping.

### Slice 4.6: Schedulers and state

- scheduler API;
- core schedulers;
- state dict;
- strict loading;
- optimizer state.

### Slice 4.7: Recurrent/attention subset

- RNN/GRU/LSTM;
- attention;
- optional Transformer blocks;
- shape and gradient tests.

### Slice 4.8: Verification

- differential tests;
- training loop;
- state round trips;
- benchmark smoke tests;
- compatibility update;
- milestone report.

---

## 20. CI and Quality Gates

Before merging Phase 4:

- `cargo fmt --all -- --check`;
- `cargo test --workspace --all-features --no-fail-fast`;
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`;
- `cargo doc --workspace --no-deps`;
- `cargo-deny check`;
- compatibility matrix validation;
- differential tests;
- state dict round-trip tests;
- optimizer state tests;
- CPU training convergence test;
- gradcheck for differentiable modules;
- benchmark smoke tests.

---

## 21. Compatibility Matrix

Update `compatibility/matrix.yaml` with:

- module and container statuses;
- parameter/buffer statuses;
- train/eval status;
- state dict status;
- each layer status;
- each activation status;
- loss statuses;
- optimizer statuses;
- scheduler statuses;
- dtype/layout/device support;
- backward support;
- in-place and sparse gradient support.

Mark `supported` only after:

- unit tests;
- differential tests;
- gradcheck;
- state dict tests;
- documentation;
- benchmark or bounded smoke coverage.

---

## 22. Phase 4 Exit Criteria

Phase 4 is complete only when:

- [ ] Module trait exposes forward and parameter traversal.
- [ ] Parameter/buffer containers support named traversal.
- [ ] Train/eval propagation works recursively.
- [ ] State dict export/import passes strict and shape-mismatch tests.
- [ ] Sequential and ModuleList/Dict containers work.
- [ ] Linear and embedding modules have gradients.
- [ ] Common activations and dropout have forward/eval behavior.
- [ ] LayerNorm and a bounded BatchNorm implementation pass tests.
- [ ] Conv1d/2d and pooling are implemented or remain explicitly unsupported.
- [ ] RNN/GRU/LSTM are implemented or remain explicitly unsupported.
- [ ] Attention is implemented or remains explicitly unsupported.
- [ ] MSE, L1, BCE, cross entropy, and NLL pass gradcheck.
- [ ] SGD, Adam, and AdamW pass fixed-update tests.
- [ ] RMSprop and additional optimizers pass or remain unsupported.
- [ ] Param groups and gradient clipping pass tests.
- [ ] Scheduler state and optimizer state pass in-memory round trips.
- [ ] A fixed CPU training example converges.
- [ ] Module hooks pass supported forward/hook tests.
- [ ] Pinned PyTorch differential tests pass for supported modules.
- [ ] No optimizer mutates tensors with grad-enabled graph operations.
- [ ] Compatibility matrix reflects exact module and optimizer support.
- [ ] Unsupported convolution/recurrent/attention features are explicit.
- [ ] Phase 4 milestone report and sign-off are complete.

## Phase 4 Sign-Off

The sign-off report must contain:

- toolchain and OS details;
- module architecture;
- parameter/buffer implementation;
- layer and loss matrix;
- optimizer and scheduler matrix;
- state dict behavior;
- differential test summary;
- convergence proof;
- benchmark environment and results;
- compatibility matrix diff;
- known limitations;
- unresolved defects;
- approval to proceed to Phase 5.

If any mandatory exit criterion is not met, Phase 4 remains incomplete.
