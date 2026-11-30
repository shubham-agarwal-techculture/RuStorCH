# RuStorCH Architecture

The workspace separates public tensor APIs, dispatch, kernels, autograd,
neural-network modules, data, optimization, serialization, compilation,
distributed execution, profiling, and accelerator backends.

## Dependency direction

```text
core -> tensor -> cpu/cuda/mps
tensor -> autograd -> nn -> optim
core -> data -> io
core -> serialize
core -> compile
core -> distributed
all runtime crates -> umbrella
```

The umbrella crate must not be imported by kernel or backend crates.
