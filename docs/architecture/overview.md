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

## Accelerator backends

The CUDA crate is an optional low-level backend. Its experimental runtime owns
CUDA buffers and exposes a narrow float32 kernel surface, but `rustorch-tensor`
does not yet dispatch tensors to CUDA. Therefore `Device::Cuda` should not be
treated as proof that an arbitrary tensor operation runs on a GPU. The
[native CUDA guide](../backends/cuda.md) documents setup, current APIs,
limitations, and the hardware validation gate. The [CUDA implementation
plan](../../RUSTORCH_CUDA_IMPLEMENTATION_PLAN.md) tracks remaining backend work.
