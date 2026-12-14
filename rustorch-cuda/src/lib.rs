//! Optional CUDA backend capability contracts.
#![deny(unsafe_code)]
#[cfg(feature = "cuda")]
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use rustorch_core::{BackendCapabilities, Device, Status};
use rustorch_tensor::Tensor;
#[cfg(feature = "cuda")]
use std::sync::Arc;

/// A software CUDA-compatible execution backend used for portability tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SoftwareCudaRuntime {
    device_index: usize,
}

#[cfg(feature = "cuda")]
fn sum_f32_count(input_bytes: usize) -> Result<u32, rustorch_core::Error> {
    if input_bytes % std::mem::size_of::<f32>() != 0 {
        return Err(rustorch_core::Error::new(
            rustorch_core::ErrorKind::InvalidShape,
            "CUDA float32 reduction input byte length must be divisible by four",
        ));
    }
    u32::try_from(input_bytes / std::mem::size_of::<f32>()).map_err(|_| {
        rustorch_core::Error::new(
            rustorch_core::ErrorKind::InvalidShape,
            "CUDA reduction input exceeds the supported element count",
        )
    })
}

impl SoftwareCudaRuntime {
    /// Creates a bounded software CUDA runtime.
    #[must_use]
    pub const fn new(device_index: usize) -> Self {
        Self { device_index }
    }

    /// Returns the emulated device index.
    #[must_use]
    pub const fn device_index(self) -> usize {
        self.device_index
    }

    /// Executes an elementwise or matmul operation through the CPU reference.
    pub fn execute(
        &self,
        op: SoftwareCudaOp,
        left: &Tensor,
        right: Option<&Tensor>,
    ) -> rustorch_core::Result<Tensor> {
        let _ = self.device_index;
        match op {
            SoftwareCudaOp::Add => left.add(right.ok_or_else(|| {
                rustorch_core::Error::new(
                    rustorch_core::ErrorKind::InvalidShape,
                    "CUDA software Add requires a right operand",
                )
            })?),
            SoftwareCudaOp::Sub => left.sub(right.ok_or_else(|| {
                rustorch_core::Error::new(
                    rustorch_core::ErrorKind::InvalidShape,
                    "CUDA software Sub requires a right operand",
                )
            })?),
            SoftwareCudaOp::Mul => left.mul(right.ok_or_else(|| {
                rustorch_core::Error::new(
                    rustorch_core::ErrorKind::InvalidShape,
                    "CUDA software Mul requires a right operand",
                )
            })?),
            SoftwareCudaOp::Div => left.div(right.ok_or_else(|| {
                rustorch_core::Error::new(
                    rustorch_core::ErrorKind::InvalidShape,
                    "CUDA software Div requires a right operand",
                )
            })?),
            SoftwareCudaOp::MatMul => left.matmul(right.ok_or_else(|| {
                rustorch_core::Error::new(
                    rustorch_core::ErrorKind::InvalidShape,
                    "CUDA software MatMul requires a right operand",
                )
            })?),
            SoftwareCudaOp::Neg => left.neg(),
            SoftwareCudaOp::Relu => left.clamp(0.0, f64::MAX),
        }
    }
}

/// Operators provided by the software CUDA-compatible runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoftwareCudaOp {
    /// Elementwise addition.
    Add,
    /// Elementwise subtraction.
    Sub,
    /// Elementwise multiplication.
    Mul,
    /// Elementwise division.
    Div,
    /// Matrix multiplication.
    MatMul,
    /// Elementwise negation.
    Neg,
    /// Rectified linear unit.
    Relu,
}

/// Returns the current implementation status.
#[must_use]
pub fn status() -> rustorch_core::Status {
    Status::Experimental
}

/// Returns CUDA capabilities for this build.
#[must_use]
pub fn capabilities() -> BackendCapabilities {
    BackendCapabilities::unavailable()
}

/// Returns CUDA devices visible to the native driver.
///
/// # Errors
/// Returns [`rustorch_core::ErrorKind::UnsupportedBackend`] when this crate
/// was built without the `cuda` feature, or
/// [`rustorch_core::ErrorKind::DeviceUnavailable`] when the native driver
/// cannot be queried.
#[cfg(feature = "cuda")]
pub fn available_devices() -> Result<Vec<Device>, rustorch_core::Error> {
    let count = native_device_count()?;
    let count = usize::try_from(count).map_err(|_| {
        rustorch_core::Error::new(
            rustorch_core::ErrorKind::InternalInvariant,
            "CUDA driver returned a negative device count",
        )
    })?;
    Ok((0..count).map(Device::Cuda).collect())
}

#[cfg(feature = "cuda")]
fn native_device_count() -> Result<i32, rustorch_core::Error> {
    // cudarc's fallback dynamic loader panics when the NVIDIA driver library
    // is absent, so contain that specific initialization boundary as an error.
    let result = std::panic::catch_unwind(cudarc::driver::CudaContext::device_count);
    match result {
        Ok(Ok(count)) => Ok(count),
        Ok(Err(error)) => Err(rustorch_core::Error::new(
            rustorch_core::ErrorKind::DeviceUnavailable,
            format!("failed to enumerate CUDA devices: {error}"),
        )),
        Err(payload) => {
            let detail = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("CUDA driver initialization failed");
            Err(rustorch_core::Error::new(
                rustorch_core::ErrorKind::DeviceUnavailable,
                format!("failed to initialize CUDA driver: {detail}"),
            ))
        }
    }
}

/// Returns an error because native CUDA support was not enabled at build time.
///
/// # Errors
/// Always returns [`rustorch_core::ErrorKind::UnsupportedBackend`].
#[cfg(not(feature = "cuda"))]
pub fn available_devices() -> Result<Vec<Device>, rustorch_core::Error> {
    Err(rustorch_core::Error::new(
        rustorch_core::ErrorKind::UnsupportedBackend,
        "native CUDA device discovery requires the `cuda` feature",
    ))
}

/// Returns the requested CUDA device after validating its ordinal.
///
/// # Errors
/// Returns [`rustorch_core::ErrorKind::UnsupportedBackend`] when this crate
/// was built without the `cuda` feature, or
/// [`rustorch_core::ErrorKind::DeviceUnavailable`] when the driver cannot be
/// queried or the requested ordinal is not visible.
pub fn device(index: usize) -> Result<Device, rustorch_core::Error> {
    available_devices()?.get(index).copied().ok_or_else(|| {
        rustorch_core::Error::new(
            rustorch_core::ErrorKind::DeviceUnavailable,
            format!("CUDA device ordinal {index} is not available"),
        )
    })
}

/// Native CUDA device and synchronous transfer context.
///
/// The runtime owns a CUDA context and default stream. Buffers allocated by
/// this runtime remain device-owned and cannot be read as host memory.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct CudaRuntime {
    device: Device,
    stream: Arc<CudaStream>,
    pointwise_f32: CudaFunction,
    reduce_sum_partials_f32: CudaFunction,
    reduce_sum_final_f32: CudaFunction,
}

#[cfg(feature = "cuda")]
impl CudaRuntime {
    /// Opens a runtime for an available CUDA device ordinal.
    ///
    /// # Errors
    /// Returns [`rustorch_core::ErrorKind::DeviceUnavailable`] when the driver
    /// or requested device is unavailable, or
    /// [`rustorch_core::ErrorKind::UnsupportedBackend`] when NVRTC is unavailable.
    pub fn new(index: usize) -> Result<Self, rustorch_core::Error> {
        let device = device(index)?;
        let context = std::panic::catch_unwind(|| CudaContext::new(index))
            .map_err(|payload| {
                rustorch_core::Error::new(
                    rustorch_core::ErrorKind::DeviceUnavailable,
                    format!(
                        "failed to initialize CUDA device: {}",
                        panic_message(&payload)
                    ),
                )
            })?
            .map_err(|error| {
                rustorch_core::Error::new(
                    rustorch_core::ErrorKind::DeviceUnavailable,
                    format!("failed to initialize CUDA device: {error}"),
                )
            })?;
        let ptx = compile_pointwise_ptx()?;
        let module = context.load_module(ptx).map_err(|error| {
            rustorch_core::Error::new(
                rustorch_core::ErrorKind::UnsupportedOperator,
                format!("failed to load CUDA pointwise kernels: {error}"),
            )
        })?;
        let pointwise_f32 = module.load_function("pointwise_f32").map_err(|error| {
            rustorch_core::Error::new(
                rustorch_core::ErrorKind::UnsupportedOperator,
                format!("failed to load CUDA float32 pointwise kernel: {error}"),
            )
        })?;
        let reduce_sum_partials_f32 =
            module
                .load_function("reduce_sum_partials_f32")
                .map_err(|error| {
                    rustorch_core::Error::new(
                        rustorch_core::ErrorKind::UnsupportedOperator,
                        format!("failed to load CUDA float32 reduction kernel: {error}"),
                    )
                })?;
        let reduce_sum_final_f32 =
            module
                .load_function("reduce_sum_final_f32")
                .map_err(|error| {
                    rustorch_core::Error::new(
                        rustorch_core::ErrorKind::UnsupportedOperator,
                        format!("failed to load CUDA float32 final reduction kernel: {error}"),
                    )
                })?;
        Ok(Self {
            device,
            stream: context.default_stream(),
            pointwise_f32,
            reduce_sum_partials_f32,
            reduce_sum_final_f32,
        })
    }

    /// Returns the device selected for this runtime.
    #[must_use]
    pub const fn device(&self) -> Device {
        self.device
    }

    /// Allocates a zero-initialized device buffer of `byte_len` bytes.
    ///
    /// Zero-length buffers are valid and do not allocate device memory.
    ///
    /// # Errors
    /// Returns [`rustorch_core::ErrorKind::Allocation`] when device allocation
    /// fails.
    pub fn allocate_bytes(&self, byte_len: usize) -> Result<CudaBuffer, rustorch_core::Error> {
        if byte_len > isize::MAX as usize {
            return Err(rustorch_core::Error::new(
                rustorch_core::ErrorKind::Allocation,
                "CUDA buffer size exceeds the maximum supported byte length",
            ));
        }
        let storage = if byte_len == 0 {
            None
        } else {
            Some(
                self.stream
                    .alloc_zeros::<u8>(byte_len)
                    .map_err(|error| allocation_error("CUDA device allocation failed", error))?,
            )
        };
        Ok(CudaBuffer {
            device: self.device,
            stream: Arc::clone(&self.stream),
            storage,
            byte_len,
        })
    }

    /// Allocates a device buffer and copies host bytes into it.
    ///
    /// # Errors
    /// Returns an allocation or device-transfer error.
    pub fn copy_from_host(&self, bytes: &[u8]) -> Result<CudaBuffer, rustorch_core::Error> {
        let mut buffer = self.allocate_bytes(bytes.len())?;
        buffer.copy_from_host(bytes)?;
        Ok(buffer)
    }

    /// Waits until all work submitted to this runtime's default stream
    /// completes.
    ///
    /// # Errors
    /// Returns [`rustorch_core::ErrorKind::DeviceUnavailable`] if CUDA reports
    /// an asynchronous execution failure.
    pub fn synchronize(&self) -> Result<(), rustorch_core::Error> {
        self.stream.synchronize().map_err(|error| {
            rustorch_core::Error::new(
                rustorch_core::ErrorKind::DeviceUnavailable,
                format!("CUDA stream synchronization failed: {error}"),
            )
        })
    }

    /// Runs a contiguous float32 elementwise operation over byte buffers.
    ///
    /// Inputs must contain little-endian IEEE-754 float32 byte representations,
    /// have equal lengths for binary operations, and belong to this exact runtime.
    /// Broadcasting and non-contiguous layouts are not supported. The result
    /// is a newly allocated device buffer.
    ///
    /// # Errors
    /// Returns typed errors for runtime/device mismatch, invalid lengths,
    /// missing or unexpected right operands, allocation failure, or kernel
    /// launch/synchronization failure.
    pub fn pointwise_f32(
        &self,
        op: CudaPointwiseOp,
        left: &CudaBuffer,
        right: Option<&CudaBuffer>,
    ) -> Result<CudaBuffer, rustorch_core::Error> {
        self.validate_buffer(left)?;
        let needs_right = op.is_binary();
        let right = match (needs_right, right) {
            (true, Some(right)) => {
                self.validate_buffer(right)?;
                Some(right)
            }
            (true, None) => {
                return Err(rustorch_core::Error::new(
                    rustorch_core::ErrorKind::InvalidShape,
                    "binary CUDA pointwise operation requires a right operand",
                ))
            }
            (false, Some(_)) => {
                return Err(rustorch_core::Error::new(
                    rustorch_core::ErrorKind::InvalidShape,
                    "unary CUDA pointwise operation does not accept a right operand",
                ))
            }
            (false, None) => None,
        };
        let count = pointwise_f32_count(op, left.byte_len, right.map(|buffer| buffer.byte_len))?;
        let mut output = self.allocate_bytes(left.byte_len)?;
        if count == 0 {
            return Ok(output);
        }
        let left_storage = left.storage.as_ref().ok_or_else(|| {
            rustorch_core::Error::new(
                rustorch_core::ErrorKind::InternalInvariant,
                "non-empty CUDA input has no device allocation",
            )
        })?;
        let right_buffer = right.unwrap_or(left);
        let right_storage = right_buffer.storage.as_ref().ok_or_else(|| {
            rustorch_core::Error::new(
                rustorch_core::ErrorKind::InternalInvariant,
                "non-empty CUDA right input has no device allocation",
            )
        })?;
        let output_storage = output.storage.as_mut().ok_or_else(|| {
            rustorch_core::Error::new(
                rustorch_core::ErrorKind::InternalInvariant,
                "non-empty CUDA output has no device allocation",
            )
        })?;
        native_kernels::launch_pointwise_f32(
            &self.stream,
            &self.pointwise_f32,
            left_storage,
            right_storage,
            output_storage,
            count,
            op.code(),
        )
        .map_err(|error| {
            rustorch_core::Error::new(
                rustorch_core::ErrorKind::DeviceUnavailable,
                format!("CUDA pointwise kernel launch failed: {error}"),
            )
        })?;
        self.synchronize()?;
        Ok(output)
    }

    /// Computes a float32 sum and returns the result as a one-element device
    /// buffer.
    ///
    /// Empty input produces a zero-valued result. The reduction uses a
    /// two-stage float32 accumulation; input order therefore differs from a
    /// sequential CPU sum and results need not be bit-identical.
    ///
    /// # Errors
    /// Returns typed errors for runtime ownership, invalid byte length,
    /// unsupported element count, allocation, launch, or synchronization.
    pub fn sum_f32(&self, input: &CudaBuffer) -> Result<CudaBuffer, rustorch_core::Error> {
        self.validate_buffer(input)?;
        let count = sum_f32_count(input.byte_len)?;
        let mut output = self.allocate_bytes(std::mem::size_of::<f32>())?;
        if count == 0 {
            return Ok(output);
        }
        let partial_count = count.div_ceil(256);
        let partial_bytes = usize::try_from(partial_count)
            .ok()
            .and_then(|partial_count| partial_count.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| {
                rustorch_core::Error::new(
                    rustorch_core::ErrorKind::Allocation,
                    "CUDA reduction partial buffer size overflow",
                )
            })?;
        let mut partials = self.allocate_bytes(partial_bytes)?;
        let input_storage = input.storage.as_ref().ok_or_else(|| {
            rustorch_core::Error::new(
                rustorch_core::ErrorKind::InternalInvariant,
                "non-empty CUDA input has no device allocation",
            )
        })?;
        let partial_storage = partials.storage.as_mut().ok_or_else(|| {
            rustorch_core::Error::new(
                rustorch_core::ErrorKind::InternalInvariant,
                "CUDA reduction partial buffer has no device allocation",
            )
        })?;
        let output_storage = output.storage.as_mut().ok_or_else(|| {
            rustorch_core::Error::new(
                rustorch_core::ErrorKind::InternalInvariant,
                "CUDA reduction output has no device allocation",
            )
        })?;
        native_kernels::launch_sum_f32(
            &self.stream,
            &self.reduce_sum_partials_f32,
            &self.reduce_sum_final_f32,
            input_storage,
            partial_storage,
            output_storage,
            count,
            partial_count,
        )
        .map_err(|error| {
            rustorch_core::Error::new(
                rustorch_core::ErrorKind::DeviceUnavailable,
                format!("CUDA float32 reduction failed: {error}"),
            )
        })?;
        self.synchronize()?;
        Ok(output)
    }

    fn validate_buffer(&self, buffer: &CudaBuffer) -> Result<(), rustorch_core::Error> {
        if buffer.device != self.device || !Arc::ptr_eq(&self.stream, &buffer.stream) {
            return Err(rustorch_core::Error::new(
                rustorch_core::ErrorKind::DeviceMismatch,
                "CUDA pointwise inputs must belong to this runtime",
            ));
        }
        Ok(())
    }
}

/// Float32 pointwise operators implemented by the initial native CUDA kernel.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaPointwiseOp {
    /// Elementwise addition.
    Add,
    /// Elementwise subtraction.
    Sub,
    /// Elementwise multiplication.
    Mul,
    /// Elementwise division.
    Div,
    /// Elementwise negation.
    Neg,
    /// Rectified linear unit.
    Relu,
}

#[cfg(feature = "cuda")]
impl CudaPointwiseOp {
    const fn is_binary(self) -> bool {
        matches!(self, Self::Add | Self::Sub | Self::Mul | Self::Div)
    }

    const fn code(self) -> u32 {
        match self {
            Self::Add => 0,
            Self::Sub => 1,
            Self::Mul => 2,
            Self::Div => 3,
            Self::Neg => 4,
            Self::Relu => 5,
        }
    }
}

#[cfg(feature = "cuda")]
fn pointwise_f32_count(
    op: CudaPointwiseOp,
    left_bytes: usize,
    right_bytes: Option<usize>,
) -> Result<u32, rustorch_core::Error> {
    if op.is_binary() != right_bytes.is_some() {
        return Err(rustorch_core::Error::new(
            rustorch_core::ErrorKind::InvalidShape,
            if op.is_binary() {
                "binary CUDA pointwise operation requires a right operand"
            } else {
                "unary CUDA pointwise operation does not accept a right operand"
            },
        ));
    }
    if left_bytes % std::mem::size_of::<f32>() != 0 {
        return Err(rustorch_core::Error::new(
            rustorch_core::ErrorKind::InvalidShape,
            "CUDA float32 input byte length must be divisible by four",
        ));
    }
    if let Some(right_bytes) = right_bytes {
        validate_copy_length(left_bytes, right_bytes)?;
    }
    u32::try_from(left_bytes / std::mem::size_of::<f32>()).map_err(|_| {
        rustorch_core::Error::new(
            rustorch_core::ErrorKind::InvalidShape,
            "CUDA pointwise input exceeds the supported element count",
        )
    })
}

#[cfg(feature = "cuda")]
const POINTWISE_F32_SOURCE: &str = r#"
extern "C" __global__ void pointwise_f32(
    const float* left,
    const float* right,
    float* output,
    unsigned int count,
    unsigned int operation
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    float a = left[index];
    float b = right[index];
    switch (operation) {
        case 0: output[index] = a + b; break;
        case 1: output[index] = a - b; break;
        case 2: output[index] = a * b; break;
        case 3: output[index] = a / b; break;
        case 4: output[index] = -a; break;
        case 5: output[index] = a < 0.0f ? 0.0f : a; break;
        default: output[index] = 0.0f; break;
    }
}

extern "C" __global__ void reduce_sum_partials_f32(
    const float* input,
    float* partials,
    unsigned int count
) {
    __shared__ float values[256];
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    for (unsigned int i = index; i < count; i += gridDim.x * blockDim.x) {
        sum += input[i];
    }
    values[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            values[threadIdx.x] += values[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = values[0];
    }
}

extern "C" __global__ void reduce_sum_final_f32(
    const float* partials,
    float* output,
    unsigned int partial_count
) {
    __shared__ float values[256];
    float sum = 0.0f;
    for (unsigned int i = threadIdx.x; i < partial_count; i += blockDim.x) {
        sum += partials[i];
    }
    values[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            values[threadIdx.x] += values[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        output[0] = values[0];
    }
}
"#;

#[cfg(feature = "cuda")]
fn compile_pointwise_ptx() -> Result<cudarc::nvrtc::Ptx, rustorch_core::Error> {
    std::panic::catch_unwind(|| cudarc::nvrtc::compile_ptx(POINTWISE_F32_SOURCE))
        .map_err(|payload| {
            rustorch_core::Error::new(
                rustorch_core::ErrorKind::UnsupportedBackend,
                format!(
                    "CUDA NVRTC initialization failed: {}",
                    panic_message(&payload)
                ),
            )
        })?
        .map_err(|error| {
            rustorch_core::Error::new(
                rustorch_core::ErrorKind::UnsupportedOperator,
                format!("failed to compile CUDA float32 pointwise kernel: {error}"),
            )
        })
}

/// An opaque, zero-initialized allocation owned by a CUDA device.
///
/// This API is a storage primitive only; it is not integrated into
/// [`rustorch_tensor::Tensor`] dispatch yet.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct CudaBuffer {
    device: Device,
    stream: Arc<CudaStream>,
    storage: Option<CudaSlice<u8>>,
    byte_len: usize,
}

#[cfg(feature = "cuda")]
impl CudaBuffer {
    /// Returns the owning CUDA device.
    #[must_use]
    pub const fn device(&self) -> Device {
        self.device
    }

    /// Returns the allocation length in bytes.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.byte_len
    }

    /// Returns whether this buffer has zero bytes.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    /// Copies exactly the buffer length from host memory.
    ///
    /// # Errors
    /// Returns [`rustorch_core::ErrorKind::InvalidShape`] when the host slice
    /// length differs from the allocation, or
    /// [`rustorch_core::ErrorKind::DeviceUnavailable`] when the transfer fails.
    pub fn copy_from_host(&mut self, bytes: &[u8]) -> Result<(), rustorch_core::Error> {
        validate_copy_length(self.byte_len, bytes.len())?;
        if let Some(storage) = self.storage.as_mut() {
            self.stream
                .memcpy_htod(bytes, storage)
                .map_err(|error| transfer_error("host-to-device copy failed", error))?;
            self.stream
                .synchronize()
                .map_err(|error| transfer_error("host-to-device synchronization failed", error))?;
        }
        Ok(())
    }

    /// Copies the complete device allocation into a new host vector.
    ///
    /// # Errors
    /// Returns [`rustorch_core::ErrorKind::DeviceUnavailable`] when the
    /// transfer or synchronization fails.
    pub fn copy_to_host(&self) -> Result<Vec<u8>, rustorch_core::Error> {
        let Some(storage) = self.storage.as_ref() else {
            return Ok(Vec::new());
        };
        let bytes = self
            .stream
            .clone_dtoh(storage)
            .map_err(|error| transfer_error("device-to-host copy failed", error))?;
        self.stream
            .synchronize()
            .map_err(|error| transfer_error("device-to-host synchronization failed", error))?;
        Ok(bytes)
    }

    /// Copies another buffer into this allocation on the same runtime.
    ///
    /// # Errors
    /// Returns [`rustorch_core::ErrorKind::DeviceMismatch`] for buffers from
    /// different runtimes or devices, [`rustorch_core::ErrorKind::InvalidShape`]
    /// for unequal byte lengths, or
    /// [`rustorch_core::ErrorKind::DeviceUnavailable`] when the copy fails.
    pub fn copy_from_device(&mut self, source: &Self) -> Result<(), rustorch_core::Error> {
        if self.device != source.device || !Arc::ptr_eq(&self.stream, &source.stream) {
            return Err(rustorch_core::Error::new(
                rustorch_core::ErrorKind::DeviceMismatch,
                "device-to-device copy requires buffers from the same CUDA runtime",
            ));
        }
        validate_copy_length(self.byte_len, source.byte_len)?;
        if let (Some(source_storage), Some(destination_storage)) =
            (source.storage.as_ref(), self.storage.as_mut())
        {
            self.stream
                .memcpy_dtod(source_storage, destination_storage)
                .map_err(|error| transfer_error("device-to-device copy failed", error))?;
            self.stream.synchronize().map_err(|error| {
                transfer_error("device-to-device synchronization failed", error)
            })?;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
fn validate_copy_length(expected: usize, actual: usize) -> Result<(), rustorch_core::Error> {
    if expected == actual {
        Ok(())
    } else {
        Err(rustorch_core::Error::new(
            rustorch_core::ErrorKind::InvalidShape,
            format!("copy length mismatch: expected {expected} bytes, got {actual}"),
        ))
    }
}

#[cfg(feature = "cuda")]
fn allocation_error(message: &str, error: impl std::fmt::Display) -> rustorch_core::Error {
    rustorch_core::Error::new(
        rustorch_core::ErrorKind::Allocation,
        format!("{message}: {error}"),
    )
}

#[cfg(feature = "cuda")]
fn transfer_error(message: &str, error: impl std::fmt::Display) -> rustorch_core::Error {
    rustorch_core::Error::new(
        rustorch_core::ErrorKind::DeviceUnavailable,
        format!("{message}: {error}"),
    )
}

#[cfg(feature = "cuda")]
fn panic_message(payload: &Box<dyn std::any::Any + Send>) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("CUDA driver initialization panicked")
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)]
mod native_kernels {
    use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
    use std::sync::Arc;

    pub(super) fn launch_pointwise_f32(
        stream: &Arc<CudaStream>,
        function: &CudaFunction,
        left: &CudaSlice<u8>,
        right: &CudaSlice<u8>,
        output: &mut CudaSlice<u8>,
        count: u32,
        operation: u32,
    ) -> Result<(), cudarc::driver::DriverError> {
        let config = LaunchConfig::for_num_elems(count);
        let mut launch = stream.launch_builder(function);
        launch
            .arg(left)
            .arg(right)
            .arg(output)
            .arg(&count)
            .arg(&operation);
        // SAFETY: this wrapper passes three CUDA allocations whose lengths
        // were validated as `count * sizeof(f32)`, two scalar `u32` arguments,
        // and a fixed kernel whose signature and bounds check match that order.
        unsafe { launch.launch(config) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_sum_f32(
        stream: &Arc<CudaStream>,
        partial_function: &CudaFunction,
        final_function: &CudaFunction,
        input: &CudaSlice<u8>,
        partials: &mut CudaSlice<u8>,
        output: &mut CudaSlice<u8>,
        count: u32,
        partial_count: u32,
    ) -> Result<(), cudarc::driver::DriverError> {
        let partial_config = LaunchConfig {
            grid_dim: (partial_count, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut partial_launch = stream.launch_builder(partial_function);
        partial_launch.arg(input).arg(&mut *partials).arg(&count);
        // SAFETY: input, partial, and output byte lengths are validated by
        // `CudaRuntime::sum_f32`; the kernels use float32 pointers and process
        // exactly `count` values into `partial_count` values.
        unsafe { partial_launch.launch(partial_config) }?;

        let final_config = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut final_launch = stream.launch_builder(final_function);
        final_launch
            .arg(&*partials)
            .arg(&mut *output)
            .arg(&partial_count);
        // SAFETY: both buffers are sized as float32 arrays and the final
        // kernel writes exactly one float32 output.
        unsafe { final_launch.launch(final_config) }?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_software_runtime_is_available() {
        assert_eq!(status(), Status::Experimental);
        assert_eq!(capabilities(), BackendCapabilities::unavailable());
        let runtime = SoftwareCudaRuntime::new(0);
        let left = Tensor::from_slice_f64(&[1.0, 2.0], &[1usize, 2][..]).unwrap();
        let right = Tensor::from_slice_f64(&[3.0, 4.0], &[1usize, 2][..]).unwrap();
        let result = runtime
            .execute(SoftwareCudaOp::Add, &left, Some(&right))
            .unwrap();
        assert_eq!(result.as_f64_vec(), vec![4.0, 6.0]);
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn native_device_discovery_requires_cuda_feature() {
        let error = available_devices().unwrap_err();
        assert_eq!(error.kind(), rustorch_core::ErrorKind::UnsupportedBackend);
        assert_eq!(
            device(0).unwrap_err().kind(),
            rustorch_core::ErrorKind::UnsupportedBackend
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_sum_validates_float32_lengths_and_bounds() {
        assert_eq!(sum_f32_count(0).unwrap(), 0);
        assert_eq!(sum_f32_count(4).unwrap(), 1);
        assert_eq!(
            sum_f32_count(3).unwrap_err().kind(),
            rustorch_core::ErrorKind::InvalidShape
        );
        assert_eq!(
            sum_f32_count(usize::MAX).unwrap_err().kind(),
            rustorch_core::ErrorKind::InvalidShape
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires an NVIDIA driver and CUDA GPU"]
    fn cuda_float32_kernels_match_host_references() {
        let runtime = CudaRuntime::new(0).unwrap();
        let left_values: Vec<f32> = (0..513).map(|index| index as f32 * 0.25 - 32.0).collect();
        let right_values: Vec<f32> = (0..513).map(|index| index as f32 * 0.125 + 1.0).collect();
        let left_bytes: Vec<u8> = left_values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let right_bytes: Vec<u8> = right_values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let left = runtime.copy_from_host(&left_bytes).unwrap();
        let right = runtime.copy_from_host(&right_bytes).unwrap();

        for (op, expected) in [
            (
                CudaPointwiseOp::Add,
                left_values
                    .iter()
                    .zip(&right_values)
                    .map(|(left, right)| left + right)
                    .collect::<Vec<_>>(),
            ),
            (
                CudaPointwiseOp::Sub,
                left_values
                    .iter()
                    .zip(&right_values)
                    .map(|(left, right)| left - right)
                    .collect(),
            ),
            (
                CudaPointwiseOp::Mul,
                left_values
                    .iter()
                    .zip(&right_values)
                    .map(|(left, right)| left * right)
                    .collect(),
            ),
            (
                CudaPointwiseOp::Div,
                left_values
                    .iter()
                    .zip(&right_values)
                    .map(|(left, right)| left / right)
                    .collect(),
            ),
            (
                CudaPointwiseOp::Neg,
                left_values.iter().map(|value| -value).collect(),
            ),
            (
                CudaPointwiseOp::Relu,
                left_values.iter().map(|value| value.max(0.0)).collect(),
            ),
        ] {
            let result = runtime
                .pointwise_f32(op, &left, if op.is_binary() { Some(&right) } else { None })
                .unwrap()
                .copy_to_host()
                .unwrap();
            let actual: Vec<f32> = result
                .chunks_exact(std::mem::size_of::<f32>())
                .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                .collect();
            assert_eq!(actual, expected);
        }

        let sum = runtime.sum_f32(&left).unwrap().copy_to_host().unwrap();
        let actual_sum = f32::from_le_bytes(sum.try_into().unwrap());
        let expected_sum: f32 = left_values.iter().sum();
        assert!((actual_sum - expected_sum).abs() <= 0.01);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn native_device_discovery_reports_driver_state() {
        match available_devices() {
            Ok(devices) => {
                if devices.is_empty() {
                    assert_eq!(
                        device(0).unwrap_err().kind(),
                        rustorch_core::ErrorKind::DeviceUnavailable
                    );
                } else {
                    assert_eq!(device(0).unwrap(), Device::Cuda(0));
                }
            }
            Err(error) => {
                assert_eq!(error.kind(), rustorch_core::ErrorKind::DeviceUnavailable);
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_runtime_requires_a_native_device() {
        if available_devices().map_or(true, |devices| devices.is_empty()) {
            let error = match CudaRuntime::new(0) {
                Ok(_) => panic!("runtime unexpectedly initialized without a CUDA device"),
                Err(error) => error,
            };
            assert_eq!(error.kind(), rustorch_core::ErrorKind::DeviceUnavailable);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_copy_lengths_are_checked_before_driver_calls() {
        assert!(validate_copy_length(4, 4).is_ok());
        assert_eq!(
            validate_copy_length(4, 3).unwrap_err().kind(),
            rustorch_core::ErrorKind::InvalidShape
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_pointwise_validates_operator_and_float32_lengths() {
        assert_eq!(
            pointwise_f32_count(CudaPointwiseOp::Add, 8, Some(8)).unwrap(),
            2
        );
        assert_eq!(
            pointwise_f32_count(CudaPointwiseOp::Neg, 0, None).unwrap(),
            0
        );
        assert_eq!(
            pointwise_f32_count(CudaPointwiseOp::Add, 8, None)
                .unwrap_err()
                .kind(),
            rustorch_core::ErrorKind::InvalidShape
        );
        assert_eq!(
            pointwise_f32_count(CudaPointwiseOp::Relu, 8, Some(8))
                .unwrap_err()
                .kind(),
            rustorch_core::ErrorKind::InvalidShape
        );
        assert_eq!(
            pointwise_f32_count(CudaPointwiseOp::Add, 6, Some(6))
                .unwrap_err()
                .kind(),
            rustorch_core::ErrorKind::InvalidShape
        );
        assert_eq!(
            pointwise_f32_count(CudaPointwiseOp::Mul, 8, Some(4))
                .unwrap_err()
                .kind(),
            rustorch_core::ErrorKind::InvalidShape
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA Toolkit NVRTC"]
    fn embedded_pointwise_kernel_compiles_with_nvrtc() {
        compile_pointwise_ptx().unwrap();
    }
}
