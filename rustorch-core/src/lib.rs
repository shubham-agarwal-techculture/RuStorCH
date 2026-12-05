//! Core contracts for `RuStorCH`.

#![forbid(unsafe_code)]

use std::fmt;

/// A machine-readable implementation status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// API behavior may change between patch releases.
    Unstable,
    /// API exists but is not guaranteed for production use.
    Experimental,
    /// API has tests and documented behavior.
    Supported,
    /// API is scheduled for removal.
    Deprecated,
    /// API or backend is not implemented.
    Unsupported,
}

impl fmt::Display for Status {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Unstable => "unstable",
            Self::Experimental => "experimental",
            Self::Supported => "supported",
            Self::Deprecated => "deprecated",
            Self::Unsupported => "unsupported",
        })
    }
}

/// Stable error categories for public `RuStorCH` APIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// Shape dimensions or dimensions-to-shape conversion were invalid.
    InvalidShape,
    /// Stride metadata was invalid or inconsistent.
    InvalidStride,
    /// Two dtypes cannot be used in the requested operation.
    DtypeMismatch,
    /// The dtype is recognized but unsupported by the operation or backend.
    UnsupportedDtype,
    /// Tensor devices differ where one shared device is required.
    DeviceMismatch,
    /// The selected device is unavailable.
    DeviceUnavailable,
    /// Allocation or storage failed.
    Allocation,
    /// An index or axis is outside its valid range.
    InvalidIndex,
    /// The autograd graph or aliasing invariant was violated.
    AutogradViolation,
    /// Model or tensor serialization failed.
    Serialization,
    /// No implementation exists for the requested operator.
    UnsupportedOperator,
    /// No implementation exists for the requested backend.
    UnsupportedBackend,
    /// Distributed process-group or collective operation failed.
    Distributed,
    /// A file or data I/O operation failed.
    Io,
    /// A time-bounded operation timed out.
    Timeout,
    /// An operation was cancelled.
    Cancelled,
    /// An internal invariant was violated.
    InternalInvariant,
}

/// A `RuStorCH` error with a machine-readable category and context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    kind: ErrorKind,
    message: String,
}

impl Error {
    /// Creates an error.
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    /// Returns the stable error category.
    #[must_use]
    pub const fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// Returns the human-readable context.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:?}: {}", self.kind, self.message)
    }
}

impl std::error::Error for Error {}

/// A `RuStorCH` result type.
pub type Result<T> = std::result::Result<T, Error>;

/// Dense tensor layouts supported by `RuStorCH`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Layout {
    /// Dense tensors with shape and strides.
    Strided,
    /// Sparse coordinate/pointer layouts.
    Sparse,
    /// Tensor storage with per-tensor or per-channel quantization metadata.
    Quantized,
}

/// Supported sparse representations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SparseFormat {
    /// Row and column coordinates with explicit values.
    Coo,
    /// Compressed sparse row.
    Csr,
    /// Compressed sparse column.
    Csc,
}

/// Quantized integer storage schemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantizationScheme {
    /// Affine quantization with a scale and zero point.
    PerTensorAffine,
    /// Symmetric quantization with a zero point of zero.
    PerTensorSymmetric,
    /// Affine quantization along one tensor axis.
    PerChannelAffine,
    /// Symmetric quantization along one tensor axis.
    PerChannelSymmetric,
}

/// Quantized tensor metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedMetadata {
    /// Quantization scheme.
    pub scheme: QuantizationScheme,
    /// Per-tensor scale or one scale per channel.
    pub scales: Vec<f64>,
    /// Per-tensor zero point or one zero point per channel.
    pub zero_points: Vec<i64>,
    /// Quantized storage dtype.
    pub quantized_dtype: DType,
    /// Dequantized dtype.
    pub dequantized_dtype: DType,
    /// Axis for per-channel quantization.
    pub axis: Option<usize>,
}

impl QuantizedMetadata {
    /// Creates validated per-tensor metadata.
    ///
    /// # Errors
    /// Returns an error for invalid scales, symmetric zero points, unsupported
    /// quantized dtypes, or zero points outside the storage range.
    pub fn per_tensor(
        scheme: QuantizationScheme,
        scale: f64,
        zero_point: i64,
        quantized_dtype: DType,
        dequantized_dtype: DType,
    ) -> Result<Self> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "quantization scale must be finite and positive",
            ));
        }
        if !matches!(
            scheme,
            QuantizationScheme::PerTensorAffine | QuantizationScheme::PerTensorSymmetric
        ) {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "per-tensor metadata requires a per-tensor scheme",
            ));
        }
        if matches!(scheme, QuantizationScheme::PerTensorSymmetric) && zero_point != 0 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "symmetric quantization requires a zero point of zero",
            ));
        }
        validate_quantized_dtype(quantized_dtype)?;
        let (minimum, maximum) = match quantized_dtype {
            DType::Int8 => (-128i64, 127i64),
            DType::UInt8 => (0i64, 255i64),
            _ => unreachable!("validate_quantized_dtype already checked the dtype"),
        };
        if zero_point < minimum || zero_point > maximum {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "quantized zero point is outside the storage dtype range",
            ));
        }
        Ok(Self {
            scheme,
            scales: vec![scale],
            zero_points: vec![zero_point],
            quantized_dtype,
            dequantized_dtype,
            axis: None,
        })
    }

    /// Creates validated per-channel quantization metadata.
    pub fn per_channel(
        scheme: QuantizationScheme,
        scales: Vec<f64>,
        zero_points: Vec<i64>,
        axis: usize,
        quantized_dtype: DType,
        dequantized_dtype: DType,
    ) -> Result<Self> {
        if !matches!(
            scheme,
            QuantizationScheme::PerChannelAffine | QuantizationScheme::PerChannelSymmetric
        ) {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "per-channel metadata requires a per-channel scheme",
            ));
        }
        if scales.is_empty()
            || scales.len() != zero_points.len()
            || scales
                .iter()
                .any(|scale| !scale.is_finite() || *scale <= 0.0)
        {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "per-channel scales and zero points must have matching nonempty lengths",
            ));
        }
        if matches!(scheme, QuantizationScheme::PerChannelSymmetric)
            && zero_points.iter().any(|zero_point| *zero_point != 0)
        {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "symmetric quantization requires all zero points to be zero",
            ));
        }
        validate_quantized_dtype(quantized_dtype)?;
        let (minimum, maximum) = match quantized_dtype {
            DType::Int8 => (-128i64, 127i64),
            DType::UInt8 => (0i64, 255i64),
            _ => unreachable!("validate_quantized_dtype already checked the dtype"),
        };
        if zero_points
            .iter()
            .any(|zero_point| *zero_point < minimum || *zero_point > maximum)
        {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "quantized zero point is outside the storage dtype range",
            ));
        }
        Ok(Self {
            scheme,
            scales,
            zero_points,
            quantized_dtype,
            dequantized_dtype,
            axis: Some(axis),
        })
    }
}

fn validate_quantized_dtype(dtype: DType) -> Result<()> {
    if matches!(dtype, DType::Int8 | DType::UInt8) {
        Ok(())
    } else {
        Err(Error::new(
            ErrorKind::UnsupportedDtype,
            "Phase 7 quantization currently supports int8 and uint8 storage",
        ))
    }
}

/// Complex dtype contracts for explicit Phase 7 storage support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComplexDType {
    /// Two 32-bit floating-point components.
    Complex64,
    /// Two 64-bit floating-point components.
    Complex128,
}

impl ComplexDType {
    #[must_use]
    /// Returns the number of bytes used by one complex value.
    pub const fn element_size(self) -> usize {
        match self {
            Self::Complex64 => 8,
            Self::Complex128 => 16,
        }
    }
}

/// Explicit float8 storage formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Float8Format {
    /// 1 sign, 4 exponent, and 3 mantissa bits.
    E4M3,
    /// 1 sign, 5 exponent, and 2 mantissa bits.
    E5M2,
}

/// Mixed-precision autocast policy state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AutocastState {
    /// Whether autocast is enabled.
    pub enabled: bool,
    /// Lower precision target used for eligible operations.
    pub dtype: Option<DType>,
}

/// Loss-scaling state for mixed-precision training.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LossScaleState {
    /// Current scale.
    pub scale: f64,
    /// Whether overflow was detected in the latest step.
    pub overflow: bool,
    /// Scale growth factor.
    pub growth_factor: f64,
    /// Scale backoff factor.
    pub backoff_factor: f64,
}

impl Default for LossScaleState {
    fn default() -> Self {
        Self {
            scale: 65536.0,
            overflow: false,
            growth_factor: 2.0,
            backoff_factor: 0.5,
        }
    }
}

impl LossScaleState {
    /// Updates scale state after a training step.
    pub fn update(&mut self, overflow: bool) {
        self.overflow = overflow;
        if overflow {
            self.scale = (self.scale * self.backoff_factor).max(1.0);
        } else {
            self.scale = (self.scale * self.growth_factor).min(f64::MAX);
        }
    }
}

/// Tensor compute devices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Device {
    /// Host CPU memory.
    Cpu,
    /// NVIDIA CUDA device.
    Cuda(usize),
    /// Apple Metal Performance Shaders device.
    Mps(usize),
}

impl Device {
    #[must_use]
    /// Returns the stable backend name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda(_) => "cuda",
            Self::Mps(_) => "mps",
        }
    }

    #[must_use]
    /// Returns the device index when the backend is accelerator-based.
    pub const fn index(self) -> Option<usize> {
        match self {
            Self::Cpu => None,
            Self::Cuda(index) | Self::Mps(index) => Some(index),
        }
    }

    #[must_use]
    /// Reports whether this device is accelerator-backed.
    pub const fn is_accelerator(self) -> bool {
        !matches!(self, Self::Cpu)
    }
}

impl fmt::Display for Device {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(index) = self.index() {
            write!(formatter, "{}:{index}", self.name())
        } else {
            formatter.write_str(self.name())
        }
    }
}

/// Backend implementations known to `RuStorCH`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    /// Host CPU backend.
    Cpu,
    /// NVIDIA CUDA backend.
    Cuda,
    /// Apple MPS/Metal backend.
    Mps,
}

/// Hardware-independent backend capability description.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct BackendCapabilities {
    /// Allocation and deallocation support.
    pub allocation: bool,
    /// Host/device copy support.
    pub copies: bool,
    /// Device synchronization support.
    pub synchronization: bool,
    /// Async stream support.
    pub streams: bool,
    /// Event support.
    pub events: bool,
    /// Elementwise kernels.
    pub elementwise: bool,
    /// Reduction kernels.
    pub reductions: bool,
    /// Matrix multiplication kernels.
    pub gemm: bool,
    /// Peer-to-peer accelerator access.
    pub peer_access: bool,
    /// Accelerator graph capture.
    pub graph_capture: bool,
}

impl BackendCapabilities {
    #[must_use]
    /// CPU capability profile.
    pub const fn cpu() -> Self {
        Self {
            allocation: true,
            copies: true,
            synchronization: true,
            streams: false,
            events: false,
            elementwise: true,
            reductions: true,
            gemm: true,
            peer_access: false,
            graph_capture: false,
        }
    }

    #[must_use]
    /// Empty capability profile for an unavailable backend.
    pub const fn unavailable() -> Self {
        Self {
            allocation: false,
            copies: false,
            synchronization: false,
            streams: false,
            events: false,
            elementwise: false,
            reductions: false,
            gemm: false,
            peer_access: false,
            graph_capture: false,
        }
    }
}

/// Mixed-precision policy for float16/bfloat16 training.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MixedPrecisionPolicy {
    /// Preserve float32 accumulation and parameters.
    #[default]
    Float32,
    /// Automatically cast supported operations to lower precision.
    Auto,
    /// Automatically cast with explicit loss scaling.
    AutoWithLossScale,
}

/// Dense dtypes implemented in the tensor foundation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// Boolean values.
    Bool,
    /// Signed 8-bit integers.
    Int8,
    /// Unsigned 8-bit integers.
    UInt8,
    /// Signed 16-bit integers.
    Int16,
    /// Unsigned 16-bit integers.
    UInt16,
    /// Signed 32-bit integers.
    Int32,
    /// Unsigned 32-bit integers.
    UInt32,
    /// Signed 64-bit integers.
    Int64,
    /// Unsigned 64-bit integers.
    UInt64,
    /// IEEE-style 16-bit floating-point metadata and storage.
    Float16,
    /// `BFloat16` floating-point metadata and storage.
    BFloat16,
    /// 32-bit floating-point values.
    Float32,
    /// 64-bit floating-point values.
    Float64,
}

impl DType {
    #[must_use]
    /// Returns the stable dtype name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Int8 => "int8",
            Self::UInt8 => "uint8",
            Self::Int16 => "int16",
            Self::UInt16 => "uint16",
            Self::Int32 => "int32",
            Self::UInt32 => "uint32",
            Self::Int64 => "int64",
            Self::UInt64 => "uint64",
            Self::Float16 => "float16",
            Self::BFloat16 => "bfloat16",
            Self::Float32 => "float32",
            Self::Float64 => "float64",
        }
    }

    #[must_use]
    /// Returns the dtype byte size.
    pub const fn element_size(self) -> usize {
        match self {
            Self::Bool | Self::Int8 | Self::UInt8 => 1,
            Self::Int16 | Self::UInt16 | Self::Float16 | Self::BFloat16 => 2,
            Self::Int32 | Self::UInt32 | Self::Float32 => 4,
            Self::Int64 | Self::UInt64 | Self::Float64 => 8,
        }
    }

    #[must_use]
    /// Reports whether this dtype is floating-point.
    pub const fn is_float(self) -> bool {
        matches!(
            self,
            Self::Float16 | Self::BFloat16 | Self::Float32 | Self::Float64
        )
    }

    #[must_use]
    /// Reports whether this dtype is an integer.
    pub const fn is_integer(self) -> bool {
        matches!(
            self,
            Self::Int8
                | Self::UInt8
                | Self::Int16
                | Self::UInt16
                | Self::Int32
                | Self::UInt32
                | Self::Int64
                | Self::UInt64
        )
    }

    /// Returns the result dtype for dense binary promotion.
    #[must_use]
    pub fn promote(left: Self, right: Self) -> Option<Self> {
        if left == right {
            return Some(left);
        }
        if matches!(left, Self::Float64) || matches!(right, Self::Float64) {
            return Some(Self::Float64);
        }
        if matches!(left, Self::Float32) || matches!(right, Self::Float32) {
            return Some(Self::Float32);
        }
        if matches!(left, Self::Float16) && matches!(right, Self::BFloat16)
            || matches!(left, Self::BFloat16) && matches!(right, Self::Float16)
        {
            return Some(Self::Float32);
        }
        if left.is_float() && right.is_float() {
            return Some(Self::Float16);
        }
        if left.is_float() {
            return Some(left);
        }
        if right.is_float() {
            return Some(right);
        }
        Some(Self::Int64)
    }
}

impl fmt::Display for DType {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Machine-readable result of a dense dtype-promotion request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromotionResult {
    /// Left operand dtype.
    pub left: DType,
    /// Right operand dtype.
    pub right: DType,
    /// Promoted dtype, or none for an unsupported pair.
    pub output: Option<DType>,
}

/// Returns a promotion result for differential fixtures and public validation.
#[must_use]
pub fn promote_dtype(left: DType, right: DType) -> PromotionResult {
    PromotionResult {
        left,
        right,
        output: DType::promote(left, right),
    }
}

/// A scalar supported by tensor constructors and fill operations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scalar {
    /// Boolean scalar.
    Bool(bool),
    /// Signed scalar.
    Int(i64),
    /// Unsigned scalar.
    UInt(u64),
    /// Floating-point scalar.
    Float(f64),
}

impl From<bool> for Scalar {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<i64> for Scalar {
    fn from(value: i64) -> Self {
        Self::Int(value)
    }
}

impl From<i32> for Scalar {
    fn from(value: i32) -> Self {
        Self::Int(i64::from(value))
    }
}

impl From<u64> for Scalar {
    fn from(value: u64) -> Self {
        Self::UInt(value)
    }
}

impl From<u32> for Scalar {
    fn from(value: u32) -> Self {
        Self::UInt(u64::from(value))
    }
}

impl From<f64> for Scalar {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

impl From<f32> for Scalar {
    fn from(value: f32) -> Self {
        Self::Float(f64::from(value))
    }
}

/// Dense tensor shape.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    dimensions: Vec<usize>,
}

impl Shape {
    /// Creates a shape, rejecting no dimensions except platform overflow.
    ///
    /// # Errors
    /// Returns [`ErrorKind::InvalidShape`] when element count overflow occurs.
    pub fn new(dimensions: impl Into<Vec<usize>>) -> Result<Self> {
        let dimensions = dimensions.into();
        let mut numel = 1usize;
        for &dimension in &dimensions {
            numel = numel.checked_mul(dimension).ok_or_else(|| {
                Error::new(ErrorKind::InvalidShape, "shape element count overflow")
            })?;
        }
        Ok(Self { dimensions })
    }

    /// Creates a scalar shape.
    #[must_use]
    pub fn scalar() -> Self {
        Self {
            dimensions: Vec::new(),
        }
    }

    /// Returns the dimensions.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        &self.dimensions
    }

    /// Returns the rank.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.dimensions.len()
    }

    /// Reports whether this shape represents a scalar.
    #[must_use]
    pub fn is_scalar(&self) -> bool {
        self.dimensions.is_empty()
    }

    /// Returns the element count.
    #[must_use]
    pub fn numel(&self) -> usize {
        if self.dimensions.is_empty() {
            1
        } else {
            self.dimensions
                .iter()
                .try_fold(1usize, |a, &b| a.checked_mul(b))
                .unwrap_or(0)
        }
    }

    /// Reports whether any dimension is zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.dimensions.contains(&0)
    }
}

impl From<usize> for Shape {
    fn from(value: usize) -> Self {
        Self {
            dimensions: vec![value],
        }
    }
}

/// Dense tensor strides.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Strides {
    values: Vec<usize>,
}

impl Strides {
    /// Calculates contiguous strides from a shape.
    #[must_use]
    pub fn contiguous(shape: &Shape) -> Self {
        let mut values = vec![1usize; shape.rank()];
        let mut stride = 1usize;
        for dimension in (0..shape.rank()).rev() {
            values[dimension] = stride;
            stride = stride.saturating_mul(shape.dims()[dimension]);
        }
        Self { values }
    }

    /// Returns stride values.
    #[must_use]
    pub fn values(&self) -> &[usize] {
        &self.values
    }

    /// Creates strides from explicit values.
    #[must_use]
    pub fn from_values(values: Vec<usize>) -> Self {
        Self { values }
    }

    /// Calculates whether these strides describe a contiguous layout.
    #[must_use]
    pub fn is_contiguous(&self, shape: &Shape) -> bool {
        if shape.is_scalar() {
            return true;
        }
        if shape.is_empty() {
            return true;
        }
        let expected = Self::contiguous(shape);
        if expected.values == self.values {
            return true;
        }

        let mut stride = 1usize;
        for dimension in (0..shape.rank()).rev() {
            let size = shape.dims()[dimension];
            if size == 1 {
                continue;
            }
            if self.values[dimension] != stride {
                return false;
            }
            stride = stride.saturating_mul(size);
        }
        true
    }
}

/// Tensor construction options.
#[derive(Debug, Clone, Copy)]
pub struct TensorOptions {
    /// Tensor dtype.
    pub dtype: DType,
    /// Tensor device.
    pub device: Device,
    /// Tensor layout.
    pub layout: Layout,
}

impl TensorOptions {
    #[must_use]
    /// Creates CPU strided options for a dtype.
    pub const fn with_dtype(dtype: DType) -> Self {
        Self {
            dtype,
            device: Device::Cpu,
            layout: Layout::Strided,
        }
    }
}

/// An environment-independent benchmark or differential report header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReportHeader {
    /// Report schema version.
    pub schema_version: u32,
    /// Engine name.
    pub engine: String,
    /// Engine version.
    pub engine_version: String,
    /// Source revision.
    pub commit: String,
}

impl ReportHeader {
    /// Creates a new report header.
    #[must_use]
    pub fn new(commit: impl Into<String>) -> Self {
        Self {
            schema_version: 1,
            engine: "rustorch".to_owned(),
            engine_version: env!("CARGO_PKG_VERSION").to_owned(),
            commit: commit.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_has_documented_text() {
        assert_eq!(Status::Supported.to_string(), "supported");
        assert_eq!(Status::Unsupported.to_string(), "unsupported");
    }

    #[test]
    fn error_preserves_kind() {
        let error = Error::new(ErrorKind::UnsupportedOperator, "not implemented");
        assert_eq!(error.kind(), ErrorKind::UnsupportedOperator);
        assert_eq!(error.message(), "not implemented");
    }

    #[test]
    fn report_header_uses_schema_one() {
        let header = ReportHeader::new("test");
        assert_eq!(header.schema_version, 1);
        assert_eq!(header.engine, "rustorch");
        assert_eq!(header.commit, "test");
    }

    #[test]
    fn accelerator_device_contract_is_typed() {
        assert_eq!(Device::Cuda(0).name(), "cuda");
        assert_eq!(Device::Cuda(0).index(), Some(0));
        assert_eq!(Device::Cuda(0).to_string(), "cuda:0");
        assert!(Device::Mps(1).is_accelerator());
        assert!(BackendCapabilities::cpu().gemm);
        assert!(!BackendCapabilities::unavailable().gemm);
    }

    #[test]
    fn phase7_metadata_and_promotion_are_validated() {
        let promotion = promote_dtype(DType::Float16, DType::Float64);
        assert_eq!(promotion.output, Some(DType::Float64));
        let metadata = QuantizedMetadata::per_tensor(
            QuantizationScheme::PerTensorAffine,
            0.5,
            128,
            DType::UInt8,
            DType::Float32,
        )
        .unwrap();
        assert_eq!(metadata.scales, vec![0.5]);
        assert_eq!(metadata.zero_points, vec![128]);
        assert_eq!(
            DType::promote(DType::Float32, DType::Float64),
            Some(DType::Float64)
        );
        assert!(QuantizedMetadata::per_tensor(
            QuantizationScheme::PerTensorAffine,
            0.0,
            0,
            DType::Int8,
            DType::Float32,
        )
        .is_err());

        let mut loss_scale = LossScaleState::default();
        loss_scale.update(true);
        assert!(loss_scale.overflow);
        assert_eq!(loss_scale.scale, 32768.0);
    }
}
