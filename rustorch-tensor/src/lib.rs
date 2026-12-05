//! Dense CPU tensors, shape metadata, views, and basic operators.

#![forbid(unsafe_code)]
#![allow(clippy::pedantic)]

use rustorch_core::{
    DType, Device, Error, ErrorKind, Layout, Result, Scalar, Shape, Strides, TensorOptions,
};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::sync::Mutex;

static NEXT_GRAD_ID: AtomicU64 = AtomicU64::new(1);
const MAX_SPARSE_ENTRIES: usize = 1_000_000;
const MAX_SPARSE_MAJOR_SIZE: usize = 1_000_000;
thread_local! {
    static GRAD_ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Controls whether operations construct an autograd graph.
#[derive(Debug)]
pub struct GradModeGuard {
    previous: bool,
}

impl Drop for GradModeGuard {
    fn drop(&mut self) {
        GRAD_ENABLED.with(|enabled| enabled.set(self.previous));
    }
}

/// Disables graph construction for the duration of the returned guard.
#[must_use]
pub fn no_grad() -> GradModeGuard {
    let previous = GRAD_ENABLED.with(|enabled| enabled.replace(false));
    GradModeGuard { previous }
}

/// Enables graph construction for the duration of the returned guard.
#[must_use]
pub fn enable_grad() -> GradModeGuard {
    let previous = GRAD_ENABLED.with(|enabled| enabled.replace(true));
    GradModeGuard { previous }
}

/// Returns whether graph construction is enabled.
#[must_use]
pub fn grad_enabled() -> bool {
    GRAD_ENABLED.with(|enabled| enabled.get())
}

/// Deterministic CPU pseudo-random number generator.
#[derive(Debug, Clone)]
pub struct CPUGenerator {
    state: u64,
}

impl CPUGenerator {
    /// Creates a generator with an explicit seed.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x4d595df4d0f33173 } else { seed },
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.state
    }

    /// Returns a uniform float64 value in `[0, 1)`.
    pub fn uniform_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    /// Fills a tensor with independent uniform values.
    pub fn uniform(&mut self, tensor: &mut Tensor, low: f64, high: f64) -> Result<()> {
        if !low.is_finite() || !high.is_finite() || high < low {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "uniform bounds must be finite and high >= low",
            ));
        }
        let values: Vec<f64> = (0..tensor.numel())
            .map(|_| low + (high - low) * self.uniform_unit())
            .collect();
        tensor.fill_from_f64_values(&values)
    }

    /// Fills a tensor with a Box-Muller normal distribution.
    pub fn normal(&mut self, tensor: &mut Tensor, mean: f64, stddev: f64) -> Result<()> {
        if !stddev.is_finite() || stddev < 0.0 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "normal standard deviation must be finite and non-negative",
            ));
        }
        let mut values = Vec::with_capacity(tensor.numel());
        let mut index = 0;
        while index < tensor.numel() {
            let u1 = self.uniform_unit().max(f64::MIN_POSITIVE);
            let u2 = self.uniform_unit();
            let radius = (-2.0 * u1.ln()).sqrt();
            let angle = 2.0 * std::f64::consts::PI * u2;
            values.push(mean + stddev * radius * angle.cos());
            index += 1;
            if index < tensor.numel() {
                values.push(mean + stddev * radius * angle.sin());
                index += 1;
            }
        }
        values.truncate(tensor.numel());
        tensor.fill_from_f64_values(&values)
    }

    /// Returns the raw generator seed state.
    #[must_use]
    pub fn state(&self) -> u64 {
        self.state
    }

    /// Restores a raw generator state.
    pub fn set_state(&mut self, state: u64) {
        self.state = state;
    }
}

#[derive(Debug, Clone)]
enum Storage {
    Bool(Vec<bool>),
    Int8(Vec<i8>),
    UInt8(Vec<u8>),
    Int16(Vec<i16>),
    UInt16(Vec<u16>),
    Int32(Vec<i32>),
    UInt32(Vec<u32>),
    Int64(Vec<i64>),
    UInt64(Vec<u64>),
    Float16(Vec<u16>),
    BFloat16(Vec<u16>),
    Float32(Vec<f32>),
    Float64(Vec<f64>),
}

impl Storage {
    fn len(&self) -> usize {
        match self {
            Self::Bool(values) => values.len(),
            Self::Int8(values) => values.len(),
            Self::UInt8(values) => values.len(),
            Self::Int16(values) => values.len(),
            Self::UInt16(values) => values.len(),
            Self::Int32(values) => values.len(),
            Self::UInt32(values) => values.len(),
            Self::Int64(values) => values.len(),
            Self::UInt64(values) => values.len(),
            Self::Float16(values) => values.len(),
            Self::BFloat16(values) => values.len(),
            Self::Float32(values) => values.len(),
            Self::Float64(values) => values.len(),
        }
    }

    fn dtype(&self) -> DType {
        match self {
            Self::Bool(_) => DType::Bool,
            Self::Int8(_) => DType::Int8,
            Self::UInt8(_) => DType::UInt8,
            Self::Int16(_) => DType::Int16,
            Self::UInt16(_) => DType::UInt16,
            Self::Int32(_) => DType::Int32,
            Self::UInt32(_) => DType::UInt32,
            Self::Int64(_) => DType::Int64,
            Self::UInt64(_) => DType::UInt64,
            Self::Float16(_) => DType::Float16,
            Self::BFloat16(_) => DType::BFloat16,
            Self::Float32(_) => DType::Float32,
            Self::Float64(_) => DType::Float64,
        }
    }

    fn scalar_f64(&self, index: usize) -> Option<f64> {
        match self {
            Self::Bool(values) => values.get(index).map(|value| f64::from(*value)),
            Self::Int8(values) => values.get(index).map(|value| f64::from(*value)),
            Self::UInt8(values) => values.get(index).map(|value| f64::from(*value)),
            Self::Int16(values) => values.get(index).map(|value| f64::from(*value)),
            Self::UInt16(values) => values.get(index).map(|value| f64::from(*value)),
            Self::Int32(values) => values.get(index).map(|value| f64::from(*value)),
            Self::UInt32(values) => values.get(index).map(|value| f64::from(*value)),
            Self::Int64(values) => values.get(index).map(|value| *value as f64),
            Self::UInt64(values) => values.get(index).map(|value| *value as f64),
            Self::Float16(values) => values.get(index).map(|value| f32_from_half(*value) as f64),
            Self::BFloat16(values) => values
                .get(index)
                .map(|value| f32_from_bfloat(*value) as f64),
            Self::Float32(values) => values.get(index).map(|value| f64::from(*value)),
            Self::Float64(values) => values.get(index).copied(),
        }
    }

    fn set(&mut self, index: usize, scalar: Scalar) -> Result<()> {
        match (self, scalar) {
            (Self::Bool(values), Scalar::Bool(value)) => values[index] = value,
            (Self::Bool(values), Scalar::Int(value)) => values[index] = value != 0,
            (Self::Bool(values), Scalar::UInt(value)) => values[index] = value != 0,
            (Self::Bool(values), Scalar::Float(value)) => values[index] = value != 0.0,
            (Self::Int8(values), Scalar::Int(value)) => {
                values[index] = i8::try_from(value).map_err(|_| cast_error("int8"))?;
            }
            (Self::Int8(values), Scalar::Float(value)) => {
                values[index] = i8::try_from(value as i64).map_err(|_| cast_error("int8"))?;
            }
            (Self::Int8(values), Scalar::UInt(value)) => {
                values[index] = i8::try_from(value).map_err(|_| cast_error("int8"))?;
            }
            (Self::UInt8(values), Scalar::UInt(value)) => {
                values[index] = u8::try_from(value).map_err(|_| cast_error("uint8"))?;
            }
            (Self::UInt8(values), Scalar::Int(value)) => {
                values[index] = u8::try_from(value).map_err(|_| cast_error("uint8"))?;
            }
            (Self::UInt8(values), Scalar::Float(value)) => {
                values[index] = u8::try_from(value as u64).map_err(|_| cast_error("uint8"))?;
            }
            (Self::Int16(values), Scalar::Int(value)) => {
                values[index] = i16::try_from(value).map_err(|_| cast_error("int16"))?;
            }
            (Self::Int16(values), Scalar::Float(value)) => {
                values[index] = i16::try_from(value as i64).map_err(|_| cast_error("int16"))?;
            }
            (Self::Int16(values), Scalar::UInt(value)) => {
                values[index] = i16::try_from(value).map_err(|_| cast_error("int16"))?;
            }
            (Self::UInt16(values), Scalar::UInt(value)) => {
                values[index] = u16::try_from(value).map_err(|_| cast_error("uint16"))?;
            }
            (Self::UInt16(values), Scalar::Int(value)) => {
                values[index] = u16::try_from(value).map_err(|_| cast_error("uint16"))?;
            }
            (Self::UInt16(values), Scalar::Float(value)) => {
                values[index] = u16::try_from(value as u64).map_err(|_| cast_error("uint16"))?;
            }
            (Self::Int32(values), Scalar::Int(value)) => {
                values[index] = i32::try_from(value).map_err(|_| cast_error("int32"))?;
            }
            (Self::Int32(values), Scalar::Float(value)) => {
                values[index] = i32::try_from(value as i64).map_err(|_| cast_error("int32"))?;
            }
            (Self::Int32(values), Scalar::UInt(value)) => {
                values[index] = i32::try_from(value).map_err(|_| cast_error("int32"))?;
            }
            (Self::UInt32(values), Scalar::UInt(value)) => {
                values[index] = u32::try_from(value).map_err(|_| cast_error("uint32"))?;
            }
            (Self::UInt32(values), Scalar::Int(value)) => {
                values[index] = u32::try_from(value).map_err(|_| cast_error("uint32"))?;
            }
            (Self::UInt32(values), Scalar::Float(value)) => {
                values[index] = u32::try_from(value as u64).map_err(|_| cast_error("uint32"))?;
            }
            (Self::Int64(values), Scalar::Int(value)) => values[index] = value,
            (Self::Int64(values), Scalar::Float(value)) => values[index] = value as i64,
            (Self::Int64(values), Scalar::UInt(value)) => {
                values[index] = i64::try_from(value).map_err(|_| cast_error("int64"))?;
            }
            (Self::UInt64(values), Scalar::UInt(value)) => values[index] = value,
            (Self::UInt64(values), Scalar::Int(value)) => {
                values[index] = u64::try_from(value).map_err(|_| cast_error("uint64"))?;
            }
            (Self::UInt64(values), Scalar::Float(value)) => {
                values[index] = value as u64;
            }
            (Self::Float32(values), Scalar::Float(value)) => {
                if !value.is_finite() {
                    values[index] = value as f32;
                } else {
                    let converted = value as f32;
                    if converted.is_infinite() {
                        return Err(cast_error("float32"));
                    }
                    values[index] = converted;
                }
            }
            (Self::Float32(values), Scalar::Int(value)) => values[index] = value as f32,
            (Self::Float32(values), Scalar::UInt(value)) => values[index] = value as f32,
            (Self::Float64(values), Scalar::Float(value)) => values[index] = value,
            (Self::Float64(values), Scalar::Int(value)) => values[index] = value as f64,
            (Self::Float64(values), Scalar::UInt(value)) => values[index] = value as f64,
            (Self::Float16(values), scalar) => {
                values[index] = half_from_f64(scalar_to_f64(scalar));
            }
            (Self::BFloat16(values), scalar) => {
                values[index] = bfloat_from_f64(scalar_to_f64(scalar));
            }
            _ => {
                return Err(Error::new(
                    ErrorKind::DtypeMismatch,
                    "unsupported scalar conversion",
                ))
            }
        }
        Ok(())
    }
}

fn cast_error(dtype: &str) -> Error {
    Error::new(
        ErrorKind::DtypeMismatch,
        format!("value cannot be represented as {dtype}"),
    )
}

fn scalar_to_f64(scalar: Scalar) -> f64 {
    match scalar {
        Scalar::Bool(value) => f64::from(value),
        Scalar::Int(value) => value as f64,
        Scalar::UInt(value) => value as f64,
        Scalar::Float(value) => value,
    }
}

fn normalize_dim(dim: isize, rank: usize) -> Result<usize> {
    if rank == 0 {
        return Err(Error::new(
            ErrorKind::InvalidIndex,
            "scalar tensors have no reduction dimension",
        ));
    }
    let dim = if dim < 0 { rank as isize + dim } else { dim };
    if dim < 0 || dim as usize >= rank {
        Err(Error::new(
            ErrorKind::InvalidIndex,
            "reduction dimension is out of range",
        ))
    } else {
        Ok(dim as usize)
    }
}

fn reduction_output_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Bool
        | DType::Int8
        | DType::UInt8
        | DType::Int16
        | DType::UInt16
        | DType::Int32
        | DType::UInt32
        | DType::Int64
        | DType::UInt64 => DType::Int64,
        _ => dtype,
    }
}

fn f32_from_half(value: u16) -> f32 {
    let sign = (value as u32 & 0x8000) << 16;
    let exponent = (value as u32 >> 10) & 0x1f;
    let fraction = value as u32 & 0x3ff;
    let bits = if exponent == 0 {
        if fraction == 0 {
            sign
        } else {
            let mut mantissa = fraction;
            let mut exponent32 = 113u32;
            while mantissa & 0x400 == 0 {
                mantissa <<= 1;
                exponent32 -= 1;
            }
            mantissa &= 0x3ff;
            sign | ((exponent32 << 23) | (mantissa << 13))
        }
    } else if exponent == 0x1f {
        sign | 0x7f80_0000 | (fraction << 13)
    } else {
        sign | (((exponent + 112) << 23) | (fraction << 13))
    };
    f32::from_bits(bits)
}

fn half_from_f64(value: f64) -> u16 {
    half_from_f32(value as f32)
}

fn half_from_f32(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let mut exponent = ((bits >> 23) & 0xff) as i32;
    let mut fraction = bits & 0x7f_ff_ff;
    if exponent == 255 {
        return sign as u16 | 0x7c00 | if fraction != 0 { 1 } else { 0 };
    }
    exponent -= 127;
    if exponent > 15 {
        return sign as u16 | 0x7c00;
    }
    if exponent < -24 {
        return sign as u16;
    }
    if exponent < -14 {
        fraction |= 0x800000;
        let shift = -14 - exponent;
        return sign as u16 | ((fraction >> (shift + 13)) as u16);
    }
    let exponent16 = (exponent + 15) as u32;
    sign as u16 | ((exponent16 << 10) as u16) | ((fraction >> 13) as u16)
}

fn f32_from_bfloat(value: u16) -> f32 {
    f32::from_bits(u32::from(value) << 16)
}

fn bfloat_from_f64(value: f64) -> u16 {
    bfloat_from_f32(value as f32)
}

fn bfloat_from_f32(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

/// An operator recorded in a dynamic autograd graph.
#[derive(Debug, Clone)]
pub enum GradOp {
    /// Tensor-tensor addition.
    Add,
    /// Tensor-tensor subtraction.
    Sub,
    /// Tensor-tensor multiplication.
    Mul,
    /// Tensor-tensor division.
    Div,
    /// Unary negation.
    Neg,
    /// Scalar power.
    Pow(Scalar),
    /// Exponential.
    Exp,
    /// Natural logarithm.
    Log,
    /// Hyperbolic tangent.
    Tanh,
    /// Sine.
    Sin,
    /// Cosine.
    Cos,
    /// Square root.
    Sqrt,
    /// Reciprocal square root.
    Rsqrt,
    /// Floor.
    Floor,
    /// Ceiling.
    Ceil,
    /// Clamp.
    Clamp,
    /// Tensor-scalar addition.
    ScalarAdd(Scalar),
    /// Tensor-scalar multiplication.
    ScalarMul(Scalar),
    /// Full reduction.
    Sum,
    /// One-dimensional reduction.
    SumDim {
        /// Reduction dimension.
        dim: usize,
        /// Whether singleton result dimensions are retained.
        keepdim: bool,
    },
    /// Mean over one dimension.
    MeanDim {
        /// Reduction dimension.
        dim: usize,
        /// Whether singleton result dimensions are retained.
        keepdim: bool,
    },
    /// Matrix multiplication.
    Matmul,
    /// Batched matrix multiplication.
    Bmm,
    /// Softmax.
    Softmax {
        /// Softmax dimension.
        dim: usize,
    },
    /// Log-softmax.
    LogSoftmax {
        /// Log-softmax dimension.
        dim: usize,
    },
    /// Elementwise selection.
    Where,
    /// Shape reshape.
    Reshape,
    /// Two-axis transpose.
    Transpose {
        /// First transposed axis.
        dim0: usize,
        /// Second transposed axis.
        dim1: usize,
    },
    /// Arbitrary permutation.
    Permute {
        /// Output-axis to input-axis mapping.
        dims: Vec<usize>,
    },
    /// Concatenation along an axis.
    Cat {
        /// Concatenation axis.
        dim: usize,
        /// Length of each input along the concatenation axis.
        sizes: Vec<usize>,
    },
    /// Selection of indices along one dimension.
    IndexSelect {
        /// Selected dimension.
        dim: usize,
        /// Indices used by the forward operation.
        indices: Vec<usize>,
    },
    /// Gathered indices along one dimension.
    Gather {
        /// Gathered dimension.
        dim: usize,
        /// Index for each output element.
        indices: Vec<usize>,
    },
}

/// A node in the dynamic autograd graph.
#[derive(Debug, Clone)]
pub struct GradNode {
    id: u64,
    op: GradOp,
    inputs: Vec<Arc<Tensor>>,
    saved_versions: Vec<Option<u64>>,
}

impl GradNode {
    /// Returns the node identifier.
    #[must_use]
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Returns the recorded operator.
    #[must_use]
    pub fn op(&self) -> &GradOp {
        &self.op
    }

    /// Returns the recorded input tensors.
    #[must_use]
    pub fn inputs(&self) -> &[Arc<Tensor>] {
        &self.inputs
    }
}

#[derive(Debug)]
struct GradMeta {
    id: u64,
    requires_grad: bool,
    is_leaf: bool,
    grad_fn: Option<Arc<GradNode>>,
    grad: Arc<Mutex<Option<Arc<Tensor>>>>,
    retain_grad: bool,
}

impl Clone for GradMeta {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            requires_grad: self.requires_grad,
            is_leaf: self.is_leaf,
            grad_fn: self.grad_fn.clone(),
            grad: Arc::clone(&self.grad),
            retain_grad: self.retain_grad,
        }
    }
}

type GradientHook = Arc<dyn Fn(&Tensor) -> Result<Tensor> + Send + Sync>;

#[derive(Default)]
struct HookStore(Mutex<Vec<GradientHook>>);

impl fmt::Debug for HookStore {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.0.lock().map_or(0, |hooks| hooks.len());
        formatter
            .debug_struct("HookStore")
            .field("count", &count)
            .finish()
    }
}

/// A dense CPU tensor with PyTorch-style shape, strides, and storage offset.
#[derive(Debug)]
pub struct Tensor {
    storage: Arc<Storage>,
    shape: Shape,
    strides: Strides,
    storage_offset: usize,
    grad_meta: Arc<GradMeta>,
    version: Arc<AtomicU64>,
    hooks: Arc<HookStore>,
}

/// A CPU COO sparse tensor with coordinate-paired indices and values.
#[derive(Debug, Clone)]
pub struct CooTensor {
    shape: Shape,
    indices: Vec<Vec<usize>>,
    values: Storage,
}

impl CooTensor {
    /// Creates a validated COO tensor.
    ///
    /// # Errors
    /// Returns an error for rank, index, shape, length, allocation, or dtype
    /// validation failures.
    pub fn new(
        shape: impl Into<ShapeLike>,
        indices: &[Vec<usize>],
        values: &[f64],
        dtype: DType,
    ) -> Result<Self> {
        let shape = shape.into().resolve(values.len())?;
        if shape.rank() != 2 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "COO tensors in Phase 7 support rank-2 tensors",
            ));
        }
        if indices.len() != 2 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "COO indices must contain one row index and one column index",
            ));
        }
        if indices[0].len() != values.len() || indices[1].len() != values.len() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "COO index and value lengths must match",
            ));
        }
        if values.len() > MAX_SPARSE_ENTRIES {
            return Err(Error::new(
                ErrorKind::Allocation,
                "COO tensor exceeds the Phase 7 entry-count limit",
            ));
        }
        for (&row, &column) in indices[0].iter().zip(&indices[1]) {
            if row >= shape.dims()[0] || column >= shape.dims()[1] {
                return Err(Error::new(
                    ErrorKind::InvalidIndex,
                    "COO index is outside tensor shape",
                ));
            }
        }
        let storage = storage_from_f64_vec(dtype, &mut values.to_vec())?;
        Ok(Self {
            shape,
            indices: vec![indices[0].clone(), indices[1].clone()],
            values: storage,
        })
    }

    /// Creates a COO tensor from a dense tensor, retaining non-zero values.
    ///
    /// # Errors
    /// Returns an error unless the dense tensor is rank 2.
    pub fn from_dense(tensor: &Tensor) -> Result<Self> {
        if tensor.shape.rank() != 2 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "dense COO conversion supports rank-2 tensors",
            ));
        }
        let rows = tensor.shape.dims()[0];
        let columns = tensor.shape.dims()[1];
        let mut row_indices = Vec::new();
        let mut column_indices = Vec::new();
        let mut values = Vec::new();
        for row in 0..rows {
            for column in 0..columns {
                let value = tensor.get(&[row, column])?;
                if value != 0.0 {
                    row_indices.push(row);
                    column_indices.push(column);
                    values.push(value);
                }
            }
        }
        Self::new(
            tensor.shape.clone(),
            &[row_indices, column_indices],
            &values,
            tensor.dtype(),
        )
    }

    /// Returns the tensor shape.
    #[must_use]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns the COO row indices.
    #[must_use]
    pub fn rows(&self) -> &[usize] {
        &self.indices[0]
    }

    /// Returns the COO column indices.
    #[must_use]
    pub fn columns(&self) -> &[usize] {
        &self.indices[1]
    }

    /// Returns the logical number of sparse entries.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Returns the value dtype.
    #[must_use]
    pub fn dtype(&self) -> DType {
        self.values.dtype()
    }

    /// Coalesces duplicate coordinates by summing their values.
    ///
    /// # Errors
    /// Returns an error if COO storage cannot be rebuilt for the tensor dtype.
    pub fn coalesce(&mut self) -> Result<()> {
        let mut entries: std::collections::BTreeMap<(usize, usize), f64> =
            std::collections::BTreeMap::new();
        for (index, (&row, &column)) in self.indices[0].iter().zip(&self.indices[1]).enumerate() {
            let value = self.values.scalar_f64(index).unwrap_or(0.0);
            *entries.entry((row, column)).or_insert(0.0) += value;
        }
        let mut rows = Vec::with_capacity(entries.len());
        let mut columns = Vec::with_capacity(entries.len());
        let mut values = Vec::with_capacity(entries.len());
        for ((row, column), value) in entries {
            if value != 0.0 {
                rows.push(row);
                columns.push(column);
                values.push(value);
            }
        }
        self.indices = vec![rows, columns];
        self.values = storage_from_f64_vec(self.dtype(), &mut values)?;
        Ok(())
    }

    /// Converts the COO tensor to a dense tensor.
    ///
    /// # Errors
    /// Returns an error if a sparse value cannot be stored in the COO dtype.
    pub fn to_dense(&self) -> Result<Tensor> {
        let mut values = vec![0.0; self.shape.numel()];
        for (index, (&row, &column)) in self.indices[0].iter().zip(&self.indices[1]).enumerate() {
            let linear = row * self.shape.dims()[1] + column;
            values[linear] += self.values.scalar_f64(index).unwrap_or(0.0);
        }
        let storage = storage_from_f64_vec(self.dtype(), &mut values)?;
        Tensor::from_storage(storage, self.shape.clone())
    }

    /// Computes COO matrix multiplication with a dense rank-2 tensor.
    ///
    /// # Errors
    /// Returns an error for rank, dtype, or inner-dimension mismatches.
    pub fn matmul(&self, rhs: &Tensor) -> Result<Tensor> {
        if rhs.shape.rank() != 2 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "COO matmul requires a rank-2 dense right operand",
            ));
        }
        if rhs.dtype() != self.dtype() {
            return Err(Error::new(
                ErrorKind::DtypeMismatch,
                "COO and dense matmul dtypes must match",
            ));
        }
        if self.shape.dims()[1] != rhs.shape.dims()[0] {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "COO matmul inner dimensions do not match",
            ));
        }
        let rows = self.shape.dims()[0];
        let columns = rhs.shape.dims()[1];
        let output_shape = Shape::new(vec![rows, columns])?;
        let mut values = vec![0.0; output_shape.numel()];
        for (index, (&row, &column)) in self.indices[0].iter().zip(&self.indices[1]).enumerate() {
            let left = self.values.scalar_f64(index).unwrap_or(0.0);
            for rhs_column in 0..columns {
                values[row * columns + rhs_column] += left * rhs.get(&[column, rhs_column])?;
            }
        }
        let storage = storage_from_f64_vec(self.dtype(), &mut values)?;
        Tensor::from_storage(storage, output_shape)
    }

    /// Sums all sparse values.
    #[must_use]
    pub fn sum(&self) -> f64 {
        (0..self.values.len())
            .filter_map(|index| self.values.scalar_f64(index))
            .sum()
    }

    fn values_vec(&self) -> Result<Vec<f64>> {
        (0..self.values.len())
            .map(|index| {
                self.values.scalar_f64(index).ok_or_else(|| {
                    Error::new(
                        ErrorKind::InternalInvariant,
                        "COO value storage is inconsistent",
                    )
                })
            })
            .collect()
    }

    /// Reduces one matrix axis and returns a dense vector.
    pub fn sum_dim(&self, dim: usize) -> Result<Tensor> {
        if dim > 1 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "COO reduction dimension must be 0 or 1",
            ));
        }
        let output_len = self.shape.dims()[1 - dim];
        let mut values = vec![0.0; output_len];
        for (index, (&row, &column)) in self.rows().iter().zip(self.columns()).enumerate() {
            let output_index = if dim == 0 { column } else { row };
            values[output_index] += self.values.scalar_f64(index).ok_or_else(|| {
                Error::new(
                    ErrorKind::InternalInvariant,
                    "COO value storage is inconsistent",
                )
            })?;
        }
        let storage = storage_from_f64_vec(self.dtype(), &mut values)?;
        Tensor::from_storage(storage, Shape::new(vec![output_len])?)
    }

    /// Converts the COO tensor to compressed sparse row storage.
    pub fn to_csr(&self) -> Result<CsrTensor> {
        CsrTensor::from_coo(self)
    }

    /// Converts the COO tensor to compressed sparse column storage.
    pub fn to_csc(&self) -> Result<CscTensor> {
        CscTensor::from_coo(self)
    }
}

/// A rank-2 CPU sparse tensor in compressed sparse row (CSR) format.
#[derive(Debug, Clone)]
pub struct CsrTensor {
    shape: Shape,
    row_pointers: Vec<usize>,
    column_indices: Vec<usize>,
    values: Storage,
}

impl CsrTensor {
    /// Creates validated CSR storage.
    pub fn new(
        shape: impl Into<ShapeLike>,
        row_pointers: Vec<usize>,
        column_indices: Vec<usize>,
        values: Vec<f64>,
        dtype: DType,
    ) -> Result<Self> {
        let shape = shape.into().resolve_from_shape()?;
        if shape.rank() != 2 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "CSR requires a rank-2 shape and one row pointer per row plus one",
            ));
        }
        let pointer_len = compressed_pointer_len(shape.dims()[0], "CSR")?;
        if row_pointers.len() != pointer_len {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "CSR requires a rank-2 shape and one row pointer per row plus one",
            ));
        }
        validate_compressed_storage(
            &row_pointers,
            &column_indices,
            values.len(),
            shape.dims()[0],
            shape.dims()[1],
            "CSR",
        )?;
        let storage = storage_from_f64_vec(dtype, &mut values.clone())?;
        Ok(Self {
            shape,
            row_pointers,
            column_indices,
            values: storage,
        })
    }

    /// Converts a COO tensor, coalescing duplicates and sorting column indices.
    pub fn from_coo(coo: &CooTensor) -> Result<Self> {
        let mut coalesced = coo.clone();
        coalesced.coalesce()?;
        let rows = coalesced.shape.dims()[0];
        let mut row_pointers = vec![0usize; compressed_pointer_len(rows, "CSR")?];
        for &row in coalesced.rows() {
            row_pointers[row + 1] += 1;
        }
        for row in 0..rows {
            row_pointers[row + 1] += row_pointers[row];
        }
        let shape = coalesced.shape.clone();
        let column_indices = coalesced.columns().to_vec();
        let values = coalesced.values.clone();
        Ok(Self {
            shape,
            row_pointers,
            column_indices,
            values,
        })
    }

    /// Returns the logical tensor shape.
    #[must_use]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns row pointers.
    #[must_use]
    pub fn row_pointers(&self) -> &[usize] {
        &self.row_pointers
    }

    /// Returns column indices.
    #[must_use]
    pub fn column_indices(&self) -> &[usize] {
        &self.column_indices
    }

    /// Returns stored values as `f64` for inspection and serialization.
    pub fn values(&self) -> Result<Vec<f64>> {
        self.to_coo()?.values_vec()
    }

    /// Returns the number of stored entries.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Returns the values dtype.
    #[must_use]
    pub fn dtype(&self) -> DType {
        self.values.dtype()
    }

    /// Converts the CSR tensor to COO.
    pub fn to_coo(&self) -> Result<CooTensor> {
        let mut rows = Vec::with_capacity(self.nnz());
        let mut values = Vec::with_capacity(self.nnz());
        for row in 0..self.shape.dims()[0] {
            for index in self.row_pointers[row]..self.row_pointers[row + 1] {
                rows.push(row);
                values.push(self.values.scalar_f64(index).ok_or_else(|| {
                    Error::new(
                        ErrorKind::InternalInvariant,
                        "CSR value storage is inconsistent",
                    )
                })?);
            }
        }
        CooTensor::new(
            self.shape.clone(),
            &[rows, self.column_indices.clone()],
            &values,
            self.dtype(),
        )
    }

    /// Converts the CSR tensor to dense storage.
    pub fn to_dense(&self) -> Result<Tensor> {
        self.to_coo()?.to_dense()
    }

    /// Multiplies the CSR tensor by a dense rank-2 tensor.
    pub fn matmul(&self, rhs: &Tensor) -> Result<Tensor> {
        self.to_coo()?.matmul(rhs)
    }

    /// Multiplies CSR structure using differentiable values and a dense matrix.
    ///
    /// The caller supplies the values tensor in CSR storage order. Gradients
    /// accumulate into this dense one-dimensional values tensor and `rhs`.
    pub fn matmul_with_values(&self, values: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        let rows = self.shape.dims()[0];
        let columns = self.shape.dims()[1];
        if values.shape.dims() != [self.nnz()] {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "CSR values tensor must be one-dimensional and match nnz",
            ));
        }
        if values.dtype() != self.dtype() {
            return Err(Error::new(
                ErrorKind::DtypeMismatch,
                "CSR values tensor dtype must match the sparse matrix dtype",
            ));
        }
        if rhs.shape.rank() != 2 || rhs.shape.dims()[0] != columns {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "CSR matmul requires a dense right operand with matching inner dimension",
            ));
        }
        if rhs.dtype() != self.dtype() {
            return Err(Error::new(
                ErrorKind::DtypeMismatch,
                "CSR values and dense right operand dtypes must match",
            ));
        }

        let output_columns = rhs.shape.dims()[1];
        if rows == 0 {
            return Tensor::zeros(
                [rows, output_columns],
                TensorOptions::with_dtype(self.dtype()),
            );
        }
        let selected_rhs = rhs.index_select(0, &self.column_indices)?;
        let weighted_rhs = values.reshape([self.nnz(), 1])?.mul(&selected_rhs)?;
        let mut row_results = Vec::with_capacity(rows);
        for row in 0..rows {
            let positions =
                (self.row_pointers[row]..self.row_pointers[row + 1]).collect::<Vec<_>>();
            let row_values = weighted_rhs.index_select(0, &positions)?;
            row_results.push(row_values.sum_dim(0, false)?);
        }
        Tensor::stack(&row_results, 0)
    }

    /// Returns the sum of all stored values.
    pub fn sum(&self) -> f64 {
        (0..self.values.len())
            .filter_map(|index| self.values.scalar_f64(index))
            .sum()
    }

    /// Reduces one matrix axis and returns a dense vector.
    pub fn sum_dim(&self, dim: usize) -> Result<Tensor> {
        self.to_coo()?.sum_dim(dim)
    }

    /// Transposes the matrix and returns CSC storage.
    pub fn transpose(&self) -> Result<CscTensor> {
        CscTensor::from_coo(&transpose_coo(&self.to_coo()?)?)
    }

    /// Adds another CSR matrix while retaining sparse storage.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        Self::from_coo(&sparse_binary_coo(&self.to_coo()?, &rhs.to_coo()?, false)?)
    }

    /// Multiplies another CSR matrix elementwise while retaining sparse storage.
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        Self::from_coo(&sparse_binary_coo(&self.to_coo()?, &rhs.to_coo()?, true)?)
    }

    /// Adds a dense matrix and returns a dense result.
    pub fn add_dense(&self, rhs: &Tensor) -> Result<Tensor> {
        self.to_dense()?.add(rhs)
    }

    /// Multiplies a dense matrix elementwise and returns a dense result.
    pub fn mul_dense(&self, rhs: &Tensor) -> Result<Tensor> {
        self.to_dense()?.mul(rhs)
    }
}

/// A rank-2 CPU sparse tensor in compressed sparse column (CSC) format.
#[derive(Debug, Clone)]
pub struct CscTensor {
    shape: Shape,
    column_pointers: Vec<usize>,
    row_indices: Vec<usize>,
    values: Storage,
}

impl CscTensor {
    /// Creates validated CSC storage.
    pub fn new(
        shape: impl Into<ShapeLike>,
        column_pointers: Vec<usize>,
        row_indices: Vec<usize>,
        values: Vec<f64>,
        dtype: DType,
    ) -> Result<Self> {
        let shape = shape.into().resolve_from_shape()?;
        if shape.rank() != 2 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "CSC requires a rank-2 shape and one column pointer per column plus one",
            ));
        }
        let pointer_len = compressed_pointer_len(shape.dims()[1], "CSC")?;
        if column_pointers.len() != pointer_len {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "CSC requires a rank-2 shape and one column pointer per column plus one",
            ));
        }
        validate_compressed_storage(
            &column_pointers,
            &row_indices,
            values.len(),
            shape.dims()[1],
            shape.dims()[0],
            "CSC",
        )?;
        let storage = storage_from_f64_vec(dtype, &mut values.clone())?;
        Ok(Self {
            shape,
            column_pointers,
            row_indices,
            values: storage,
        })
    }

    /// Converts a COO tensor, coalescing duplicates and sorting row indices.
    pub fn from_coo(coo: &CooTensor) -> Result<Self> {
        let mut coalesced = coo.clone();
        coalesced.coalesce()?;
        let columns = coalesced.shape.dims()[1];
        let pointer_len = compressed_pointer_len(columns, "CSC")?;
        let mut entries = (0..coalesced.nnz())
            .map(|index| {
                (
                    coalesced.columns()[index],
                    coalesced.rows()[index],
                    coalesced.values.scalar_f64(index).ok_or_else(|| {
                        Error::new(
                            ErrorKind::InternalInvariant,
                            "COO value storage is inconsistent",
                        )
                    }),
                )
            })
            .collect::<Vec<_>>();
        let mut resolved = Vec::with_capacity(entries.len());
        for (column, row, value) in entries.drain(..) {
            resolved.push((column, row, value?));
        }
        resolved.sort_by_key(|(column, row, _)| (*column, *row));
        let mut column_pointers = vec![0usize; pointer_len];
        let mut row_indices = Vec::with_capacity(resolved.len());
        let mut values = Vec::with_capacity(resolved.len());
        for (column, row, value) in resolved {
            column_pointers[column + 1] += 1;
            row_indices.push(row);
            values.push(value);
        }
        for column in 0..columns {
            column_pointers[column + 1] += column_pointers[column];
        }
        let storage = storage_from_f64_vec(coalesced.dtype(), &mut values)?;
        Ok(Self {
            shape: coalesced.shape,
            column_pointers,
            row_indices,
            values: storage,
        })
    }

    /// Returns the logical tensor shape.
    #[must_use]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns column pointers.
    #[must_use]
    pub fn column_pointers(&self) -> &[usize] {
        &self.column_pointers
    }

    /// Returns row indices.
    #[must_use]
    pub fn row_indices(&self) -> &[usize] {
        &self.row_indices
    }

    /// Returns stored values as `f64` for inspection and serialization.
    pub fn values(&self) -> Result<Vec<f64>> {
        self.to_coo()?.values_vec()
    }

    /// Returns the number of stored entries.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Returns the values dtype.
    #[must_use]
    pub fn dtype(&self) -> DType {
        self.values.dtype()
    }

    /// Converts the CSC tensor to COO.
    pub fn to_coo(&self) -> Result<CooTensor> {
        let mut rows = Vec::with_capacity(self.nnz());
        let mut columns = Vec::with_capacity(self.nnz());
        let mut values = Vec::with_capacity(self.nnz());
        for column in 0..self.shape.dims()[1] {
            for index in self.column_pointers[column]..self.column_pointers[column + 1] {
                columns.push(column);
                rows.push(self.row_indices[index]);
                values.push(self.values.scalar_f64(index).ok_or_else(|| {
                    Error::new(
                        ErrorKind::InternalInvariant,
                        "CSC value storage is inconsistent",
                    )
                })?);
            }
        }
        CooTensor::new(self.shape.clone(), &[rows, columns], &values, self.dtype())
    }

    /// Converts the CSC tensor to dense storage.
    pub fn to_dense(&self) -> Result<Tensor> {
        self.to_coo()?.to_dense()
    }

    /// Multiplies the CSC tensor by a dense rank-2 tensor.
    pub fn matmul(&self, rhs: &Tensor) -> Result<Tensor> {
        self.to_coo()?.matmul(rhs)
    }

    /// Returns the sum of all stored values.
    pub fn sum(&self) -> f64 {
        (0..self.values.len())
            .filter_map(|index| self.values.scalar_f64(index))
            .sum()
    }

    /// Reduces one matrix axis and returns a dense vector.
    pub fn sum_dim(&self, dim: usize) -> Result<Tensor> {
        self.to_coo()?.sum_dim(dim)
    }

    /// Transposes the matrix and returns CSR storage.
    pub fn transpose(&self) -> Result<CsrTensor> {
        CsrTensor::from_coo(&transpose_coo(&self.to_coo()?)?)
    }

    /// Adds another CSC matrix while retaining sparse storage.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        Self::from_coo(&sparse_binary_coo(&self.to_coo()?, &rhs.to_coo()?, false)?)
    }

    /// Multiplies another CSC matrix elementwise while retaining sparse storage.
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        Self::from_coo(&sparse_binary_coo(&self.to_coo()?, &rhs.to_coo()?, true)?)
    }

    /// Adds a dense matrix and returns a dense result.
    pub fn add_dense(&self, rhs: &Tensor) -> Result<Tensor> {
        self.to_dense()?.add(rhs)
    }

    /// Multiplies a dense matrix elementwise and returns a dense result.
    pub fn mul_dense(&self, rhs: &Tensor) -> Result<Tensor> {
        self.to_dense()?.mul(rhs)
    }
}

fn transpose_coo(coo: &CooTensor) -> Result<CooTensor> {
    CooTensor::new(
        [coo.shape.dims()[1], coo.shape.dims()[0]],
        &[coo.columns().to_vec(), coo.rows().to_vec()],
        &coo.values_vec()?,
        coo.dtype(),
    )
}

fn sparse_binary_coo(lhs: &CooTensor, rhs: &CooTensor, multiply: bool) -> Result<CooTensor> {
    if lhs.shape != rhs.shape {
        return Err(Error::new(
            ErrorKind::InvalidShape,
            "sparse operands must have identical shapes",
        ));
    }
    if lhs.dtype() != rhs.dtype() {
        return Err(Error::new(
            ErrorKind::DtypeMismatch,
            "sparse operands must have identical dtypes",
        ));
    }
    let mut left = lhs.clone();
    let mut right = rhs.clone();
    left.coalesce()?;
    right.coalesce()?;
    let mut entries = std::collections::BTreeMap::new();
    for (index, (&row, &column)) in left.rows().iter().zip(left.columns()).enumerate() {
        entries.insert(
            (row, column),
            left.values.scalar_f64(index).ok_or_else(|| {
                Error::new(
                    ErrorKind::InternalInvariant,
                    "sparse value storage is inconsistent",
                )
            })?,
        );
    }
    if multiply {
        let mut rows = Vec::new();
        let mut columns = Vec::new();
        let mut values = Vec::new();
        for (index, (&row, &column)) in right.rows().iter().zip(right.columns()).enumerate() {
            if let Some(left_value) = entries.get(&(row, column)) {
                rows.push(row);
                columns.push(column);
                values.push(
                    left_value
                        * right.values.scalar_f64(index).ok_or_else(|| {
                            Error::new(
                                ErrorKind::InternalInvariant,
                                "sparse value storage is inconsistent",
                            )
                        })?,
                );
            }
        }
        CooTensor::new(lhs.shape.clone(), &[rows, columns], &values, lhs.dtype())
    } else {
        for (index, (&row, &column)) in right.rows().iter().zip(right.columns()).enumerate() {
            let value = right.values.scalar_f64(index).ok_or_else(|| {
                Error::new(
                    ErrorKind::InternalInvariant,
                    "sparse value storage is inconsistent",
                )
            })?;
            *entries.entry((row, column)).or_insert(0.0) += value;
        }
        let (mut rows, mut columns, mut values) = (Vec::new(), Vec::new(), Vec::new());
        for ((row, column), value) in entries {
            rows.push(row);
            columns.push(column);
            values.push(value);
        }
        CooTensor::new(lhs.shape.clone(), &[rows, columns], &values, lhs.dtype())
    }
}

fn validate_compressed_storage(
    pointers: &[usize],
    indices: &[usize],
    values_len: usize,
    major_size: usize,
    minor_size: usize,
    format: &str,
) -> Result<()> {
    if pointers.len() != compressed_pointer_len(major_size, format)?
        || pointers.first() != Some(&0)
        || pointers.last() != Some(&values_len)
        || indices.len() != values_len
        || values_len > MAX_SPARSE_ENTRIES
    {
        return Err(Error::new(
            ErrorKind::InvalidShape,
            format!("{format} pointer and value lengths are inconsistent"),
        ));
    }
    if pointers.windows(2).any(|window| window[0] > window[1]) {
        return Err(Error::new(
            ErrorKind::InvalidShape,
            format!("{format} pointers must be nondecreasing"),
        ));
    }
    if pointers.windows(2).any(|window| {
        indices[window[0]..window[1]]
            .windows(2)
            .any(|pair| pair[0] > pair[1])
    }) {
        return Err(Error::new(
            ErrorKind::InvalidShape,
            format!("{format} minor indices must be sorted within each segment"),
        ));
    }
    if indices.iter().any(|index| *index >= minor_size) {
        return Err(Error::new(
            ErrorKind::InvalidIndex,
            format!("{format} minor index is outside tensor shape"),
        ));
    }
    Ok(())
}

fn compressed_pointer_len(major_size: usize, format: &str) -> Result<usize> {
    if major_size > MAX_SPARSE_MAJOR_SIZE {
        return Err(Error::new(
            ErrorKind::Allocation,
            format!("{format} major dimension exceeds the configured limit"),
        ));
    }
    major_size.checked_add(1).ok_or_else(|| {
        Error::new(
            ErrorKind::InvalidShape,
            format!("{format} pointer length overflow"),
        )
    })
}

/// CPU quantized tensor storage plus scale/zero-point metadata.
#[derive(Debug, Clone)]
pub struct QuantizedTensor {
    storage: Storage,
    shape: Shape,
    metadata: rustorch_core::QuantizedMetadata,
}

impl QuantizedTensor {
    fn from_storage(
        storage: Storage,
        shape: Shape,
        metadata: rustorch_core::QuantizedMetadata,
    ) -> Result<Self> {
        if storage.len() != shape.numel() {
            return Err(Error::new(
                ErrorKind::Allocation,
                "quantized storage length does not match tensor shape",
            ));
        }
        Ok(Self {
            storage,
            shape,
            metadata,
        })
    }

    /// Returns the quantized tensor shape.
    #[must_use]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns quantized metadata.
    #[must_use]
    pub fn metadata(&self) -> &rustorch_core::QuantizedMetadata {
        &self.metadata
    }

    /// Returns quantized integer values.
    #[must_use]
    pub fn int_values(&self) -> Vec<i64> {
        (0..self.storage.len())
            .filter_map(|index| self.storage.scalar_f64(index).map(|value| value as i64))
            .collect()
    }

    /// Dequantizes storage to the configured floating-point dtype.
    pub fn dequantize(&self) -> Result<Tensor> {
        validate_quantization_metadata(&self.shape, &self.metadata)?;
        let mut values = Vec::with_capacity(self.storage.len());
        for index in 0..self.storage.len() {
            let quantized = self.storage.scalar_f64(index).unwrap_or(0.0);
            let (scale, zero_point) = quantization_parameters(&self.shape, &self.metadata, index)?;
            values.push((quantized - zero_point as f64) * scale);
        }
        let storage = storage_from_f64_vec(self.metadata.dequantized_dtype, &mut values)?;
        Tensor::from_storage(storage, self.shape.clone())
    }
}

fn validate_quantization_metadata(
    shape: &Shape,
    metadata: &rustorch_core::QuantizedMetadata,
) -> Result<()> {
    let is_per_channel = matches!(
        metadata.scheme,
        rustorch_core::QuantizationScheme::PerChannelAffine
            | rustorch_core::QuantizationScheme::PerChannelSymmetric
    );
    if metadata.scales.is_empty()
        || metadata.scales.len() != metadata.zero_points.len()
        || metadata
            .scales
            .iter()
            .any(|scale| !scale.is_finite() || *scale <= 0.0)
    {
        return Err(Error::new(
            ErrorKind::InvalidShape,
            "quantization metadata has invalid scales or zero points",
        ));
    }
    match (is_per_channel, metadata.axis) {
        (true, Some(axis)) if axis < shape.rank() => {
            if metadata.scales.len() != shape.dims()[axis] {
                return Err(Error::new(
                    ErrorKind::InvalidShape,
                    "per-channel metadata length must match the selected tensor axis",
                ));
            }
        }
        (false, None) if metadata.scales.len() == 1 => {}
        _ => {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "quantization scheme and axis metadata are inconsistent",
            ));
        }
    }
    if matches!(
        metadata.scheme,
        rustorch_core::QuantizationScheme::PerTensorSymmetric
            | rustorch_core::QuantizationScheme::PerChannelSymmetric
    ) && metadata
        .zero_points
        .iter()
        .any(|zero_point| *zero_point != 0)
    {
        return Err(Error::new(
            ErrorKind::InvalidShape,
            "symmetric quantization requires zero points of zero",
        ));
    }
    let (minimum, maximum) = match metadata.quantized_dtype {
        DType::Int8 => (-128i64, 127i64),
        DType::UInt8 => (0i64, 255i64),
        _ => {
            return Err(Error::new(
                ErrorKind::UnsupportedDtype,
                "quantized storage is limited to int8 and uint8",
            ));
        }
    };
    if metadata
        .zero_points
        .iter()
        .any(|zero_point| *zero_point < minimum || *zero_point > maximum)
    {
        return Err(Error::new(
            ErrorKind::InvalidShape,
            "quantized zero point is outside the storage dtype range",
        ));
    }
    Ok(())
}

fn quantization_parameters(
    shape: &Shape,
    metadata: &rustorch_core::QuantizedMetadata,
    flat_index: usize,
) -> Result<(f64, i64)> {
    let channel = if let Some(axis) = metadata.axis {
        let stride = shape.dims()[axis + 1..]
            .iter()
            .try_fold(1usize, |stride, dimension| stride.checked_mul(*dimension))
            .ok_or_else(|| {
                Error::new(ErrorKind::InvalidShape, "quantization axis stride overflow")
            })?;
        (flat_index / stride) % shape.dims()[axis]
    } else {
        0
    };
    let scale = *metadata.scales.get(channel).ok_or_else(|| {
        Error::new(
            ErrorKind::InvalidShape,
            "quantization channel index is out of range",
        )
    })?;
    let zero_point = *metadata.zero_points.get(channel).ok_or_else(|| {
        Error::new(
            ErrorKind::InvalidShape,
            "quantization zero-point index is out of range",
        )
    })?;
    Ok((scale, zero_point))
}

impl Tensor {
    fn from_storage(storage: Storage, shape: Shape) -> Result<Self> {
        let numel = shape.numel();
        if storage.len() < numel {
            return Err(Error::new(
                ErrorKind::Allocation,
                "storage is smaller than tensor shape",
            ));
        }
        let strides = Strides::contiguous(&shape);
        let grad_meta = Arc::new(GradMeta {
            id: NEXT_GRAD_ID.fetch_add(1, Ordering::Relaxed),
            requires_grad: false,
            is_leaf: true,
            grad_fn: None,
            grad: Arc::new(Mutex::new(None)),
            retain_grad: false,
        });
        Ok(Self {
            storage: Arc::new(storage),
            shape,
            strides,
            storage_offset: 0,
            grad_meta,
            version: Arc::new(AtomicU64::new(0)),
            hooks: Arc::new(HookStore::default()),
        })
    }

    fn view(
        storage: Arc<Storage>,
        shape: Shape,
        strides: Strides,
        storage_offset: usize,
        version: Arc<AtomicU64>,
        hooks: Arc<HookStore>,
    ) -> Result<Self> {
        let needed = view_storage_size(&shape, &strides, storage_offset)?;
        if needed > storage.len() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "view storage bounds exceed storage length",
            ));
        }
        Ok(Self {
            storage,
            shape,
            strides,
            storage_offset,
            grad_meta: Arc::new(GradMeta {
                id: NEXT_GRAD_ID.fetch_add(1, Ordering::Relaxed),
                requires_grad: false,
                is_leaf: true,
                grad_fn: None,
                grad: Arc::new(Mutex::new(None)),
                retain_grad: false,
            }),
            version,
            hooks,
        })
    }

    /// Creates a scalar tensor.
    pub fn scalar(value: impl Into<Scalar>) -> Result<Self> {
        let scalar = value.into();
        let storage = storage_full(
            match scalar {
                Scalar::Bool(_) => DType::Bool,
                Scalar::Int(_) => DType::Int64,
                Scalar::UInt(_) => DType::UInt64,
                Scalar::Float(_) => DType::Float64,
            },
            1,
            scalar,
        )?;
        Self::from_storage(storage, Shape::scalar())
    }

    /// Creates a float32 tensor from a slice.
    pub fn from_slice_f32(values: &[f32], shape: impl Into<ShapeLike>) -> Result<Self> {
        let shape = shape.into().resolve(values.len())?;
        if shape.numel() != values.len() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "slice length does not match tensor shape",
            ));
        }
        Self::from_storage(Storage::Float32(values.to_vec()), shape)
    }

    /// Creates a float64 tensor from a slice.
    pub fn from_slice_f64(values: &[f64], shape: impl Into<ShapeLike>) -> Result<Self> {
        let shape = shape.into().resolve(values.len())?;
        if shape.numel() != values.len() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "slice length does not match tensor shape",
            ));
        }
        Self::from_storage(Storage::Float64(values.to_vec()), shape)
    }

    /// Creates an i64 tensor from a slice.
    pub fn from_slice_i64(values: &[i64], shape: impl Into<ShapeLike>) -> Result<Self> {
        let shape = shape.into().resolve(values.len())?;
        if shape.numel() != values.len() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "slice length does not match tensor shape",
            ));
        }
        Self::from_storage(Storage::Int64(values.to_vec()), shape)
    }

    /// Creates an i32 tensor from a slice.
    pub fn from_slice_i32(values: &[i32], shape: impl Into<ShapeLike>) -> Result<Self> {
        let shape = shape.into().resolve(values.len())?;
        if shape.numel() != values.len() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "slice length does not match tensor shape",
            ));
        }
        Self::from_storage(Storage::Int32(values.to_vec()), shape)
    }

    /// Creates a uint8 tensor from a slice.
    pub fn from_slice_u8(values: &[u8], shape: impl Into<ShapeLike>) -> Result<Self> {
        let shape = shape.into().resolve(values.len())?;
        if shape.numel() != values.len() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "slice length does not match tensor shape",
            ));
        }
        Self::from_storage(Storage::UInt8(values.to_vec()), shape)
    }

    /// Creates a boolean tensor from a slice.
    pub fn from_slice_bool(values: &[bool], shape: impl Into<ShapeLike>) -> Result<Self> {
        let shape = shape.into().resolve(values.len())?;
        if shape.numel() != values.len() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "slice length does not match tensor shape",
            ));
        }
        Self::from_storage(Storage::Bool(values.to_vec()), shape)
    }

    /// Creates a tensor filled with a scalar value.
    pub fn full(
        shape: impl Into<ShapeLike>,
        value: impl Into<Scalar>,
        options: TensorOptions,
    ) -> Result<Self> {
        let shape = shape.into().resolve_from_shape()?;
        let numel = shape.numel();
        let scalar = value.into();
        let storage = storage_full(options.dtype, numel, scalar)?;
        Self::from_storage(storage, shape)
    }

    /// Creates a tensor filled with zeros.
    pub fn zeros(shape: impl Into<ShapeLike>, options: TensorOptions) -> Result<Self> {
        let scalar = match options.dtype {
            DType::Bool => Scalar::Bool(false),
            DType::UInt8 | DType::UInt16 | DType::UInt32 | DType::UInt64 => Scalar::UInt(0),
            DType::Float16 | DType::BFloat16 | DType::Float32 | DType::Float64 => {
                Scalar::Float(0.0)
            }
            _ => Scalar::Int(0),
        };
        Self::full(shape, scalar, options)
    }

    /// Creates a tensor filled with ones.
    pub fn ones(shape: impl Into<ShapeLike>, options: TensorOptions) -> Result<Self> {
        let scalar = match options.dtype {
            DType::Bool => Scalar::Bool(true),
            DType::UInt8 | DType::UInt16 | DType::UInt32 | DType::UInt64 => Scalar::UInt(1),
            DType::Float16 | DType::BFloat16 | DType::Float32 | DType::Float64 => {
                Scalar::Float(1.0)
            }
            _ => Scalar::Int(1),
        };
        Self::full(shape, scalar, options)
    }

    /// Creates a one-dimensional range with an explicit step.
    pub fn arange(start: f64, end: f64, step: f64, dtype: DType) -> Result<Self> {
        if step == 0.0 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "arange step cannot be zero",
            ));
        }
        if (step > 0.0 && end < start) || (step < 0.0 && end > start) {
            return Self::zeros([0], TensorOptions::with_dtype(dtype));
        }
        let mut values = Vec::new();
        let mut value = start;
        while (step > 0.0 && value < end) || (step < 0.0 && value > end) {
            values.push(value);
            value += step;
            if values.len() > 1_000_000 {
                return Err(Error::new(
                    ErrorKind::InvalidShape,
                    "arange result exceeds the Phase 1 safety limit",
                ));
            }
        }
        let storage = storage_from_f64_vec(dtype, &mut values)?;
        let shape = Shape::new(vec![values.len()])?;
        Self::from_storage(storage, shape)
    }

    /// Returns the tensor dtype.
    #[must_use]
    pub fn dtype(&self) -> DType {
        self.storage.dtype()
    }

    /// Reports whether this tensor requires gradients.
    #[must_use]
    pub fn requires_grad(&self) -> bool {
        self.grad_meta.requires_grad
    }

    /// Sets whether this tensor requires gradients.
    pub fn requires_grad_(mut self, requires_grad: bool) -> Result<Self> {
        let mut meta = (*self.grad_meta).clone();
        meta.requires_grad = requires_grad;
        meta.is_leaf = meta.grad_fn.is_none();
        if !requires_grad {
            meta.grad_fn = None;
        }
        self.grad_meta = Arc::new(meta);
        Ok(self)
    }

    /// Reports whether this tensor is a leaf tensor.
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.grad_meta.is_leaf
    }

    /// Returns the gradient accumulated for this tensor.
    #[must_use]
    pub fn grad(&self) -> Option<Tensor> {
        self.grad_meta
            .grad
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(|tensor| tensor.as_ref().clone()))
    }

    /// Assigns an explicit gradient to a tensor leaf.
    pub fn set_grad(&mut self, gradient: Tensor) -> Result<()> {
        if !self.grad_meta.requires_grad {
            return Err(Error::new(
                ErrorKind::AutogradViolation,
                "cannot set a gradient on a tensor with requires_grad disabled",
            ));
        }
        if !self.grad_meta.is_leaf {
            return Err(Error::new(
                ErrorKind::AutogradViolation,
                "explicit gradients can only be assigned to tensor leaves",
            ));
        }
        if self.shape != gradient.shape || self.dtype() != gradient.dtype() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "explicit gradient shape and dtype must match the tensor",
            ));
        }
        let mut guard = self
            .grad_meta
            .grad
            .lock()
            .map_err(|_| Error::new(ErrorKind::InternalInvariant, "gradient lock poisoned"))?;
        *guard = Some(Arc::new(gradient));
        Ok(())
    }

    /// Registers a gradient transform called whenever a gradient reaches this tensor.
    ///
    /// Hooks run in registration order. Each hook must return a tensor with the
    /// same shape and dtype as its input gradient.
    pub fn register_hook(
        &self,
        hook: impl Fn(&Tensor) -> Result<Tensor> + Send + Sync + 'static,
    ) -> Result<()> {
        self.hooks
            .0
            .lock()
            .map_err(|_| Error::new(ErrorKind::InternalInvariant, "hook lock poisoned"))?
            .push(Arc::new(hook));
        Ok(())
    }

    /// Scales the accumulated gradient in place.
    pub fn scale_grad_(&mut self, scale: f64) -> Result<()> {
        if !scale.is_finite() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "gradient scale must be finite",
            ));
        }
        let mut guard =
            self.grad_meta.grad.lock().map_err(|_| {
                Error::new(ErrorKind::InternalInvariant, "gradient lock is poisoned")
            })?;
        if let Some(gradient) = guard.as_ref() {
            let mut scaled = gradient.as_ref().clone();
            scaled.map_f64_(|value| value * scale)?;
            *guard = Some(Arc::new(scaled));
        }
        Ok(())
    }

    /// Clamps each accumulated gradient element to the provided range.
    pub fn clamp_grad_(&mut self, min: f64, max: f64) -> Result<()> {
        if !min.is_finite() || !max.is_finite() || min > max {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "gradient clamp bounds must be finite and ordered",
            ));
        }
        let mut guard =
            self.grad_meta.grad.lock().map_err(|_| {
                Error::new(ErrorKind::InternalInvariant, "gradient lock is poisoned")
            })?;
        if let Some(gradient) = guard.as_ref() {
            let mut clamped = gradient.as_ref().clone();
            clamped.map_f64_(|value| value.clamp(min, max))?;
            *guard = Some(Arc::new(clamped));
        }
        Ok(())
    }

    /// Keeps gradients on non-leaf tensors after backward.
    pub fn retain_grad(mut self) -> Result<Self> {
        let mut meta = (*self.grad_meta).clone();
        meta.retain_grad = true;
        self.grad_meta = Arc::new(meta);
        Ok(self)
    }

    /// Reports whether gradients are retained on this tensor.
    #[must_use]
    pub fn retain_grad_enabled(&self) -> bool {
        self.grad_meta.retain_grad
    }

    /// Returns the gradient function for this tensor, if any.
    #[must_use]
    pub fn grad_fn(&self) -> Option<&GradNode> {
        self.grad_meta.grad_fn.as_deref()
    }

    /// Returns a tensor detached from the current computation graph.
    pub fn detach(&self) -> Tensor {
        let mut tensor = self.clone();
        tensor.grad_meta = Arc::new(GradMeta {
            id: NEXT_GRAD_ID.fetch_add(1, Ordering::Relaxed),
            requires_grad: false,
            is_leaf: true,
            grad_fn: None,
            grad: Arc::new(Mutex::new(None)),
            retain_grad: false,
        });
        tensor
    }

    /// Returns the CPU device.
    #[must_use]
    pub fn device(&self) -> Device {
        Device::Cpu
    }

    /// Returns the tensor layout.
    #[must_use]
    pub fn layout(&self) -> Layout {
        Layout::Strided
    }

    /// Returns the tensor shape.
    #[must_use]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns the tensor strides.
    #[must_use]
    pub fn strides(&self) -> &Strides {
        &self.strides
    }

    /// Returns the storage offset.
    #[must_use]
    pub fn storage_offset(&self) -> usize {
        self.storage_offset
    }

    /// Returns the tensor rank.
    #[must_use]
    pub fn ndim(&self) -> usize {
        self.shape.rank()
    }

    /// Returns the number of elements.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// Returns one element's byte size.
    #[must_use]
    pub fn element_size(&self) -> usize {
        self.dtype().element_size()
    }

    /// Returns the tensor logical byte size.
    #[must_use]
    pub fn nbytes(&self) -> usize {
        self.numel().saturating_mul(self.element_size())
    }

    /// Reports whether this tensor uses contiguous strides.
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        self.strides.is_contiguous(&self.shape)
    }

    /// Reports whether this tensor is scalar.
    #[must_use]
    pub fn is_scalar(&self) -> bool {
        self.shape.is_scalar()
    }

    /// Reports whether this tensor is sparse.
    #[must_use]
    pub fn is_sparse(&self) -> bool {
        false
    }

    /// Reports whether this tensor is quantized.
    #[must_use]
    pub fn is_quantized(&self) -> bool {
        false
    }

    /// Returns a scalar representation of an element.
    pub fn get(&self, index: &[usize]) -> Result<f64> {
        let linear = self.linear_index(index)?;
        self.storage
            .scalar_f64(linear)
            .ok_or_else(|| Error::new(ErrorKind::InvalidIndex, "tensor index is outside storage"))
    }

    fn linear_index(&self, index: &[usize]) -> Result<usize> {
        if index.len() != self.shape.rank() {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "index rank does not match tensor rank",
            ));
        }
        let mut linear = self.storage_offset;
        for (axis, (&coordinate, &dimension)) in
            index.iter().zip(self.shape.dims().iter()).enumerate()
        {
            if coordinate >= dimension {
                return Err(Error::new(
                    ErrorKind::InvalidIndex,
                    format!("index {coordinate} is outside dimension {axis}"),
                ));
            }
            linear = linear
                .checked_add(coordinate * self.strides.values()[axis])
                .ok_or_else(|| Error::new(ErrorKind::InvalidIndex, "index overflow"))?;
        }
        Ok(linear)
    }

    /// Returns a flat storage value for scalar, vector, or matrix code.
    #[must_use]
    pub fn as_f64_vec(&self) -> Vec<f64> {
        let mut values = Vec::with_capacity(self.numel());
        if self.is_contiguous() && self.shape.numel() > 0 {
            for offset in 0..self.numel() {
                if let Some(value) = self.storage.scalar_f64(self.storage_offset + offset) {
                    values.push(value);
                }
            }
        } else {
            values = self
                .iter_linear_indices()
                .iter()
                .filter_map(|&linear| self.storage.scalar_f64(linear))
                .collect();
        }
        values
    }

    fn iter_linear_indices(&self) -> Vec<usize> {
        let mut indices = Vec::with_capacity(self.numel());
        fn recurse(tensor: &Tensor, axis: usize, linear: usize, indices: &mut Vec<usize>) {
            if axis == tensor.shape.rank() {
                indices.push(linear);
                return;
            }
            for coordinate in 0..tensor.shape.dims()[axis] {
                recurse(
                    tensor,
                    axis + 1,
                    linear + coordinate * tensor.strides.values()[axis],
                    indices,
                );
            }
        }
        if self.shape.is_scalar() {
            indices.push(self.storage_offset);
        } else {
            recurse(self, 0, self.storage_offset, &mut indices);
        }
        indices
    }

    /// Creates an independent copy.
    pub fn clone_detached(&self) -> Result<Self> {
        let mut values = self.as_f64_vec();
        let dtype = self.dtype();
        let storage = storage_from_f64_vec(dtype, &mut values)?;
        let mut tensor = Self::from_storage(storage, self.shape.clone())?;
        tensor.strides = Strides::contiguous(&tensor.shape);
        Ok(tensor)
    }

    fn fill_from_f64_values(&mut self, values: &[f64]) -> Result<()> {
        if values.len() != self.numel() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "fill value count does not match tensor",
            ));
        }
        let indices = self.iter_linear_indices();
        let storage = self.make_mut_storage()?;
        for (index, &value) in indices.iter().zip(values) {
            storage.set(*index, Scalar::Float(value))?;
        }
        self.version.fetch_add(1, Ordering::Release);
        Ok(())
    }

    fn make_mut_storage(&mut self) -> Result<&mut Storage> {
        if Arc::strong_count(&self.storage) > 1 {
            Arc::make_mut(&mut self.storage);
        }
        match Arc::get_mut(&mut self.storage) {
            Some(storage) => Ok(storage),
            None => Err(Error::new(
                ErrorKind::AutogradViolation,
                "tensor storage is still shared",
            )),
        }
    }

    /// Fills every element with a scalar.
    pub fn fill(&mut self, scalar: impl Into<Scalar>) -> Result<()> {
        if self.shape.is_empty() {
            return Ok(());
        }
        let scalar = scalar.into();
        let indices = self.iter_linear_indices();
        let storage = self.make_mut_storage()?;
        for linear in indices {
            storage.set(linear, scalar)?;
        }
        self.version.fetch_add(1, Ordering::Release);
        Ok(())
    }

    /// Mutates a tensor in place by setting all elements.
    pub fn fill_(self, scalar: impl Into<Scalar>) -> Result<Self> {
        let mut result = self;
        result.fill(scalar)?;
        Ok(result)
    }

    /// Applies an elementwise float64 function in place.
    pub fn map_f64_(&mut self, mut operation: impl FnMut(f64) -> f64) -> Result<()> {
        let values = self.as_f64_vec();
        let indices = self.iter_linear_indices();
        let storage = self.make_mut_storage()?;
        for (linear, value) in indices.iter().zip(values) {
            storage.set(*linear, Scalar::Float(operation(value)))?;
        }
        self.version.fetch_add(1, Ordering::Release);
        Ok(())
    }

    /// Applies an elementwise gradient update in place.
    pub fn apply_gradient_(&mut self, gradient: &Tensor, scale: f64) -> Result<()> {
        if self.shape != gradient.shape {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "parameter and gradient shapes differ",
            ));
        }
        let grad_values = gradient.as_f64_vec();
        let values = self.as_f64_vec();
        let indices = self.iter_linear_indices();
        let storage = self.make_mut_storage()?;
        for ((linear, value), gradient) in indices.iter().zip(values).zip(grad_values) {
            storage.set(*linear, Scalar::Float(value - scale * gradient))?;
        }
        self.version.fetch_add(1, Ordering::Release);
        Ok(())
    }

    /// Returns a reshaped view where possible, copying to contiguous storage otherwise.
    pub fn reshape(&self, shape: impl Into<ShapeLike>) -> Result<Self> {
        let shape = shape.into().resolve(self.numel())?;
        if shape.numel() != self.numel() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "reshape element count does not match tensor",
            ));
        }
        if self.is_contiguous() {
            let strides = Strides::contiguous(&shape);
            let mut result = Self::view(
                Arc::clone(&self.storage),
                shape,
                strides,
                self.storage_offset,
                Arc::clone(&self.version),
                Arc::clone(&self.hooks),
            )?;
            attach_unary_grad(&mut result, self, GradOp::Reshape);
            Ok(result)
        } else {
            let contiguous = self.contiguous()?;
            let strides = Strides::contiguous(&shape);
            let mut result = Self::view(
                Arc::clone(&contiguous.storage),
                shape,
                strides,
                contiguous.storage_offset,
                Arc::clone(&self.version),
                Arc::clone(&self.hooks),
            )?;
            attach_unary_grad(&mut result, self, GradOp::Reshape);
            Ok(result)
        }
    }

    /// Returns a contiguous copy or this tensor if it is already contiguous.
    pub fn contiguous(&self) -> Result<Self> {
        if self.is_contiguous() && self.storage_offset == 0 {
            return Ok(self.clone());
        }
        self.clone_detached()
    }

    /// Squeezes singleton dimensions.
    pub fn squeeze(&self) -> Result<Self> {
        let dimensions: Vec<usize> = self
            .shape
            .dims()
            .iter()
            .copied()
            .filter(|&dimension| dimension != 1)
            .collect();
        let shape = if dimensions.is_empty() {
            Shape::scalar()
        } else {
            Shape::new(dimensions)?
        };
        self.reshape(shape.dims().to_vec())
    }

    /// Inserts a singleton dimension.
    pub fn unsqueeze(&self, dim: usize) -> Result<Self> {
        let rank = self.shape.rank();
        if dim > rank {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "unsqueeze dimension is out of range",
            ));
        }
        let mut dimensions = self.shape.dims().to_vec();
        dimensions.insert(dim, 1);
        let shape = Shape::new(dimensions)?;
        self.reshape(shape.dims())
    }

    /// Permutes dimensions.
    pub fn permute(&self, dims: &[usize]) -> Result<Self> {
        if dims.len() != self.shape.rank() {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "permutation rank is invalid",
            ));
        }
        let mut seen = vec![false; self.shape.rank()];
        for &dim in dims {
            if dim >= seen.len() || seen[dim] {
                return Err(Error::new(
                    ErrorKind::InvalidIndex,
                    "permutation contains a duplicate or invalid axis",
                ));
            }
            seen[dim] = true;
        }
        let dimensions: Vec<usize> = dims.iter().map(|&dim| self.shape.dims()[dim]).collect();
        let strides: Vec<usize> = dims.iter().map(|&dim| self.strides.values()[dim]).collect();
        let shape = Shape::new(dimensions)?;
        let strides = Strides::from_values(strides);
        let mut result = Self::view(
            Arc::clone(&self.storage),
            shape,
            strides,
            self.storage_offset,
            Arc::clone(&self.version),
            Arc::clone(&self.hooks),
        )?;
        attach_unary_grad(
            &mut result,
            self,
            GradOp::Permute {
                dims: dims.to_vec(),
            },
        );
        Ok(result)
    }

    /// Transposes two dimensions.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self> {
        if dim0 >= self.shape.rank() || dim1 >= self.shape.rank() {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "transpose dimension is out of range",
            ));
        }
        let mut dims: Vec<usize> = (0..self.shape.rank()).collect();
        dims.swap(dim0, dim1);
        let mut result = self.permute(&dims)?;
        attach_unary_grad(&mut result, self, GradOp::Transpose { dim0, dim1 });
        Ok(result)
    }

    /// Returns a narrow view.
    pub fn narrow(&self, dim: usize, start: usize, length: usize) -> Result<Self> {
        if dim >= self.shape.rank() {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "narrow dimension is out of range",
            ));
        }
        if start.checked_add(length).is_none()
            || start.saturating_add(length) > self.shape.dims()[dim]
        {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "narrow range is outside tensor",
            ));
        }
        let mut dimensions = self.shape.dims().to_vec();
        dimensions[dim] = length;
        let offset = self
            .storage_offset
            .checked_add(start * self.strides.values()[dim])
            .ok_or_else(|| Error::new(ErrorKind::InvalidIndex, "narrow offset overflow"))?;
        let shape = Shape::new(dimensions)?;
        Self::view(
            Arc::clone(&self.storage),
            shape,
            self.strides.clone(),
            offset,
            Arc::clone(&self.version),
            Arc::clone(&self.hooks),
        )
        .map(|mut result| {
            attach_unary_grad(
                &mut result,
                self,
                GradOp::IndexSelect {
                    dim,
                    indices: (start..start + length).collect(),
                },
            );
            result
        })
    }

    /// Slices a dimension with a positive, unit or larger step.
    pub fn slice(&self, dim: usize, start: usize, end: usize, step: usize) -> Result<Self> {
        if dim >= self.shape.rank() {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "slice dimension is out of range",
            ));
        }
        if step == 0 {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "slice step cannot be zero",
            ));
        }
        if end > self.shape.dims()[dim] || start > end {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "slice range is outside tensor",
            ));
        }
        let mut dimensions = self.shape.dims().to_vec();
        let span = end - start;
        dimensions[dim] = if span == 0 { 0 } else { span.div_ceil(step) };
        let mut strides = self.strides.values().to_vec();
        strides[dim] = strides[dim]
            .checked_mul(step)
            .ok_or_else(|| Error::new(ErrorKind::InvalidIndex, "slice stride overflow"))?;
        let offset = self
            .storage_offset
            .checked_add(start * self.strides.values()[dim])
            .ok_or_else(|| Error::new(ErrorKind::InvalidIndex, "slice offset overflow"))?;
        let shape = Shape::new(dimensions)?;
        let strides = Strides::from_values(strides);
        Self::view(
            Arc::clone(&self.storage),
            shape,
            strides,
            offset,
            Arc::clone(&self.version),
            Arc::clone(&self.hooks),
        )
        .map(|mut result| {
            attach_unary_grad(
                &mut result,
                self,
                GradOp::IndexSelect {
                    dim,
                    indices: (start..end).step_by(step).collect(),
                },
            );
            result
        })
    }

    /// Casts to another dtype.
    pub fn to(&self, dtype: DType) -> Result<Self> {
        if dtype == self.dtype() {
            return Ok(self.clone());
        }
        let mut values = self.as_f64_vec();
        let storage = storage_from_f64_vec(dtype, &mut values)?;
        Self::from_storage(storage, self.shape.clone())
    }

    /// Quantizes a float tensor using per-tensor or per-channel metadata.
    ///
    /// # Errors
    /// Returns an error for non-floating input or invalid/unsupported metadata.
    pub fn quantize(&self, metadata: rustorch_core::QuantizedMetadata) -> Result<QuantizedTensor> {
        if !self.dtype().is_float() {
            return Err(Error::new(
                ErrorKind::DtypeMismatch,
                "quantization input must be a floating-point tensor",
            ));
        }
        validate_quantization_metadata(&self.shape, &metadata)?;
        let mut values = Vec::with_capacity(self.numel());
        match metadata.quantized_dtype {
            DType::Int8 => {
                for (index, value) in self.as_f64_vec().into_iter().enumerate() {
                    let (scale, zero_point) =
                        quantization_parameters(&self.shape, &metadata, index)?;
                    let quantized = (value / scale).round() + zero_point as f64;
                    values.push(Scalar::Int(quantized.clamp(-128.0, 127.0) as i64));
                }
                let mut storage = storage_full(DType::Int8, values.len(), Scalar::Int(0))?;
                for (index, value) in values.iter().enumerate() {
                    storage.set(index, *value)?;
                }
                QuantizedTensor::from_storage(storage, self.shape.clone(), metadata)
            }
            DType::UInt8 => {
                for (index, value) in self.as_f64_vec().into_iter().enumerate() {
                    let (scale, zero_point) =
                        quantization_parameters(&self.shape, &metadata, index)?;
                    let quantized = (value / scale).round() + zero_point as f64;
                    values.push(Scalar::UInt(quantized.clamp(0.0, 255.0) as u64));
                }
                let mut storage = storage_full(DType::UInt8, values.len(), Scalar::UInt(0))?;
                for (index, value) in values.iter().enumerate() {
                    storage.set(index, *value)?;
                }
                QuantizedTensor::from_storage(storage, self.shape.clone(), metadata)
            }
            _ => Err(Error::new(
                ErrorKind::UnsupportedDtype,
                "quantized storage is limited to int8 and uint8",
            )),
        }
    }

    /// Applies fake quantization with the supplied scale and zero point.
    ///
    /// # Errors
    /// Returns an error if quantization or dequantization is not supported.
    pub fn fake_quantize(&self, metadata: rustorch_core::QuantizedMetadata) -> Result<Self> {
        let quantized = self.quantize(metadata)?;
        quantized.dequantize()
    }

    /// Transfers this tensor to a selected device.
    ///
    /// Accelerator transfer is not implemented; accelerator devices return a
    /// typed unavailable-device error instead of silently copying to CPU.
    pub fn to_device(&self, device: Device) -> Result<Self> {
        if device == Device::Cpu {
            return Ok(self.clone());
        }
        Err(Error::new(
            ErrorKind::DeviceUnavailable,
            format!("device {device} is not available in this build"),
        ))
    }

    /// Sums all elements.
    pub fn sum(&self) -> Result<f64> {
        if self.numel() == 0 {
            return Ok(0.0);
        }
        Ok(rustorch_cpu::sum_f64(&self.as_f64_vec()))
    }

    /// Computes the sum and retains a tensor-valued autograd result.
    pub fn sum_tensor(&self) -> Result<Self> {
        if self.numel() == 0 {
            let mut result = Tensor::scalar(0.0)?;
            attach_unary_grad(&mut result, self, GradOp::Sum);
            return Ok(result);
        }
        let mut result = Tensor::scalar(rustorch_cpu::sum_f64(&self.as_f64_vec()))?;
        attach_unary_grad(&mut result, self, GradOp::Sum);
        Ok(result)
    }

    /// Computes the arithmetic mean.
    pub fn mean(&self) -> Result<f64> {
        if self.numel() == 0 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "mean of empty tensor is undefined",
            ));
        }
        Ok(self.sum()? / self.numel() as f64)
    }

    /// Computes the minimum.
    pub fn min(&self) -> Result<f64> {
        let values = self.as_f64_vec();
        if values.is_empty() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "min of empty tensor is undefined",
            ));
        }
        values
            .iter()
            .copied()
            .reduce(f64::min)
            .ok_or_else(|| Error::new(ErrorKind::InvalidShape, "min failed"))
    }

    /// Computes the maximum.
    pub fn max(&self) -> Result<f64> {
        let values = self.as_f64_vec();
        if values.is_empty() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "max of empty tensor is undefined",
            ));
        }
        values
            .iter()
            .copied()
            .reduce(f64::max)
            .ok_or_else(|| Error::new(ErrorKind::InvalidShape, "max failed"))
    }

    /// Returns the flat index of the minimum value.
    pub fn argmin(&self) -> Result<usize> {
        let values = self.as_f64_vec();
        if values.is_empty() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "argmin of empty tensor is undefined",
            ));
        }
        let mut result = 0usize;
        for (index, &value) in values.iter().enumerate().skip(1) {
            if value < values[result] {
                result = index;
            }
        }
        Ok(result)
    }

    /// Returns the flat index of the maximum value.
    pub fn argmax(&self) -> Result<usize> {
        let values = self.as_f64_vec();
        if values.is_empty() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "argmax of empty tensor is undefined",
            ));
        }
        let mut result = 0usize;
        for (index, &value) in values.iter().enumerate().skip(1) {
            if value > values[result] {
                result = index;
            }
        }
        Ok(result)
    }

    /// Concatenates tensors along an existing dimension.
    pub fn cat(tensors: &[Self], dim: usize) -> Result<Self> {
        if tensors.is_empty() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "cat requires at least one tensor",
            ));
        }
        let dtype = tensors[0].dtype();
        let rank = tensors[0].shape.rank();
        if dim >= rank {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "cat dimension is out of range",
            ));
        }
        let mut output_dimensions = tensors[0].shape.dims().to_vec();
        for tensor in tensors.iter().skip(1) {
            if tensor.dtype() != dtype {
                return Err(Error::new(
                    ErrorKind::DtypeMismatch,
                    "cat tensors must have matching dtypes",
                ));
            }
            if tensor.shape.rank() != rank {
                return Err(Error::new(
                    ErrorKind::InvalidShape,
                    "cat tensors must have matching ranks",
                ));
            }
            for (axis, &output_dimension) in output_dimensions.iter().enumerate().take(rank) {
                if axis != dim && tensor.shape.dims()[axis] != output_dimension {
                    return Err(Error::new(
                        ErrorKind::InvalidShape,
                        "cat tensors have incompatible non-cat dimensions",
                    ));
                }
            }
            output_dimensions[dim] = output_dimensions[dim]
                .checked_add(tensor.shape.dims()[dim])
                .ok_or_else(|| Error::new(ErrorKind::InvalidShape, "cat output overflow"))?;
        }

        let output_shape = Shape::new(output_dimensions)?;
        let mut values = vec![0.0; output_shape.numel()];
        let output_strides = Strides::contiguous(&output_shape);
        for (flat, value) in values.iter_mut().enumerate() {
            let mut remainder = flat;
            let mut coords = vec![0usize; rank];
            for (axis, coordinate) in coords.iter_mut().enumerate().take(rank) {
                *coordinate = remainder / output_strides.values()[axis];
                remainder %= output_strides.values()[axis];
            }

            let mut offset = 0usize;
            let mut selected = 0usize;
            for (index, tensor) in tensors.iter().enumerate() {
                let end = offset + tensor.shape.dims()[dim];
                if coords[dim] < end {
                    selected = index;
                    break;
                }
                offset = end;
            }
            let mut local_coords = coords;
            local_coords[dim] -= offset;
            *value = tensors[selected].get(&local_coords)?;
        }
        let storage = storage_from_f64_vec(dtype, &mut values)?;
        let mut result = Self::from_storage(storage, output_shape)?;
        attach_many_grad(
            &mut result,
            tensors,
            GradOp::Cat {
                dim,
                sizes: tensors
                    .iter()
                    .map(|tensor| tensor.shape.dims()[dim])
                    .collect(),
            },
        );
        Ok(result)
    }

    /// Stacks tensors along a new dimension.
    pub fn stack(tensors: &[Self], dim: usize) -> Result<Self> {
        if tensors.is_empty() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "stack requires at least one tensor",
            ));
        }
        let rank = tensors[0].shape.rank();
        if dim > rank {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "stack dimension is out of range",
            ));
        }
        let mut expanded = Vec::with_capacity(tensors.len());
        for tensor in tensors {
            if tensor.shape != tensors[0].shape || tensor.dtype() != tensors[0].dtype() {
                return Err(Error::new(
                    ErrorKind::InvalidShape,
                    "stack tensors must have matching shapes and dtypes",
                ));
            }
            expanded.push(tensor.unsqueeze(dim)?);
        }
        Self::cat(&expanded, dim)
    }

    /// Selects tensor elements from `x` or `y` according to a boolean tensor.
    pub fn r#where(condition: &Self, x: &Self, y: &Self) -> Result<Self> {
        if x.dtype() != y.dtype() {
            return Err(Error::new(
                ErrorKind::DtypeMismatch,
                "where tensors must have matching dtypes",
            ));
        }
        let shape = broadcast_shape(
            broadcast_shape(condition.shape.dims(), x.shape.dims())?.dims(),
            y.shape.dims(),
        )?;
        let condition_values = condition.broadcast_values(&shape)?;
        let x_values = x.broadcast_values(&shape)?;
        let y_values = y.broadcast_values(&shape)?;
        let mut values: Vec<f64> = condition_values
            .into_iter()
            .zip(x_values)
            .zip(y_values)
            .map(|((condition, x), y)| if condition != 0.0 { x } else { y })
            .collect();
        let storage = storage_from_f64_vec(x.dtype(), &mut values)?;
        let mut result = Self::from_storage(storage, shape)?;
        if grad_enabled() && (x.requires_grad() || y.requires_grad()) {
            let mut meta = (*result.grad_meta).clone();
            meta.requires_grad = true;
            meta.is_leaf = false;
            let id = result.grad_meta.id;
            let inputs = vec![
                Arc::new(condition.clone()),
                Arc::new(x.clone()),
                Arc::new(y.clone()),
            ];
            meta.grad_fn = Some(Arc::new(GradNode {
                id,
                op: GradOp::Where,
                saved_versions: saved_versions(&GradOp::Where, &inputs),
                inputs,
            }));
            result.grad_meta = Arc::new(meta);
        }
        Ok(result)
    }

    /// Reduces a tensor along one dimension.
    pub fn sum_dim(&self, dim: isize, keepdim: bool) -> Result<Self> {
        let dim = normalize_dim(dim, self.shape.rank())?;
        let mut output_dimensions = self.shape.dims().to_vec();
        if keepdim {
            output_dimensions[dim] = 1;
        } else {
            output_dimensions.remove(dim);
        }
        let output_shape = if output_dimensions.is_empty() {
            Shape::scalar()
        } else {
            Shape::new(output_dimensions)?
        };
        let mut values = vec![0.0; output_shape.numel()];
        let output_strides = Strides::contiguous(&output_shape);
        for (flat, value) in values.iter_mut().enumerate() {
            let mut coords = vec![0usize; self.shape.rank()];
            if output_shape.is_scalar() {
                coords.fill(0);
            } else {
                let mut remainder = flat;
                let mut output_axis = 0usize;
                for (axis, coordinate) in coords.iter_mut().enumerate().take(self.shape.rank()) {
                    if keepdim && axis == dim {
                        *coordinate = 0;
                        continue;
                    }
                    if !keepdim && axis == dim {
                        *coordinate = 0;
                        continue;
                    }
                    *coordinate = remainder / output_strides.values()[output_axis];
                    remainder %= output_strides.values()[output_axis];
                    output_axis += 1;
                }
            }
            let mut sum = 0.0;
            for reduced in 0..self.shape.dims()[dim] {
                coords[dim] = reduced;
                sum += self.get(&coords)?;
            }
            *value = sum;
        }
        let storage = storage_from_f64_vec(reduction_output_dtype(self.dtype()), &mut values)?;
        let mut result = Self::from_storage(storage, output_shape)?;
        attach_unary_grad_with_meta(&mut result, self, GradOp::SumDim { dim, keepdim });
        Ok(result)
    }

    /// Computes a mean along one dimension.
    pub fn mean_dim(&self, dim: isize, keepdim: bool) -> Result<Self> {
        let sum = self.sum_dim(dim, keepdim)?;
        let dim = normalize_dim(dim, self.shape.rank())?;
        if self.shape.dims()[dim] == 0 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "mean over an empty dimension is undefined",
            ));
        }
        sum.mul_scalar(1.0 / self.shape.dims()[dim] as f64)
    }

    /// Splits a tensor along a dimension into equal or near-equal pieces.
    pub fn split(&self, sizes: &[usize], dim: usize) -> Result<Vec<Self>> {
        if dim >= self.shape.rank() {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "split dimension is out of range",
            ));
        }
        if sizes.is_empty() {
            return Ok(Vec::new());
        }
        let total: usize = sizes
            .iter()
            .try_fold(0usize, |sum, &size| sum.checked_add(size))
            .ok_or_else(|| Error::new(ErrorKind::InvalidShape, "split size overflow"))?;
        if total != self.shape.dims()[dim] {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "split sizes do not cover the dimension",
            ));
        }
        let mut offset = 0usize;
        let mut parts = Vec::with_capacity(sizes.len());
        for &size in sizes {
            parts.push(self.narrow(dim, offset, size)?);
            offset += size;
        }
        Ok(parts)
    }

    /// Splits a tensor along a dimension into chunks of at most `chunk_size`.
    pub fn chunk(&self, chunk_size: usize, dim: usize) -> Result<Vec<Self>> {
        if chunk_size == 0 {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "chunk size cannot be zero",
            ));
        }
        if dim >= self.shape.rank() {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "chunk dimension is out of range",
            ));
        }
        let dimension = self.shape.dims()[dim];
        let mut parts = Vec::new();
        let mut start = 0usize;
        while start < dimension {
            let size = chunk_size.min(dimension - start);
            parts.push(self.narrow(dim, start, size)?);
            start += size;
        }
        if parts.is_empty() {
            parts.push(self.clone());
        }
        Ok(parts)
    }

    /// Adds another tensor with broadcasted shapes.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        binary_op(self, rhs, GradOp::Add, |left, right| left + right)
    }

    /// Subtracts another tensor with broadcasted shapes.
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        binary_op(self, rhs, GradOp::Sub, |left, right| left - right)
    }

    /// Multiplies another tensor with broadcasted shapes.
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        binary_op(self, rhs, GradOp::Mul, |left, right| left * right)
    }

    /// Divides another tensor with broadcasted shapes.
    pub fn div(&self, rhs: &Self) -> Result<Self> {
        binary_op(self, rhs, GradOp::Div, |left, right| left / right)
    }

    /// Negates every element.
    pub fn neg(&self) -> Result<Self> {
        unary_op(self, GradOp::Neg, |value| -value)
    }

    /// Raises every element to a scalar power.
    pub fn pow(&self, exponent: impl Into<Scalar>) -> Result<Self> {
        let exponent = scalar_to_f64(exponent.into());
        unary_op(self, GradOp::Pow(Scalar::Float(exponent)), |value| {
            value.powf(exponent)
        })
    }

    /// Computes square root.
    pub fn sqrt(&self) -> Result<Self> {
        unary_op(self, GradOp::Sqrt, f64::sqrt)
    }

    /// Computes reciprocal square root.
    pub fn rsqrt(&self) -> Result<Self> {
        unary_op(self, GradOp::Rsqrt, |value| 1.0 / value.sqrt())
    }

    /// Computes exponentials.
    pub fn exp(&self) -> Result<Self> {
        unary_op(self, GradOp::Exp, f64::exp)
    }

    /// Computes natural logarithms.
    pub fn log(&self) -> Result<Self> {
        unary_op(self, GradOp::Log, f64::ln)
    }

    /// Computes sine.
    pub fn sin(&self) -> Result<Self> {
        unary_op(self, GradOp::Sin, f64::sin)
    }

    /// Computes cosine.
    pub fn cos(&self) -> Result<Self> {
        unary_op(self, GradOp::Cos, f64::cos)
    }

    /// Computes tanh.
    pub fn tanh(&self) -> Result<Self> {
        unary_op(self, GradOp::Tanh, f64::tanh)
    }

    /// Floors every element.
    pub fn floor(&self) -> Result<Self> {
        unary_op(self, GradOp::Floor, f64::floor)
    }

    /// Ceils every element.
    pub fn ceil(&self) -> Result<Self> {
        unary_op(self, GradOp::Ceil, f64::ceil)
    }

    /// Adds a scalar to every element.
    pub fn clamp(&self, minimum: impl Into<Scalar>, maximum: impl Into<Scalar>) -> Result<Self> {
        let minimum = scalar_to_f64(minimum.into());
        let maximum = scalar_to_f64(maximum.into());
        if maximum < minimum {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "clamp maximum must be greater than or equal to minimum",
            ));
        }
        unary_op(self, GradOp::Clamp, |value| value.clamp(minimum, maximum))
    }

    /// In-place addition with shape and dtype validation.
    pub fn add_(&mut self, rhs: &Self) -> Result<()> {
        if self.dtype() != rhs.dtype() {
            return Err(Error::new(
                ErrorKind::DtypeMismatch,
                "in-place operations require matching dtypes",
            ));
        }
        let shape = broadcast_shape(self.shape.dims(), rhs.shape.dims())?;
        if shape.dims() != self.shape.dims() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "in-place operation cannot change the tensor shape",
            ));
        }
        let rhs_values = rhs.broadcast_values(&shape)?;
        let indices = self.iter_linear_indices();
        let mut values = self.as_f64_vec();
        for (value, rhs_value) in values.iter_mut().zip(rhs_values) {
            *value += rhs_value;
        }
        let storage = self.make_mut_storage()?;
        for (index, value) in indices.iter().zip(values) {
            storage.set(*index, Scalar::Float(value))?;
        }
        self.version.fetch_add(1, Ordering::Release);
        Ok(())
    }

    /// Adds a scalar.
    pub fn add_scalar(&self, scalar: impl Into<Scalar>) -> Result<Self> {
        let scalar = scalar.into();
        scalar_op(self, scalar, GradOp::ScalarAdd(scalar), |left, right| {
            left + right
        })
    }

    /// Multiplies every element by a scalar.
    pub fn mul_scalar(&self, scalar: impl Into<Scalar>) -> Result<Self> {
        let scalar = scalar.into();
        scalar_op(self, scalar, GradOp::ScalarMul(scalar), |left, right| {
            left * right
        })
    }

    /// Returns element-wise equality as a boolean tensor.
    pub fn eq(&self, rhs: &Self) -> Result<Self> {
        binary_bool_op(self, rhs, |left, right| left == right)
    }

    /// Returns element-wise less-than comparisons.
    pub fn lt(&self, rhs: &Self) -> Result<Self> {
        binary_bool_op(self, rhs, |left, right| left < right)
    }

    /// Returns element-wise less-than-or-equal comparisons.
    pub fn le(&self, rhs: &Self) -> Result<Self> {
        binary_bool_op(self, rhs, |left, right| left <= right)
    }

    /// Returns element-wise greater-than comparisons.
    pub fn gt(&self, rhs: &Self) -> Result<Self> {
        binary_bool_op(self, rhs, |left, right| left > right)
    }

    /// Returns element-wise greater-than-or-equal comparisons.
    pub fn ge(&self, rhs: &Self) -> Result<Self> {
        binary_bool_op(self, rhs, |left, right| left >= right)
    }

    /// Computes mean squared error and retains the computation graph.
    pub fn mse_loss(&self, target: &Self) -> Result<Self> {
        let difference = self.sub(target)?;
        let squared = difference.mul(&difference)?;
        squared
            .sum_tensor()?
            .mul_scalar(1.0 / squared.numel() as f64)
    }

    /// Clears this tensor's accumulated gradient.
    pub fn zero_grad(&mut self) {
        if let Ok(mut grad) = self.grad_meta.grad.lock() {
            *grad = None;
        }
    }

    /// Computes gradients of this tensor with respect to its graph leaves.
    pub fn backward(&self) -> Result<()> {
        let implicit = if self.shape.numel() == 1 {
            Tensor::from_f64_for_autograd(self.dtype(), &[1.0], self.shape.clone())?
        } else {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "backward on a non-scalar tensor requires an explicit gradient",
            ));
        };
        self.backward_with_grad(&implicit)
    }

    /// Computes gradients using an explicit upstream gradient.
    pub fn backward_with_grad(&self, upstream: &Tensor) -> Result<()> {
        self.backward_with_options(upstream, true, false)
    }

    /// Computes gradients with explicit graph-retention and higher-order options.
    ///
    /// The current engine always retains its immutable graph, so `retain_graph`
    /// is accepted for API compatibility and repeated backward calls work.
    /// `create_graph` records differentiable gradients for the supported
    /// elementwise and matrix-multiplication rules; unsupported backward rules
    /// return [`ErrorKind::UnsupportedOperator`].
    pub fn backward_with_options(
        &self,
        upstream: &Tensor,
        _retain_graph: bool,
        create_graph: bool,
    ) -> Result<()> {
        if self.dtype() != upstream.dtype() {
            return Err(Error::new(
                ErrorKind::DtypeMismatch,
                "backward gradient dtype does not match tensor dtype",
            ));
        }
        if self.shape != upstream.shape {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "backward gradient shape does not match tensor",
            ));
        }
        let mut grad_map: std::collections::HashMap<u64, Tensor> = std::collections::HashMap::new();
        grad_map.insert(self.grad_meta.id, upstream.clone());
        let mut nodes: Vec<Arc<GradNode>> = Vec::new();
        let mut visited = std::collections::HashSet::new();

        fn collect(
            tensor: &Tensor,
            nodes: &mut Vec<Arc<GradNode>>,
            visited: &mut std::collections::HashSet<u64>,
        ) {
            let Some(node) = tensor.grad_meta.grad_fn.clone() else {
                return;
            };
            if visited.insert(node.id) {
                for input in &node.inputs {
                    collect(input, nodes, visited);
                }
                nodes.push(node);
            }
        }

        collect(self, &mut nodes, &mut visited);
        if create_graph {
            for node in &nodes {
                validate_higher_order_node(node)?;
            }
        }
        let _grad_mode = if create_graph {
            enable_grad()
        } else {
            no_grad()
        };
        for node in nodes.into_iter().rev() {
            for (input, saved_version) in node.inputs.iter().zip(&node.saved_versions) {
                if saved_version
                    .is_some_and(|version| input.version.load(Ordering::Acquire) != version)
                {
                    return Err(Error::new(
                        ErrorKind::AutogradViolation,
                        "a tensor saved for backward was modified in place",
                    ));
                }
            }
            let upstream = grad_map.get(&node.id).cloned().ok_or_else(|| {
                Error::new(ErrorKind::InternalInvariant, "missing graph gradient")
            })?;
            if create_graph {
                apply_backward_higher_order(&node, &upstream, &mut grad_map)?;
            } else {
                apply_backward(&node, &upstream, &mut grad_map)?;
            }
        }
        Ok(())
    }

    fn from_f64_for_autograd(dtype: DType, values: &[f64], shape: Shape) -> Result<Self> {
        let storage = storage_from_f64_vec(dtype, &mut values.to_vec())?;
        Self::from_storage(storage, shape)
    }

    /// Computes dot product for two one-dimensional tensors.
    pub fn dot(&self, rhs: &Self) -> Result<Self> {
        if self.shape.rank() != 1 || rhs.shape.rank() != 1 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "dot requires one-dimensional tensors",
            ));
        }
        if self.dtype() != rhs.dtype() {
            return Err(Error::new(
                ErrorKind::DtypeMismatch,
                "dot tensors must have matching dtypes",
            ));
        }
        if self.numel() != rhs.numel() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "dot tensor lengths must match",
            ));
        }
        let value = rustorch_cpu::dot_f64(&self.as_f64_vec(), &rhs.as_f64_vec());
        let mut result = Self::scalar(value)?;
        attach_binary_grad(&mut result, self, rhs, GradOp::Matmul);
        Ok(result)
    }

    /// Computes outer product for two one-dimensional tensors.
    pub fn outer(&self, rhs: &Self) -> Result<Self> {
        if self.shape.rank() != 1 || rhs.shape.rank() != 1 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "outer requires one-dimensional tensors",
            ));
        }
        if self.dtype() != rhs.dtype() {
            return Err(Error::new(
                ErrorKind::DtypeMismatch,
                "outer tensors must have matching dtypes",
            ));
        }
        let mut values = Vec::with_capacity(self.numel() * rhs.numel());
        for left in self.as_f64_vec() {
            for right in rhs.as_f64_vec() {
                values.push(left * right);
            }
        }
        let storage = storage_from_f64_vec(self.dtype(), &mut values)?;
        let shape = Shape::new(vec![self.numel(), rhs.numel()])?;
        let mut result = Self::from_storage(storage, shape)?;
        attach_binary_grad(&mut result, self, rhs, GradOp::Mul);
        Ok(result)
    }

    /// Computes batched matrix multiplication for rank-3 tensors.
    ///
    /// The left and right tensors must have matching batch dimensions.
    pub fn bmm(&self, rhs: &Self) -> Result<Self> {
        if self.shape.rank() != 3 || rhs.shape.rank() != 3 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "bmm requires rank-3 tensors",
            ));
        }
        if self.dtype() != rhs.dtype() {
            return Err(Error::new(
                ErrorKind::DtypeMismatch,
                "bmm tensors must have matching dtypes",
            ));
        }
        let batch = self.shape.dims()[0];
        if rhs.shape.dims()[0] != batch {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "bmm batch dimensions must match",
            ));
        }
        let rows = self.shape.dims()[1];
        let inner = self.shape.dims()[2];
        if rhs.shape.dims()[1] != inner {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "bmm inner dimensions do not match",
            ));
        }
        let columns = rhs.shape.dims()[2];
        let left = self.as_f64_vec();
        let right = rhs.as_f64_vec();
        let mut values = Vec::with_capacity(batch * rows * columns);
        let left_batch = rows * inner;
        let right_batch = inner * columns;
        for batch_index in 0..batch {
            let left_offset = batch_index * left_batch;
            let right_offset = batch_index * right_batch;
            let batch_left = &left[left_offset..left_offset + left_batch];
            let batch_right = &right[right_offset..right_offset + right_batch];
            values.extend(rustorch_cpu::gemm_f64(
                batch_left,
                batch_right,
                rows,
                inner,
                columns,
            ));
        }
        let storage = storage_from_f64_vec(self.dtype(), &mut values)?;
        let mut result = Self::from_storage(storage, Shape::new(vec![batch, rows, columns])?)?;
        attach_binary_grad(&mut result, self, rhs, GradOp::Bmm);
        Ok(result)
    }

    /// Computes matrix multiplication for one- and two-dimensional tensors.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.shape.rank() == 1 && rhs.shape.rank() == 1 {
            return self.dot(rhs);
        }
        if self.shape.rank() == 3 || rhs.shape.rank() == 3 {
            return self.bmm(rhs);
        }
        if self.shape.rank() != 2 || rhs.shape.rank() != 2 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "matmul supports vectors, matrices, and rank-3 batches",
            ));
        }
        if self.dtype() != rhs.dtype() {
            return Err(Error::new(
                ErrorKind::DtypeMismatch,
                "matmul tensors must have matching dtypes",
            ));
        }
        let rows = self.shape.dims()[0];
        let inner = self.shape.dims()[1];
        if rhs.shape.dims()[0] != inner {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "matmul inner dimensions do not match",
            ));
        }
        let columns = rhs.shape.dims()[1];
        let left = self.as_f64_vec();
        let right = rhs.as_f64_vec();
        let mut values = rustorch_cpu::gemm_f64(&left, &right, rows, inner, columns);
        let storage = storage_from_f64_vec(self.dtype(), &mut values)?;
        let mut result = Self::from_storage(storage, Shape::new(vec![rows, columns])?)?;
        attach_binary_grad(&mut result, self, rhs, GradOp::Matmul);
        Ok(result)
    }

    /// Returns the trace of a square matrix.
    pub fn trace(&self) -> Result<Self> {
        if self.shape.rank() != 2 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "trace requires a two-dimensional tensor",
            ));
        }
        let rows = self.shape.dims()[0];
        let columns = self.shape.dims()[1];
        if rows != columns {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "trace requires a square matrix",
            ));
        }
        let mut sum = 0.0;
        for index in 0..rows {
            sum += self.get(&[index, index])?;
        }
        Self::scalar(sum)
    }

    /// Stable softmax over one dimension.
    pub fn softmax(&self, dim: isize) -> Result<Self> {
        let dim = normalize_dim(dim, self.shape.rank())?;
        let max = self.max_dim(dim, true)?;
        let shifted = self.sub_broadcast_dim(&max, dim)?;
        let exponent = unary_op(&shifted, GradOp::Exp, f64::exp)?;
        let denominator = exponent.sum_dim(dim as isize, true)?;
        exponent.div_broadcast_dim(&denominator, dim)
    }

    /// Stable log-softmax over one dimension.
    pub fn log_softmax(&self, dim: isize) -> Result<Self> {
        let softmax = self.softmax(dim)?;
        unary_op(&softmax, GradOp::Log, f64::ln)
    }

    /// Stable log-sum-exp over one dimension.
    pub fn logsumexp(&self, dim: isize, keepdim: bool) -> Result<Self> {
        let dim = normalize_dim(dim, self.shape.rank())?;
        let max = self.max_dim(dim, true)?;
        let shifted = self.sub_broadcast_dim(&max, dim)?;
        let exponent = unary_op(&shifted, GradOp::Exp, f64::exp)?;
        let sum = exponent.sum_dim(dim as isize, keepdim)?;
        if keepdim {
            unary_op(&sum, GradOp::Log, f64::ln).and_then(|logged| logged.add_broadcast(&max))
        } else {
            let logged = unary_op(&sum, GradOp::Log, f64::ln)?;
            let max_squeezed = max.squeeze()?;
            logged.add(&max_squeezed)
        }
    }

    /// Gathers values along a dimension using an index tensor represented by
    /// one index per output coordinate.
    pub fn gather(&self, dim: usize, indices: &[usize], index_shape: &[usize]) -> Result<Self> {
        if dim >= self.shape.rank() {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "gather dimension is out of range",
            ));
        }
        let shape = Shape::new(index_shape)?;
        if shape.rank() != self.shape.rank() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "gather index rank must match the source rank",
            ));
        }
        if shape.numel() != indices.len() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "gather index count does not match its shape",
            ));
        }
        let strides = Strides::contiguous(&shape);
        let mut values = Vec::with_capacity(shape.numel());
        for (flat, &index) in indices.iter().enumerate() {
            let mut remainder = flat;
            let mut coordinates = vec![0usize; shape.rank()];
            for axis in 0..shape.rank() {
                coordinates[axis] = remainder / strides.values()[axis];
                remainder %= strides.values()[axis];
            }
            if index >= self.shape.dims()[dim] {
                return Err(Error::new(
                    ErrorKind::InvalidIndex,
                    "gather index is outside the source dimension",
                ));
            }
            coordinates[dim] = index;
            values.push(self.get(&coordinates)?);
        }
        let mut storage_values = values;
        let storage = storage_from_f64_vec(self.dtype(), &mut storage_values)?;
        let mut result = Self::from_storage(storage, shape)?;
        attach_unary_grad_with_meta(
            &mut result,
            self,
            GradOp::Gather {
                dim,
                indices: indices.to_vec(),
            },
        );
        Ok(result)
    }

    /// Scatters source values along a dimension using one flat index per source
    /// coordinate. Source and index shapes must match.
    pub fn scatter(
        &self,
        dim: usize,
        indices: &[usize],
        index_shape: &[usize],
        source: &Self,
    ) -> Result<Self> {
        if dim >= self.shape.rank() {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "scatter dimension is out of range",
            ));
        }
        if self.dtype() != source.dtype() {
            return Err(Error::new(
                ErrorKind::DtypeMismatch,
                "scatter tensors must have matching dtypes",
            ));
        }
        let shape = Shape::new(index_shape)?;
        if shape.rank() != self.shape.rank() || shape != source.shape {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "scatter index and source shapes must match the source rank",
            ));
        }
        if shape.numel() != indices.len() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "scatter index count does not match its shape",
            ));
        }
        let mut result = self.clone_detached()?;
        let strides = Strides::contiguous(&shape);
        for (flat, &index) in indices.iter().enumerate() {
            let mut remainder = flat;
            let mut coordinates = vec![0usize; shape.rank()];
            for axis in 0..shape.rank() {
                coordinates[axis] = remainder / strides.values()[axis];
                remainder %= strides.values()[axis];
            }
            let source_coordinates = coordinates.clone();
            if index >= self.shape.dims()[dim] {
                return Err(Error::new(
                    ErrorKind::InvalidIndex,
                    "scatter index is outside the destination dimension",
                ));
            }
            coordinates[dim] = index;
            let source_value = source.get(&source_coordinates)?;
            let linear = result.linear_index(&coordinates)?;
            Arc::get_mut(&mut result.storage)
                .ok_or_else(|| {
                    Error::new(
                        ErrorKind::AutogradViolation,
                        "scatter result storage is aliased",
                    )
                })?
                .set(linear, Scalar::Float(source_value))?;
        }
        Ok(result)
    }

    /// Selects elements along a dimension using a flat integer index tensor.
    pub fn index_select(&self, dim: usize, indices: &[usize]) -> Result<Self> {
        if dim >= self.shape.rank() {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "index_select dimension is out of range",
            ));
        }
        let mut dimensions = self.shape.dims().to_vec();
        dimensions[dim] = indices.len();
        let shape = Shape::new(dimensions)?;
        let mut values = Vec::with_capacity(shape.numel());
        for flat in 0..shape.numel() {
            let strides = Strides::contiguous(&shape);
            let mut remainder = flat;
            let mut coords = vec![0usize; shape.rank()];
            for (axis, coordinate) in coords.iter_mut().enumerate().take(shape.rank()) {
                *coordinate = remainder / strides.values()[axis];
                remainder %= strides.values()[axis];
            }
            let selected = coords[dim];
            if selected >= indices.len() {
                return Err(Error::new(
                    ErrorKind::InvalidIndex,
                    "index_select index overflow",
                ));
            }
            if indices[selected] >= self.shape.dims()[dim] {
                return Err(Error::new(
                    ErrorKind::InvalidIndex,
                    "index_select index is outside the tensor",
                ));
            }
            coords[dim] = indices[selected];
            values.push(self.get(&coords)?);
        }
        let mut storage_values = values;
        let storage = storage_from_f64_vec(self.dtype(), &mut storage_values)?;
        let mut result = Self::from_storage(storage, shape)?;
        attach_unary_grad_with_meta(
            &mut result,
            self,
            GradOp::IndexSelect {
                dim,
                indices: indices.to_vec(),
            },
        );
        Ok(result)
    }

    /// Returns values and flat indices for the largest values along an axis.
    pub fn topk(&self, k: usize, dim: isize, largest: bool) -> Result<(Self, Self)> {
        let dim = normalize_dim(dim, self.shape.rank())?;
        if k > self.shape.dims()[dim] {
            return Err(Error::new(
                ErrorKind::InvalidIndex,
                "topk k exceeds the dimension length",
            ));
        }
        let mut dimensions = self.shape.dims().to_vec();
        dimensions[dim] = k;
        let output_shape = Shape::new(dimensions)?;
        let mut values = Vec::with_capacity(output_shape.numel());
        let mut indices = Vec::with_capacity(output_shape.numel());
        let output_strides = Strides::contiguous(&output_shape);
        for flat in 0..output_shape.numel() {
            let mut remainder = flat;
            let mut coords = vec![0usize; self.shape.rank()];
            for (axis, coordinate) in coords.iter_mut().enumerate().take(self.shape.rank()) {
                *coordinate = remainder / output_strides.values()[axis];
                remainder %= output_strides.values()[axis];
            }
            let mut candidates = Vec::with_capacity(self.shape.dims()[dim]);
            let mut source_coords = coords.clone();
            for index in 0..self.shape.dims()[dim] {
                source_coords[dim] = index;
                candidates.push((index, self.get(&source_coords)?));
            }
            candidates.sort_by(|left, right| {
                if largest {
                    right
                        .1
                        .partial_cmp(&left.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                } else {
                    left.1
                        .partial_cmp(&right.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                }
            });
            let selected = coords[dim];
            values.push(candidates[selected].1);
            indices.push(candidates[selected].0 as f64);
        }
        let mut value_storage = values;
        let mut index_storage = indices;
        let values = Self::from_storage(
            storage_from_f64_vec(self.dtype(), &mut value_storage)?,
            output_shape.clone(),
        )?;
        let indices = Self::from_storage(
            storage_from_f64_vec(DType::Int64, &mut index_storage)?,
            output_shape,
        )?;
        Ok((values, indices))
    }

    /// Computes cumulative sums along one dimension.
    pub fn cumsum(&self, dim: isize) -> Result<Self> {
        let dim = normalize_dim(dim, self.shape.rank())?;
        let mut values = vec![0.0; self.numel()];
        let strides = Strides::contiguous(&self.shape);
        for (flat, value) in values.iter_mut().enumerate().take(self.numel()) {
            let mut remainder = flat;
            let mut coords = vec![0usize; self.shape.rank()];
            for (axis, coordinate) in coords.iter_mut().enumerate().take(self.shape.rank()) {
                *coordinate = remainder / strides.values()[axis];
                remainder %= strides.values()[axis];
            }
            let mut sum = 0.0;
            for index in 0..=coords[dim] {
                coords[dim] = index;
                sum += self.get(&coords)?;
            }
            *value = sum;
        }
        let storage = storage_from_f64_vec(reduction_output_dtype(self.dtype()), &mut values)?;
        Self::from_storage(storage, self.shape.clone())
    }

    /// Computes cumulative products along one dimension.
    pub fn cumprod(&self, dim: isize) -> Result<Self> {
        let dim = normalize_dim(dim, self.shape.rank())?;
        let mut values = vec![1.0; self.numel()];
        let strides = Strides::contiguous(&self.shape);
        for (flat, value) in values.iter_mut().enumerate().take(self.numel()) {
            let mut remainder = flat;
            let mut coords = vec![0usize; self.shape.rank()];
            for (axis, coordinate) in coords.iter_mut().enumerate().take(self.shape.rank()) {
                *coordinate = remainder / strides.values()[axis];
                remainder %= strides.values()[axis];
            }
            let mut product = 1.0;
            for index in 0..=coords[dim] {
                coords[dim] = index;
                product *= self.get(&coords)?;
            }
            *value = product;
        }
        let mut storage_values = values;
        let storage =
            storage_from_f64_vec(reduction_output_dtype(self.dtype()), &mut storage_values)?;
        Self::from_storage(storage, self.shape.clone())
    }

    /// Computes cumulative minima along one dimension.
    pub fn cummin(&self, dim: isize) -> Result<(Self, Self)> {
        self.cumulative_extreme(dim, false)
    }

    /// Computes cumulative maxima along one dimension.
    pub fn cummax(&self, dim: isize) -> Result<(Self, Self)> {
        self.cumulative_extreme(dim, true)
    }

    fn cumulative_extreme(&self, dim: isize, find_max: bool) -> Result<(Self, Self)> {
        let dim = normalize_dim(dim, self.shape.rank())?;
        let mut values = Vec::with_capacity(self.numel());
        let mut indices = Vec::with_capacity(self.numel());
        let strides = Strides::contiguous(&self.shape);
        for flat in 0..self.numel() {
            let mut remainder = flat;
            let mut coords = vec![0usize; self.shape.rank()];
            for (axis, coordinate) in coords.iter_mut().enumerate().take(self.shape.rank()) {
                *coordinate = remainder / strides.values()[axis];
                remainder %= strides.values()[axis];
            }
            let mut extreme = f64::NEG_INFINITY;
            let mut extreme_index = 0usize;
            if !find_max {
                extreme = f64::INFINITY;
            }
            for index in 0..=coords[dim] {
                coords[dim] = index;
                let candidate = self.get(&coords)?;
                let is_better = if find_max {
                    candidate > extreme
                } else {
                    candidate < extreme
                };
                if is_better {
                    extreme = candidate;
                    extreme_index = index;
                }
            }
            values.push(extreme);
            indices.push(extreme_index as f64);
        }
        let mut value_storage = values;
        let mut index_storage = indices;
        let values = Self::from_storage(
            storage_from_f64_vec(reduction_output_dtype(self.dtype()), &mut value_storage)?,
            self.shape.clone(),
        )?;
        let indices = Self::from_storage(
            storage_from_f64_vec(DType::Int64, &mut index_storage)?,
            self.shape.clone(),
        )?;
        Ok((values, indices))
    }

    /// Searches sorted boundaries for insertion positions.
    pub fn searchsorted(&self, values: &Self, right: bool) -> Result<Self> {
        if self.ndim() != 1 || values.ndim() > 1 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "searchsorted requires a rank-1 boundary tensor",
            ));
        }
        if self.dtype() != values.dtype() {
            return Err(Error::new(
                ErrorKind::DtypeMismatch,
                "searchsorted tensors must have matching dtypes",
            ));
        }
        let boundaries = self.as_f64_vec();
        let mut positions = Vec::with_capacity(values.numel());
        for value in values.as_f64_vec() {
            let mut low = 0usize;
            let mut high = boundaries.len();
            while low < high {
                let middle = low + (high - low) / 2;
                let bound = boundaries[middle];
                let go_right = if right { bound <= value } else { bound < value };
                if go_right {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            positions.push(low as f64);
        }
        let mut storage_values = positions;
        let storage = storage_from_f64_vec(DType::Int64, &mut storage_values)?;
        Self::from_storage(storage, values.shape.clone())
    }

    fn max_dim(&self, dim: usize, keepdim: bool) -> Result<Self> {
        let mut output_dimensions = self.shape.dims().to_vec();
        if keepdim {
            output_dimensions[dim] = 1;
        } else {
            output_dimensions.remove(dim);
        }
        let output_shape = if output_dimensions.is_empty() {
            Shape::scalar()
        } else {
            Shape::new(output_dimensions)?
        };
        let mut values = vec![f64::NEG_INFINITY; output_shape.numel()];
        let output_strides = Strides::contiguous(&output_shape);
        for (flat, value) in values.iter_mut().enumerate() {
            let mut coords = vec![0usize; self.shape.rank()];
            let mut remainder = flat;
            let mut output_axis = 0usize;
            for (axis, coordinate) in coords.iter_mut().enumerate().take(self.shape.rank()) {
                if axis == dim {
                    continue;
                }
                *coordinate = if output_shape.is_scalar() {
                    0
                } else {
                    remainder / output_strides.values()[output_axis]
                };
                if !output_shape.is_scalar() {
                    remainder %= output_strides.values()[output_axis];
                }
                output_axis += 1;
            }
            for reduced in 0..self.shape.dims()[dim] {
                coords[dim] = reduced;
                *value = value.max(self.get(&coords)?);
            }
        }
        let storage = storage_from_f64_vec(self.dtype(), &mut values)?;
        Self::from_storage(storage, output_shape)
    }

    fn sub_broadcast_dim(&self, rhs: &Self, dim: usize) -> Result<Self> {
        let mut rhs_dimensions = rhs.shape.dims().to_vec();
        if rhs.shape.is_scalar() {
            return self.sub(rhs);
        }
        if rhs_dimensions.len() != self.shape.rank() {
            rhs_dimensions.insert(dim, 1);
        }
        if rhs_dimensions.len() == self.shape.rank() {
            return self.sub(rhs);
        }
        let shape = broadcast_shape(self.shape.dims(), rhs.shape.dims())?;
        let left_values = self.broadcast_values(&shape)?;
        let right_values = rhs.broadcast_values(&shape)?;
        let mut values: Vec<f64> = left_values
            .iter()
            .zip(right_values)
            .map(|(&left, right)| left - right)
            .collect();
        let storage = storage_from_f64_vec(self.dtype(), &mut values)?;
        Self::from_storage(storage, shape)
    }

    fn div_broadcast_dim(&self, rhs: &Self, dim: usize) -> Result<Self> {
        let _ = dim;
        if rhs.shape.is_scalar() {
            return self.div(rhs);
        }
        let shape = broadcast_shape(self.shape.dims(), rhs.shape.dims())?;
        let left_values = self.broadcast_values(&shape)?;
        let right_values = rhs.broadcast_values(&shape)?;
        let mut values: Vec<f64> = left_values
            .iter()
            .zip(right_values)
            .map(|(&left, right)| left / right)
            .collect();
        let storage = storage_from_f64_vec(self.dtype(), &mut values)?;
        Self::from_storage(storage, shape)
    }

    fn add_broadcast(&self, rhs: &Self) -> Result<Self> {
        let shape = broadcast_shape(self.shape.dims(), rhs.shape.dims())?;
        let left_values = self.broadcast_values(&shape)?;
        let right_values = rhs.broadcast_values(&shape)?;
        let mut values: Vec<f64> = left_values
            .iter()
            .zip(right_values)
            .map(|(&left, right)| left + right)
            .collect();
        let storage = storage_from_f64_vec(self.dtype(), &mut values)?;
        Self::from_storage(storage, shape)
    }
}

impl Clone for Tensor {
    fn clone(&self) -> Self {
        Self {
            storage: Arc::clone(&self.storage),
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            storage_offset: self.storage_offset,
            grad_meta: Arc::new((*self.grad_meta).clone()),
            version: Arc::clone(&self.version),
            hooks: Arc::clone(&self.hooks),
        }
    }
}

impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        self.dtype() == other.dtype()
            && self.shape == other.shape
            && self.as_f64_vec() == other.as_f64_vec()
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Tensor(shape={:?}, dtype={}, device=cpu, values={:?})",
            self.shape.dims(),
            self.dtype(),
            self.as_f64_vec()
        )
    }
}

fn view_storage_size(shape: &Shape, strides: &Strides, offset: usize) -> Result<usize> {
    if shape.is_scalar() {
        return offset
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::InvalidIndex, "scalar view offset overflow"));
    }
    let mut extent = offset;
    for (&dimension, &stride) in shape.dims().iter().zip(strides.values()) {
        if dimension == 0 {
            continue;
        }
        let contribution = dimension
            .checked_sub(1)
            .and_then(|value| value.checked_mul(stride))
            .ok_or_else(|| Error::new(ErrorKind::InvalidIndex, "view extent overflow"))?;
        extent = extent
            .checked_add(contribution)
            .ok_or_else(|| Error::new(ErrorKind::InvalidIndex, "view extent overflow"))?;
    }
    Ok(extent.saturating_add(1))
}

fn storage_full(dtype: DType, numel: usize, scalar: Scalar) -> Result<Storage> {
    let mut storage = match dtype {
        DType::Bool => Storage::Bool(vec![false; numel]),
        DType::Int8 => Storage::Int8(vec![0; numel]),
        DType::UInt8 => Storage::UInt8(vec![0; numel]),
        DType::Int16 => Storage::Int16(vec![0; numel]),
        DType::UInt16 => Storage::UInt16(vec![0; numel]),
        DType::Int32 => Storage::Int32(vec![0; numel]),
        DType::UInt32 => Storage::UInt32(vec![0; numel]),
        DType::Int64 => Storage::Int64(vec![0; numel]),
        DType::UInt64 => Storage::UInt64(vec![0; numel]),
        DType::Float16 => Storage::Float16(vec![0; numel]),
        DType::BFloat16 => Storage::BFloat16(vec![0; numel]),
        DType::Float32 => Storage::Float32(vec![0.0; numel]),
        DType::Float64 => Storage::Float64(vec![0.0; numel]),
    };
    for index in 0..numel {
        storage.set(index, scalar)?;
    }
    Ok(storage)
}

fn storage_from_f64_vec(dtype: DType, values: &mut [f64]) -> Result<Storage> {
    let mut storage = storage_full(dtype, values.len(), Scalar::Int(0))?;
    for (index, &value) in values.iter().enumerate() {
        storage.set(index, Scalar::Float(value))?;
    }
    Ok(storage)
}

fn binary_op(
    left: &Tensor,
    right: &Tensor,
    op: GradOp,
    operation: impl Fn(f64, f64) -> f64,
) -> Result<Tensor> {
    if left.dtype() != right.dtype() {
        return Err(Error::new(
            ErrorKind::DtypeMismatch,
            "binary tensor operations require matching dtypes",
        ));
    }
    let shape = broadcast_shape(left.shape.dims(), right.shape.dims())?;
    let left_values = left.broadcast_values(&shape)?;
    let right_values = right.broadcast_values(&shape)?;
    let values: Vec<f64> = left_values
        .iter()
        .zip(right_values)
        .map(|(&a, b)| operation(a, b))
        .collect();
    let storage = storage_from_f64_vec(left.dtype(), &mut values.clone())?;
    let mut result = Tensor::from_storage(storage, shape)?;
    attach_binary_grad(&mut result, left, right, op);
    Ok(result)
}

fn attach_binary_grad(result: &mut Tensor, left: &Tensor, right: &Tensor, op: GradOp) {
    if !grad_enabled() || (!left.requires_grad() && !right.requires_grad()) {
        return;
    }
    let mut meta = (*result.grad_meta).clone();
    meta.requires_grad = true;
    meta.is_leaf = false;
    let id = result.grad_meta.id;
    let inputs = vec![Arc::new(left.clone()), Arc::new(right.clone())];
    let saved_versions = saved_versions(&op, &inputs);
    meta.grad_fn = Some(Arc::new(GradNode {
        id,
        op,
        inputs,
        saved_versions,
    }));
    result.grad_meta = Arc::new(meta);
}

fn attach_unary_grad(result: &mut Tensor, input: &Tensor, op: GradOp) {
    attach_unary_grad_with_meta(result, input, op);
}

fn attach_unary_grad_with_meta(result: &mut Tensor, input: &Tensor, op: GradOp) {
    if !grad_enabled() || !input.requires_grad() {
        return;
    }
    let mut meta = (*result.grad_meta).clone();
    meta.requires_grad = true;
    meta.is_leaf = false;
    let id = result.grad_meta.id;
    let node_inputs = vec![Arc::new(input.clone())];
    let saved_versions = saved_versions(&op, &node_inputs);
    meta.grad_fn = Some(Arc::new(GradNode {
        id,
        op,
        saved_versions,
        inputs: node_inputs,
    }));
    result.grad_meta = Arc::new(meta);
}

fn attach_many_grad(result: &mut Tensor, inputs: &[Tensor], op: GradOp) {
    if !grad_enabled() || !inputs.iter().any(Tensor::requires_grad) {
        return;
    }
    let node_inputs: Vec<Arc<Tensor>> = inputs.iter().cloned().map(Arc::new).collect();
    let saved_versions = saved_versions(&op, &node_inputs);
    let mut meta = (*result.grad_meta).clone();
    meta.requires_grad = true;
    meta.is_leaf = false;
    meta.grad_fn = Some(Arc::new(GradNode {
        id: result.grad_meta.id,
        op,
        inputs: node_inputs,
        saved_versions,
    }));
    result.grad_meta = Arc::new(meta);
}

fn saved_versions(op: &GradOp, inputs: &[Arc<Tensor>]) -> Vec<Option<u64>> {
    inputs
        .iter()
        .enumerate()
        .map(|(index, input)| {
            let needed = match op {
                GradOp::Mul | GradOp::Div | GradOp::Matmul | GradOp::Bmm => true,
                GradOp::Exp
                | GradOp::Log
                | GradOp::Tanh
                | GradOp::Sin
                | GradOp::Cos
                | GradOp::Sqrt
                | GradOp::Rsqrt
                | GradOp::Pow(_)
                | GradOp::Clamp => index == 0,
                GradOp::Where => index == 0,
                _ => false,
            };
            needed.then(|| input.version.load(Ordering::Acquire))
        })
        .collect()
}

fn unbroadcast_gradient(gradient: &Tensor, input: &Tensor) -> Result<Tensor> {
    if input.shape.is_scalar() {
        let mut values = vec![gradient.as_f64_vec().iter().copied().sum()];
        let storage = storage_from_f64_vec(input.dtype(), &mut values)?;
        return Tensor::from_storage(storage, Shape::scalar());
    }
    let output_dims = gradient.shape.dims();
    let input_dims = input.shape.dims();
    if output_dims.len() < input_dims.len() {
        return Err(Error::new(
            ErrorKind::InvalidShape,
            "gradient rank is smaller than input rank",
        ));
    }
    let offset = output_dims.len() - input_dims.len();
    let mut values = vec![0.0; input.numel()];
    let output_strides = Strides::contiguous(gradient.shape());
    let input_strides = Strides::contiguous(input.shape());
    for flat in 0..gradient.numel() {
        let mut remainder = flat;
        let mut output_coords = vec![0usize; output_dims.len()];
        for (axis, coordinate) in output_coords.iter_mut().enumerate() {
            *coordinate = remainder / output_strides.values()[axis];
            remainder %= output_strides.values()[axis];
        }
        let mut input_coords = vec![0usize; input_dims.len()];
        for axis in 0..input_dims.len() {
            let output_axis = offset + axis;
            input_coords[axis] = if input_dims[axis] == 1 {
                0
            } else {
                output_coords[output_axis]
            };
        }
        let input_flat = input_coords
            .iter()
            .enumerate()
            .fold(0usize, |index, (axis, &coordinate)| {
                index + coordinate * input_strides.values()[axis]
            });
        values[input_flat] += gradient.as_f64_vec()[flat];
    }
    let storage = storage_from_f64_vec(input.dtype(), &mut values)?;
    Tensor::from_storage(storage, input.shape.clone())
}

fn accumulate_gradient(input: &Tensor, gradient: Tensor) -> Result<()> {
    if !input.grad_meta.requires_grad {
        return Ok(());
    }
    if input.grad_meta.is_leaf || input.grad_meta.retain_grad {
        let mut guard = input
            .grad_meta
            .grad
            .lock()
            .map_err(|_| Error::new(ErrorKind::InternalInvariant, "gradient lock poisoned"))?;
        match guard.as_ref() {
            Some(existing) => {
                let added = existing.as_ref().add(&gradient)?;
                *guard = Some(Arc::new(added));
            }
            None => *guard = Some(Arc::new(gradient)),
        }
    }
    Ok(())
}

fn propagate_grad(
    input: &Arc<Tensor>,
    mut gradient: Tensor,
    grad_map: &mut std::collections::HashMap<u64, Tensor>,
) -> Result<()> {
    if input.grad_meta.requires_grad {
        let hooks = input
            .hooks
            .0
            .lock()
            .map_err(|_| Error::new(ErrorKind::InternalInvariant, "hook lock poisoned"))?
            .clone();
        for hook in hooks {
            let transformed = hook(&gradient)?;
            if transformed.shape != gradient.shape || transformed.dtype() != gradient.dtype() {
                return Err(Error::new(
                    ErrorKind::InvalidShape,
                    "gradient hook must preserve gradient shape and dtype",
                ));
            }
            gradient = transformed;
        }
        accumulate_gradient(input, gradient.clone())?;
        grad_map
            .entry(input.grad_meta.id)
            .and_modify(|existing| {
                if let Ok(added) = existing.add(&gradient) {
                    *existing = added;
                }
            })
            .or_insert(gradient);
    }
    Ok(())
}

fn validate_higher_order_node(node: &GradNode) -> Result<()> {
    let supported = matches!(
        &node.op,
        GradOp::Add
            | GradOp::Sub
            | GradOp::Mul
            | GradOp::Div
            | GradOp::Neg
            | GradOp::Pow(_)
            | GradOp::Exp
            | GradOp::Log
            | GradOp::Tanh
            | GradOp::Sin
            | GradOp::Cos
            | GradOp::Sqrt
            | GradOp::Rsqrt
            | GradOp::ScalarAdd(_)
            | GradOp::ScalarMul(_)
            | GradOp::Sum
            | GradOp::SumDim { .. }
            | GradOp::MeanDim { .. }
            | GradOp::Matmul
            | GradOp::Bmm
            | GradOp::Reshape
            | GradOp::Transpose { .. }
    );
    if !supported {
        return Err(Error::new(
            ErrorKind::UnsupportedOperator,
            format!("higher-order gradients for {:?} are unsupported", node.op),
        ));
    }
    if matches!(&node.op, GradOp::Mul | GradOp::Div) && node.inputs[0].shape != node.inputs[1].shape
    {
        return Err(Error::new(
            ErrorKind::UnsupportedOperator,
            "higher-order gradients for broadcasted multiplication or division are unsupported",
        ));
    }
    Ok(())
}

fn apply_backward_higher_order(
    node: &GradNode,
    upstream: &Tensor,
    grad_map: &mut std::collections::HashMap<u64, Tensor>,
) -> Result<()> {
    match &node.op {
        GradOp::Mul => {
            let left = &node.inputs[0];
            let right = &node.inputs[1];
            propagate_grad(left, upstream.mul(right)?, grad_map)?;
            propagate_grad(right, upstream.mul(left)?, grad_map)?;
        }
        GradOp::Div => {
            let left = &node.inputs[0];
            let right = &node.inputs[1];
            propagate_grad(left, upstream.div(right)?, grad_map)?;
            let right_squared = right.mul(right)?;
            let right_gradient = upstream.mul(left)?.div(&right_squared)?.neg()?;
            propagate_grad(right, right_gradient, grad_map)?;
        }
        GradOp::Pow(exponent) => {
            let input = &node.inputs[0];
            let exponent_value = scalar_to_f64(*exponent);
            let derivative = input
                .pow(exponent_value - 1.0)?
                .mul_scalar(exponent_value)?;
            propagate_grad(input, upstream.mul(&derivative)?, grad_map)?;
        }
        GradOp::Exp => {
            let input = &node.inputs[0];
            propagate_grad(input, upstream.mul(&input.exp()?)?, grad_map)?;
        }
        GradOp::Log => {
            let input = &node.inputs[0];
            propagate_grad(input, upstream.div(input)?, grad_map)?;
        }
        GradOp::Sin => {
            let input = &node.inputs[0];
            propagate_grad(input, upstream.mul(&input.cos()?)?, grad_map)?;
        }
        GradOp::Cos => {
            let input = &node.inputs[0];
            propagate_grad(input, upstream.mul(&input.sin()?)?.neg()?, grad_map)?;
        }
        GradOp::Tanh => {
            let input = &node.inputs[0];
            let output = input.tanh()?;
            let squared = output.mul(&output)?;
            let one = Tensor::ones(input.shape.dims(), TensorOptions::with_dtype(input.dtype()))?;
            let derivative = one.sub(&squared)?;
            propagate_grad(input, upstream.mul(&derivative)?, grad_map)?;
        }
        GradOp::Sqrt => {
            let input = &node.inputs[0];
            let denominator = input.sqrt()?.mul_scalar(2.0)?;
            propagate_grad(input, upstream.div(&denominator)?, grad_map)?;
        }
        GradOp::Rsqrt => {
            let input = &node.inputs[0];
            let derivative = input.pow(-1.5)?.mul_scalar(-0.5)?;
            propagate_grad(input, upstream.mul(&derivative)?, grad_map)?;
        }
        _ => apply_backward(node, upstream, grad_map)?,
    }
    Ok(())
}

fn apply_backward(
    node: &GradNode,
    upstream: &Tensor,
    grad_map: &mut std::collections::HashMap<u64, Tensor>,
) -> Result<()> {
    match &node.op {
        GradOp::Add => {
            let left = &node.inputs[0];
            let right = &node.inputs[1];
            let left_grad = unbroadcast_gradient(upstream, left)?;
            let right_grad = unbroadcast_gradient(upstream, right)?;
            propagate_grad(left, left_grad, grad_map)?;
            propagate_grad(right, right_grad, grad_map)?;
        }
        GradOp::Sub => {
            let left = &node.inputs[0];
            let right = &node.inputs[1];
            let left_grad = unbroadcast_gradient(upstream, left)?;
            let neg_values = right_grad_values(upstream)?;
            let right_grad = unbroadcast_gradient(
                &Tensor::from_f64_for_autograd(
                    upstream.dtype(),
                    &neg_values,
                    upstream.shape.clone(),
                )?,
                right,
            )?;
            propagate_grad(left, left_grad, grad_map)?;
            propagate_grad(right, right_grad, grad_map)?;
        }
        GradOp::Mul => {
            let left = &node.inputs[0];
            let right = &node.inputs[1];
            let up_values = upstream.as_f64_vec();
            let right_values = right.broadcast_values(upstream.shape())?;
            let left_values = left.broadcast_values(upstream.shape())?;
            let left_partial: Vec<f64> = up_values
                .iter()
                .zip(right_values)
                .map(|(&up, right)| up * right)
                .collect();
            let right_partial: Vec<f64> = up_values
                .iter()
                .zip(left_values)
                .map(|(&up, left)| up * left)
                .collect();
            let left_partial = Tensor::from_f64_for_autograd(
                upstream.dtype(),
                &left_partial,
                upstream.shape.clone(),
            )?;
            let right_partial = Tensor::from_f64_for_autograd(
                upstream.dtype(),
                &right_partial,
                upstream.shape.clone(),
            )?;
            let left_grad = unbroadcast_gradient(&left_partial, left)?;
            let right_grad = unbroadcast_gradient(&right_partial, right)?;
            propagate_grad(left, left_grad, grad_map)?;
            propagate_grad(right, right_grad, grad_map)?;
        }
        GradOp::Div => {
            let left = &node.inputs[0];
            let right = &node.inputs[1];
            let up_values = upstream.as_f64_vec();
            let left_values = left.broadcast_values(upstream.shape())?;
            let right_values = right.broadcast_values(upstream.shape())?;
            let left_partial: Vec<f64> = up_values
                .iter()
                .zip(right_values.iter())
                .map(|(&up, &right)| up / right)
                .collect();
            let right_partial: Vec<f64> = up_values
                .iter()
                .zip(left_values.iter())
                .zip(right_values.iter())
                .map(|((&up, left), &right)| -up * left / (right * right))
                .collect();
            let left_partial = Tensor::from_f64_for_autograd(
                upstream.dtype(),
                &left_partial,
                upstream.shape.clone(),
            )?;
            let right_partial = Tensor::from_f64_for_autograd(
                upstream.dtype(),
                &right_partial,
                upstream.shape.clone(),
            )?;
            let left_grad = unbroadcast_gradient(&left_partial, left)?;
            let right_grad = unbroadcast_gradient(&right_partial, right)?;
            propagate_grad(left, left_grad, grad_map)?;
            propagate_grad(right, right_grad, grad_map)?;
        }
        GradOp::Neg => {
            let input = &node.inputs[0];
            let mut values = upstream.as_f64_vec();
            for value in &mut values {
                *value = -*value;
            }
            let gradient =
                Tensor::from_f64_for_autograd(upstream.dtype(), &values, upstream.shape.clone())?;
            let gradient = unbroadcast_gradient(&gradient, input)?;
            propagate_grad(input, gradient, grad_map)?;
        }
        GradOp::ScalarAdd(_) => {
            let input = &node.inputs[0];
            let gradient = unbroadcast_gradient(upstream, input)?;
            propagate_grad(input, gradient, grad_map)?;
        }
        GradOp::ScalarMul(scalar) => {
            let input = &node.inputs[0];
            let scalar = scalar_to_f64(*scalar);
            let mut values = upstream.as_f64_vec();
            for value in &mut values {
                *value *= scalar;
            }
            let gradient =
                Tensor::from_f64_for_autograd(upstream.dtype(), &values, upstream.shape.clone())?;
            let gradient = unbroadcast_gradient(&gradient, input)?;
            propagate_grad(input, gradient, grad_map)?;
        }
        GradOp::Exp => {
            let input = &node.inputs[0];
            let output_values = input.exp()?.as_f64_vec();
            let up_values = upstream.as_f64_vec();
            let values: Vec<f64> = up_values
                .iter()
                .zip(output_values)
                .map(|(&up, output)| up * output)
                .collect();
            let gradient =
                Tensor::from_f64_for_autograd(upstream.dtype(), &values, upstream.shape.clone())?;
            let gradient = unbroadcast_gradient(&gradient, input)?;
            propagate_grad(input, gradient, grad_map)?;
        }
        GradOp::Log => {
            let input = &node.inputs[0];
            let input_values = input.broadcast_values(upstream.shape())?;
            let up_values = upstream.as_f64_vec();
            let values: Vec<f64> = up_values
                .iter()
                .zip(input_values)
                .map(|(&up, input)| up / input)
                .collect();
            let gradient =
                Tensor::from_f64_for_autograd(upstream.dtype(), &values, upstream.shape.clone())?;
            let gradient = unbroadcast_gradient(&gradient, input)?;
            propagate_grad(input, gradient, grad_map)?;
        }
        GradOp::Tanh => {
            let input = &node.inputs[0];
            let output = input.tanh()?;
            let output_values = output.as_f64_vec();
            let up_values = upstream.as_f64_vec();
            let values: Vec<f64> = up_values
                .iter()
                .zip(output_values)
                .map(|(&up, output)| up * (1.0 - output * output))
                .collect();
            let gradient =
                Tensor::from_f64_for_autograd(upstream.dtype(), &values, upstream.shape.clone())?;
            let gradient = unbroadcast_gradient(&gradient, input)?;
            propagate_grad(input, gradient, grad_map)?;
        }
        GradOp::Sqrt => {
            let input = &node.inputs[0];
            let output = input.sqrt()?;
            let up_values = upstream.as_f64_vec();
            let output_values = output.broadcast_values(upstream.shape())?;
            let values: Vec<f64> = up_values
                .iter()
                .zip(output_values)
                .map(|(&up, output)| up / (2.0 * output))
                .collect();
            let gradient =
                Tensor::from_f64_for_autograd(upstream.dtype(), &values, upstream.shape.clone())?;
            let gradient = unbroadcast_gradient(&gradient, input)?;
            propagate_grad(input, gradient, grad_map)?;
        }
        GradOp::Pow(exponent) => {
            let input = &node.inputs[0];
            let exponent = scalar_to_f64(*exponent);
            let input_values = input.broadcast_values(upstream.shape())?;
            let up_values = upstream.as_f64_vec();
            let values: Vec<f64> = up_values
                .iter()
                .zip(input_values)
                .map(|(&up, input)| up * exponent * input.powf(exponent - 1.0))
                .collect();
            let gradient =
                Tensor::from_f64_for_autograd(upstream.dtype(), &values, upstream.shape.clone())?;
            let gradient = unbroadcast_gradient(&gradient, input)?;
            propagate_grad(input, gradient, grad_map)?;
        }
        GradOp::Sin => {
            let input = &node.inputs[0];
            let cos_values = input.cos()?.broadcast_values(upstream.shape())?;
            let values: Vec<f64> = upstream
                .as_f64_vec()
                .iter()
                .zip(cos_values)
                .map(|(&up, cos)| up * cos)
                .collect();
            let gradient =
                Tensor::from_f64_for_autograd(upstream.dtype(), &values, upstream.shape.clone())?;
            let gradient = unbroadcast_gradient(&gradient, input)?;
            propagate_grad(input, gradient, grad_map)?;
        }
        GradOp::Cos => {
            let input = &node.inputs[0];
            let sin_values = input.sin()?.broadcast_values(upstream.shape())?;
            let values: Vec<f64> = upstream
                .as_f64_vec()
                .iter()
                .zip(sin_values)
                .map(|(&up, sin)| -up * sin)
                .collect();
            let gradient =
                Tensor::from_f64_for_autograd(upstream.dtype(), &values, upstream.shape.clone())?;
            let gradient = unbroadcast_gradient(&gradient, input)?;
            propagate_grad(input, gradient, grad_map)?;
        }
        GradOp::Matmul => {
            let left = &node.inputs[0];
            let right = &node.inputs[1];
            if left.shape.rank() == 2 && right.shape.rank() == 2 {
                let right_t = right.transpose(0, 1)?;
                let left_t = left.transpose(0, 1)?;
                let left_grad = upstream.matmul(&right_t)?;
                let right_grad = left_t.matmul(upstream)?;
                propagate_grad(left, left_grad, grad_map)?;
                propagate_grad(right, right_grad, grad_map)?;
            } else if left.shape.rank() == 1 && right.shape.rank() == 1 {
                let left_grad = right.mul_scalar(upstream.as_f64_vec()[0])?;
                let right_grad = left.mul_scalar(upstream.as_f64_vec()[0])?;
                propagate_grad(left, left_grad, grad_map)?;
                propagate_grad(right, right_grad, grad_map)?;
            }
        }
        GradOp::Bmm => {
            let left = &node.inputs[0];
            let right = &node.inputs[1];
            if left.shape.rank() == 3 && right.shape.rank() == 3 {
                let right_t = right.permute(&[0, 2, 1])?;
                let left_t = left.permute(&[0, 2, 1])?;
                let left_grad = upstream.bmm(&right_t)?;
                let right_grad = left_t.bmm(upstream)?;
                propagate_grad(left, left_grad, grad_map)?;
                propagate_grad(right, right_grad, grad_map)?;
            }
        }
        GradOp::Reshape => {
            let input = &node.inputs[0];
            let values = upstream.as_f64_vec();
            let gradient =
                Tensor::from_f64_for_autograd(upstream.dtype(), &values, input.shape.clone())?;
            propagate_grad(input, gradient, grad_map)?;
        }
        GradOp::Transpose { dim0, dim1 } => {
            let input = &node.inputs[0];
            propagate_grad(input, upstream.transpose(*dim0, *dim1)?, grad_map)?;
        }
        GradOp::Permute { dims } => {
            let input = &node.inputs[0];
            let mut inverse = vec![0usize; dims.len()];
            for (output_axis, &input_axis) in dims.iter().enumerate() {
                inverse[input_axis] = output_axis;
            }
            propagate_grad(input, upstream.permute(&inverse)?, grad_map)?;
        }
        GradOp::Cat { dim, sizes } => {
            let mut offset = 0usize;
            for (input, &size) in node.inputs.iter().zip(sizes) {
                let gradient = upstream.narrow(*dim, offset, size)?.clone_detached()?;
                propagate_grad(input, gradient, grad_map)?;
                offset += size;
            }
        }
        GradOp::Where => {
            let condition = &node.inputs[0];
            let x = &node.inputs[1];
            let y = &node.inputs[2];
            let condition_values = condition.broadcast_values(upstream.shape())?;
            let upstream_values = upstream.as_f64_vec();
            let x_values: Vec<f64> = upstream_values
                .iter()
                .zip(&condition_values)
                .map(|(&gradient, &condition)| if condition != 0.0 { gradient } else { 0.0 })
                .collect();
            let y_values: Vec<f64> = upstream_values
                .iter()
                .zip(condition_values)
                .map(|(&gradient, condition)| if condition == 0.0 { gradient } else { 0.0 })
                .collect();
            let x_partial =
                Tensor::from_f64_for_autograd(upstream.dtype(), &x_values, upstream.shape.clone())?;
            let y_partial =
                Tensor::from_f64_for_autograd(upstream.dtype(), &y_values, upstream.shape.clone())?;
            propagate_grad(x, unbroadcast_gradient(&x_partial, x)?, grad_map)?;
            propagate_grad(y, unbroadcast_gradient(&y_partial, y)?, grad_map)?;
        }
        GradOp::IndexSelect { dim, indices } => {
            let input = &node.inputs[0];
            let mut values = vec![0.0; input.numel()];
            let input_strides = Strides::contiguous(input.shape());
            let output_strides = Strides::contiguous(upstream.shape());
            let upstream_values = upstream.as_f64_vec();
            for (flat, &gradient) in upstream_values.iter().enumerate() {
                let mut remainder = flat;
                let mut coords = vec![0usize; upstream.shape.rank()];
                for (axis, coordinate) in coords.iter_mut().enumerate() {
                    *coordinate = remainder / output_strides.values()[axis];
                    remainder %= output_strides.values()[axis];
                }
                let selected = indices[coords[*dim]];
                coords[*dim] = selected;
                let input_flat =
                    coords
                        .iter()
                        .enumerate()
                        .fold(0usize, |offset, (axis, &coordinate)| {
                            offset + coordinate * input_strides.values()[axis]
                        });
                values[input_flat] += gradient;
            }
            propagate_grad(
                input,
                Tensor::from_f64_for_autograd(input.dtype(), &values, input.shape.clone())?,
                grad_map,
            )?;
        }
        GradOp::Gather { dim, indices } => {
            let input = &node.inputs[0];
            let mut values = vec![0.0; input.numel()];
            let input_strides = Strides::contiguous(input.shape());
            let output_strides = Strides::contiguous(upstream.shape());
            let upstream_values = upstream.as_f64_vec();
            for (flat, &gradient) in upstream_values.iter().enumerate() {
                let mut remainder = flat;
                let mut coords = vec![0usize; upstream.shape.rank()];
                for (axis, coordinate) in coords.iter_mut().enumerate() {
                    *coordinate = remainder / output_strides.values()[axis];
                    remainder %= output_strides.values()[axis];
                }
                coords[*dim] = indices[flat];
                let input_flat =
                    coords
                        .iter()
                        .enumerate()
                        .fold(0usize, |offset, (axis, &coordinate)| {
                            offset + coordinate * input_strides.values()[axis]
                        });
                values[input_flat] += gradient;
            }
            propagate_grad(
                input,
                Tensor::from_f64_for_autograd(input.dtype(), &values, input.shape.clone())?,
                grad_map,
            )?;
        }
        GradOp::Sum => {
            let input = &node.inputs[0];
            let mut values = vec![0.0; input.numel()];
            let up_values = upstream.as_f64_vec();
            let upstream_value = up_values.first().copied().unwrap_or(0.0);
            values.fill(upstream_value);
            let gradient =
                Tensor::from_f64_for_autograd(input.dtype(), &values, input.shape.clone())?;
            propagate_grad(input, gradient, grad_map)?;
        }
        GradOp::SumDim { dim, keepdim } => {
            let input = &node.inputs[0];
            let mut values = vec![0.0; input.numel()];
            for (flat, value) in values.iter_mut().enumerate() {
                let mut coords = vec![0usize; input.shape.rank()];
                let strides = Strides::contiguous(input.shape());
                let mut remainder = flat;
                for (axis, coordinate) in coords.iter_mut().enumerate() {
                    *coordinate = remainder / strides.values()[axis];
                    remainder %= strides.values()[axis];
                }
                let mut reduced_coords = coords.clone();
                reduced_coords[*dim] = 0;
                if *keepdim {
                    let grad_shape = upstream.shape.clone();
                    let grad_strides = Strides::contiguous(&grad_shape);
                    let mut grad_remainder = reduced_coords.iter().enumerate().fold(
                        0usize,
                        |index, (axis, &coordinate)| {
                            index + coordinate * grad_strides.values()[axis]
                        },
                    );
                    grad_remainder = grad_remainder.min(upstream.numel().saturating_sub(1));
                    *value = upstream.as_f64_vec()[grad_remainder];
                } else {
                    let grad_shape = upstream.shape.clone();
                    let grad_strides = Strides::contiguous(&grad_shape);
                    let mut output_coords = reduced_coords.clone();
                    output_coords.remove(*dim);
                    let grad_flat = output_coords.iter().enumerate().fold(
                        0usize,
                        |index, (axis, &coordinate)| {
                            if axis < grad_strides.values().len() {
                                index + coordinate * grad_strides.values()[axis]
                            } else {
                                index
                            }
                        },
                    );
                    *value = upstream.as_f64_vec()[grad_flat];
                }
            }
            let gradient =
                Tensor::from_f64_for_autograd(input.dtype(), &values, input.shape.clone())?;
            propagate_grad(input, gradient, grad_map)?;
        }
        other => {
            return Err(Error::new(
                ErrorKind::UnsupportedOperator,
                format!("backward rule for {other:?} is not implemented"),
            ));
        }
    }
    Ok(())
}

fn right_grad_values(upstream: &Tensor) -> Result<Vec<f64>> {
    Ok(upstream
        .as_f64_vec()
        .into_iter()
        .map(|value| -value)
        .collect())
}

fn binary_bool_op(
    left: &Tensor,
    right: &Tensor,
    operation: impl Fn(f64, f64) -> bool,
) -> Result<Tensor> {
    if left.dtype() != right.dtype() {
        return Err(Error::new(
            ErrorKind::DtypeMismatch,
            "binary tensor operations require matching dtypes",
        ));
    }
    let shape = broadcast_shape(left.shape.dims(), right.shape.dims())?;
    let left_values = left.broadcast_values(&shape)?;
    let right_values = right.broadcast_values(&shape)?;
    let values: Vec<bool> = left_values
        .iter()
        .zip(right_values)
        .map(|(&a, b)| operation(a, b))
        .collect();
    Tensor::from_storage(Storage::Bool(values), shape)
}

fn scalar_op(
    tensor: &Tensor,
    scalar: Scalar,
    op: GradOp,
    operation: impl Fn(f64, f64) -> f64,
) -> Result<Tensor> {
    let scalar = scalar_to_f64(scalar);
    let values: Vec<f64> = tensor
        .as_f64_vec()
        .iter()
        .map(|&value| operation(value, scalar))
        .collect();
    let storage = storage_from_f64_vec(tensor.dtype(), &mut values.clone())?;
    let mut result = Tensor::from_storage(storage, tensor.shape.clone())?;
    attach_unary_grad(&mut result, tensor, op);
    Ok(result)
}

fn unary_op(tensor: &Tensor, op: GradOp, operation: impl Fn(f64) -> f64) -> Result<Tensor> {
    let mut values: Vec<f64> = tensor.as_f64_vec().iter().copied().map(operation).collect();
    let storage = storage_from_f64_vec(tensor.dtype(), &mut values)?;
    let mut result = Tensor::from_storage(storage, tensor.shape.clone())?;
    attach_unary_grad(&mut result, tensor, op);
    Ok(result)
}

impl Tensor {
    fn broadcast_values(&self, output_shape: &Shape) -> Result<Vec<f64>> {
        if self.shape.is_scalar() {
            let value = self.storage.scalar_f64(self.storage_offset).unwrap_or(0.0);
            return Ok(vec![value; output_shape.numel()]);
        }
        if self.shape.dims().len() > output_shape.rank() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "input rank exceeds broadcast rank",
            ));
        }
        let offset = output_shape.rank() - self.shape.rank();
        let mut values = vec![0.0; output_shape.numel()];
        let output_strides = Strides::contiguous(output_shape);
        for (linear_output, value) in values.iter_mut().enumerate().take(output_shape.numel()) {
            let mut remainder = linear_output;
            let mut input_linear = self.storage_offset;
            for axis in 0..output_shape.rank() {
                let coordinate = remainder / output_strides.values()[axis];
                remainder %= output_strides.values()[axis];
                if axis >= offset {
                    let input_axis = axis - offset;
                    let input_dimension = self.shape.dims()[input_axis];
                    let input_coordinate = if input_dimension == 1 { 0 } else { coordinate };
                    input_linear = input_linear
                        .checked_add(input_coordinate * self.strides.values()[input_axis])
                        .ok_or_else(|| {
                            Error::new(ErrorKind::InvalidIndex, "broadcast index overflow")
                        })?;
                }
            }
            *value = self.storage.scalar_f64(input_linear).unwrap_or(0.0);
        }
        Ok(values)
    }
}

fn broadcast_shape(left: &[usize], right: &[usize]) -> Result<Shape> {
    let rank = left.len().max(right.len());
    let mut dimensions = vec![1usize; rank];
    for (axis, dimension) in dimensions.iter_mut().enumerate().take(rank) {
        let left_index = axis as isize - (rank as isize - left.len() as isize);
        let right_index = axis as isize - (rank as isize - right.len() as isize);
        let left_dim = if left_index >= 0 {
            left[left_index as usize]
        } else {
            1
        };
        let right_dim = if right_index >= 0 {
            right[right_index as usize]
        } else {
            1
        };
        if left_dim != right_dim && left_dim != 1 && right_dim != 1 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                format!("dimensions {left_dim} and {right_dim} are not broadcast-compatible"),
            ));
        }
        *dimension = left_dim.max(right_dim);
    }
    Shape::new(dimensions)
}

/// Accepts an explicit shape or a single element count.
#[derive(Debug, Clone)]
pub enum ShapeLike {
    /// A shape that has already been resolved.
    Shape(Shape),
    /// Dimensions for shape resolution.
    Dimensions(Vec<usize>),
}

impl ShapeLike {
    fn resolve(self, element_count: usize) -> Result<Shape> {
        match self {
            Self::Shape(shape) => Ok(shape),
            Self::Dimensions(mut dimensions) => {
                let inferred = dimensions
                    .iter()
                    .position(|&dimension| dimension == usize::MAX);
                if let Some(axis) = inferred {
                    if dimensions
                        .iter()
                        .filter(|&&dimension| dimension == usize::MAX)
                        .count()
                        != 1
                    {
                        return Err(Error::new(
                            ErrorKind::InvalidShape,
                            "only one reshape dimension may be inferred",
                        ));
                    }
                    let known: usize = dimensions
                        .iter()
                        .filter(|&&dimension| dimension != usize::MAX)
                        .try_fold(1usize, |a, &b| a.checked_mul(b))
                        .ok_or_else(|| Error::new(ErrorKind::InvalidShape, "shape overflow"))?;
                    if known == 0 || element_count % known != 0 {
                        return Err(Error::new(
                            ErrorKind::InvalidShape,
                            "cannot infer reshape dimension",
                        ));
                    }
                    dimensions[axis] = element_count / known;
                }
                Shape::new(dimensions)
            }
        }
    }

    fn resolve_from_shape(self) -> Result<Shape> {
        match self {
            Self::Shape(shape) => Ok(shape),
            Self::Dimensions(dimensions) => Shape::new(dimensions),
        }
    }
}

impl From<Shape> for ShapeLike {
    fn from(value: Shape) -> Self {
        Self::Shape(value)
    }
}

impl From<&[usize]> for ShapeLike {
    fn from(value: &[usize]) -> Self {
        Self::Dimensions(value.to_vec())
    }
}

impl<const N: usize> From<[usize; N]> for ShapeLike {
    fn from(value: [usize; N]) -> Self {
        Self::Dimensions(value.to_vec())
    }
}

impl From<Vec<usize>> for ShapeLike {
    fn from(value: Vec<usize>) -> Self {
        Self::Dimensions(value)
    }
}

impl From<usize> for ShapeLike {
    fn from(value: usize) -> Self {
        Self::Dimensions(vec![value])
    }
}

/// Macro for constructing tensors from Rust arrays and vectors.
#[macro_export]
macro_rules! tensor {
    ([$($value:expr),+ $(,)?]) => {{
        let values: Vec<f32> = vec![$($value as f32),+];
        $crate::Tensor::from_slice_f32(&values, [values.len()])
    }};
    ($($value:expr),+ $(,)?) => {{
        let values: Vec<f32> = vec![$($value as f32),+];
        $crate::Tensor::from_slice_f32(&values, [values.len()])
    }};
}

/// Numerically checks a scalar-valued tensor function against autograd.
///
/// The function is evaluated using central finite differences for every input
/// element and compared to its analytic gradient. This is intended for small,
/// floating-point test inputs.
pub fn gradcheck<F>(
    function: F,
    input: &Tensor,
    epsilon: f64,
    absolute_tolerance: f64,
    relative_tolerance: f64,
) -> Result<bool>
where
    F: Fn(&Tensor) -> Result<Tensor>,
{
    if !input.dtype().is_float()
        || !epsilon.is_finite()
        || epsilon <= 0.0
        || !absolute_tolerance.is_finite()
        || absolute_tolerance < 0.0
        || !relative_tolerance.is_finite()
        || relative_tolerance < 0.0
    {
        return Err(Error::new(
            ErrorKind::InvalidShape,
            "gradcheck requires floating input and finite, non-negative tolerances",
        ));
    }
    let differentiable_input = input.clone().requires_grad_(true)?;
    let output = function(&differentiable_input)?;
    if output.numel() != 1 {
        return Err(Error::new(
            ErrorKind::InvalidShape,
            "gradcheck currently requires a scalar-valued function",
        ));
    }
    output.backward()?;
    let Some(analytic) = differentiable_input.grad() else {
        return Ok(false);
    };
    let base = input.as_f64_vec();
    let analytic_values = analytic.as_f64_vec();
    for (index, &analytic_value) in analytic_values.iter().enumerate() {
        let mut plus = base.clone();
        let mut minus = base.clone();
        plus[index] += epsilon;
        minus[index] -= epsilon;
        let plus_tensor = Tensor::from_f64_for_autograd(input.dtype(), &plus, input.shape.clone())?;
        let minus_tensor =
            Tensor::from_f64_for_autograd(input.dtype(), &minus, input.shape.clone())?;
        let plus_output = function(&plus_tensor)?;
        let minus_output = function(&minus_tensor)?;
        if plus_output.numel() != 1 || minus_output.numel() != 1 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "gradcheck function changed its output size",
            ));
        }
        let numerical =
            (plus_output.as_f64_vec()[0] - minus_output.as_f64_vec()[0]) / (2.0 * epsilon);
        let tolerance =
            absolute_tolerance + relative_tolerance * numerical.abs().max(analytic_value.abs());
        if (numerical - analytic_value).abs() > tolerance {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Returns the implementation status of the tensor crate.
#[must_use]
pub fn status() -> rustorch_core::Status {
    rustorch_core::Status::Experimental
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructs_and_reads_tensor() {
        let tensor = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        assert_eq!(tensor.shape().dims(), &[2, 2]);
        assert_eq!(tensor.dtype(), DType::Float32);
        assert_eq!(tensor.get(&[1, 0]).unwrap(), 3.0);
        assert_eq!(tensor.numel(), 4);
    }

    #[test]
    fn device_transfer_is_explicit_and_cpu_is_supported() {
        let tensor = Tensor::from_slice_f32(&[1.0, 2.0], [2]).unwrap();
        assert_eq!(tensor.to_device(Device::Cpu).unwrap().device(), Device::Cpu);
        assert!(tensor.to_device(Device::Cuda(0)).is_err());
        assert!(tensor.to_device(Device::Mps(0)).is_err());
    }

    #[test]
    fn coo_tensor_coalesces_and_matches_dense() {
        let mut sparse = CooTensor::new(
            [2, 3],
            &[vec![0, 0, 1], vec![0, 0, 2]],
            &[1.0, 2.0, 3.0],
            DType::Float64,
        )
        .unwrap();
        sparse.coalesce().unwrap();
        assert_eq!(sparse.nnz(), 2);
        let dense = sparse.to_dense().unwrap();
        assert_eq!(dense.as_f64_vec(), vec![3.0, 0.0, 0.0, 0.0, 0.0, 3.0]);
    }

    #[test]
    fn csr_csc_round_trip_and_dense_matmul() {
        let coo = CooTensor::new(
            [3, 4],
            &[vec![0, 0, 2, 1], vec![3, 1, 0, 2]],
            &[4.0, 2.0, 5.0, 7.0],
            DType::Float64,
        )
        .unwrap();
        let expected_dense = vec![0.0, 2.0, 0.0, 4.0, 0.0, 0.0, 7.0, 0.0, 5.0, 0.0, 0.0, 0.0];
        let csr = coo.to_csr().unwrap();
        let csc = coo.to_csc().unwrap();

        assert_eq!(csr.row_pointers(), &[0, 2, 3, 4]);
        assert_eq!(csr.column_indices(), &[1, 3, 2, 0]);
        assert_eq!(csr.to_dense().unwrap().as_f64_vec(), expected_dense);
        assert_eq!(csc.column_pointers(), &[0, 1, 2, 3, 4]);
        assert_eq!(csc.row_indices(), &[2, 0, 1, 0]);
        assert_eq!(
            csc.to_coo().unwrap().to_dense().unwrap().as_f64_vec(),
            expected_dense
        );

        let rhs = Tensor::from_slice_f64(&[1.0, 2.0, 3.0, 4.0], [4, 1]).unwrap();
        assert_eq!(
            csr.matmul(&rhs).unwrap().as_f64_vec(),
            vec![20.0, 21.0, 5.0]
        );
        assert_eq!(
            csc.matmul(&rhs).unwrap().as_f64_vec(),
            vec![20.0, 21.0, 5.0]
        );
        let differentiable_values = Tensor::from_slice_f64(&[2.0, 4.0, 7.0, 5.0], [4])
            .unwrap()
            .requires_grad_(true)
            .unwrap();
        let differentiable_rhs = rhs.clone().requires_grad_(true).unwrap();
        let output = csr
            .matmul_with_values(&differentiable_values, &differentiable_rhs)
            .unwrap();
        output
            .sum_dim(0, false)
            .unwrap()
            .sum_dim(0, false)
            .unwrap()
            .backward()
            .unwrap();
        assert_eq!(
            differentiable_values.grad().unwrap().as_f64_vec(),
            vec![2.0, 4.0, 3.0, 1.0]
        );
        assert_eq!(
            differentiable_rhs.grad().unwrap().as_f64_vec(),
            vec![5.0, 2.0, 7.0, 4.0]
        );

        let other = CooTensor::new(
            [3, 4],
            &[vec![0, 0, 2], vec![3, 2, 0]],
            &[1.0, 2.0, 3.0],
            DType::Float64,
        )
        .unwrap()
        .to_csr()
        .unwrap();
        let added = csr.add(&other).unwrap();
        let multiplied = csr.mul(&other).unwrap();
        assert_eq!(
            added.to_dense().unwrap().as_f64_vec(),
            vec![0.0, 2.0, 2.0, 5.0, 0.0, 0.0, 7.0, 0.0, 8.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            multiplied.to_dense().unwrap().as_f64_vec(),
            vec![0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 15.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(csr.sum(), 18.0);
        assert_eq!(
            csr.sum_dim(0).unwrap().as_f64_vec(),
            vec![5.0, 2.0, 7.0, 4.0]
        );
        assert_eq!(csr.sum_dim(1).unwrap().as_f64_vec(), vec![6.0, 7.0, 5.0]);
        assert_eq!(
            csr.transpose().unwrap().to_dense().unwrap().as_f64_vec(),
            vec![0.0, 0.0, 5.0, 2.0, 0.0, 0.0, 0.0, 7.0, 0.0, 4.0, 0.0, 0.0]
        );
        assert_eq!(
            csr.add_dense(&Tensor::from_slice_f64(&[1.0; 12], [3, 4]).unwrap())
                .unwrap()
                .as_f64_vec(),
            vec![1.0, 3.0, 1.0, 5.0, 1.0, 1.0, 8.0, 1.0, 6.0, 1.0, 1.0, 1.0]
        );
    }

    #[test]
    fn compressed_sparse_rejects_malformed_and_oversized_pointers() {
        assert!(
            CsrTensor::new([2, 2], vec![0, 2, 1], vec![0], vec![1.0], DType::Float64,).is_err()
        );
        assert!(CsrTensor::new([usize::MAX, 2], vec![], vec![], vec![], DType::Float64,).is_err());
        assert!(CsrTensor::new([1_000_001, 0], vec![], vec![], vec![], DType::Float64,).is_err());
        assert!(
            CscTensor::new([2, 2], vec![0, 1, 1], vec![2], vec![1.0], DType::Float64,).is_err()
        );
        assert!(CsrTensor::new(
            [1, 2],
            vec![0, 2],
            vec![1, 0],
            vec![1.0, 2.0],
            DType::Float64,
        )
        .is_err());
    }

    #[test]
    fn quantized_tensor_round_trips_per_tensor() {
        let tensor = Tensor::from_slice_f32(&[-1.0, 0.0, 1.0], [3]).unwrap();
        let metadata = rustorch_core::QuantizedMetadata::per_tensor(
            rustorch_core::QuantizationScheme::PerTensorAffine,
            0.5,
            128,
            DType::UInt8,
            DType::Float32,
        )
        .unwrap();
        let quantized = tensor.quantize(metadata).unwrap();
        let dequantized = quantized.dequantize().unwrap();
        assert_eq!(dequantized.dtype(), DType::Float32);
        assert_eq!(dequantized.as_f64_vec(), vec![-1.0, 0.0, 1.0]);
    }

    #[test]
    fn quantized_tensor_round_trips_per_channel() {
        let tensor = Tensor::from_slice_f64(&[-1.0, 0.0, 1.1, 2.0, -2.0, 5.0], [2, 3]).unwrap();
        let metadata = rustorch_core::QuantizedMetadata::per_channel(
            rustorch_core::QuantizationScheme::PerChannelSymmetric,
            vec![0.5, 1.0, 2.0],
            vec![0, 0, 0],
            1,
            DType::Int8,
            DType::Float64,
        )
        .unwrap();
        let quantized = tensor.quantize(metadata.clone()).unwrap();
        assert_eq!(quantized.int_values(), vec![-2, 0, 1, 4, -2, 3]);
        assert_eq!(
            quantized.dequantize().unwrap().as_f64_vec(),
            vec![-1.0, 0.0, 2.0, 2.0, -2.0, 6.0]
        );
        assert_eq!(
            tensor.fake_quantize(metadata).unwrap().as_f64_vec(),
            vec![-1.0, 0.0, 2.0, 2.0, -2.0, 6.0]
        );
    }

    #[test]
    fn reshape_transpose_and_slice() {
        let tensor = Tensor::from_slice_i64(&[1, 2, 3, 4, 5, 6], [2, 3]).unwrap();
        let reshaped = tensor.reshape([3, 2]).unwrap();
        assert_eq!(reshaped.shape().dims(), &[3, 2]);
        let transposed = tensor.transpose(0, 1).unwrap();
        assert_eq!(transposed.shape().dims(), &[3, 2]);
        assert_eq!(transposed.get(&[1, 0]).unwrap(), 2.0);
        let narrow = tensor.narrow(1, 1, 2).unwrap();
        assert_eq!(narrow.shape().dims(), &[2, 2]);
    }

    #[test]
    fn copy_on_write_clones_are_independent() {
        let mut original = Tensor::from_slice_f32(&[1.0, 2.0], [2]).unwrap();
        let mut clone = original.clone();
        clone.fill(9.0).unwrap();
        assert_eq!(original.get(&[0]).unwrap(), 1.0);
        assert_eq!(clone.get(&[0]).unwrap(), 9.0);
        original.fill(7.0).unwrap();
        assert_eq!(clone.get(&[0]).unwrap(), 9.0);
    }

    #[test]
    fn basic_broadcasting_and_reductions() {
        let left = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        let right = Tensor::from_slice_f32(&[10.0, 20.0], [2]).unwrap();
        let result = left.add(&right).unwrap();
        assert_eq!(result.shape().dims(), &[2, 2]);
        assert_eq!(result.as_f64_vec(), vec![11.0, 22.0, 13.0, 24.0]);
        assert_eq!(left.sum().unwrap(), 10.0);
        assert_eq!(left.mean().unwrap(), 2.5);
    }

    #[test]
    fn gather_and_scatter_match_rank_two_shapes() {
        let source = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        let gathered = source.gather(1, &[1, 0, 1, 0], &[2, 2]).unwrap();
        assert_eq!(gathered.as_f64_vec(), vec![2.0, 1.0, 4.0, 3.0]);

        let zeros = Tensor::zeros([2, 2], TensorOptions::with_dtype(DType::Float32)).unwrap();
        let scatter_source = Tensor::from_slice_f32(&[5.0, 6.0, 7.0, 8.0], [2, 2]).unwrap();
        let scattered = zeros
            .scatter(1, &[1, 0, 1, 0], &[2, 2], &scatter_source)
            .unwrap();
        assert_eq!(scattered.as_f64_vec(), vec![6.0, 5.0, 8.0, 7.0]);
    }

    #[test]
    fn cast_and_empty_shapes() {
        let tensor = Tensor::from_slice_i32(&[1, 2, 3], [3]).unwrap();
        let cast = tensor.to(DType::Float64).unwrap();
        assert_eq!(cast.dtype(), DType::Float64);
        assert_eq!(cast.as_f64_vec(), vec![1.0, 2.0, 3.0]);

        let empty = Tensor::zeros([0, 3], TensorOptions::with_dtype(DType::Float32)).unwrap();
        assert_eq!(empty.shape().dims(), &[0, 3]);
        assert!(empty.shape().is_empty());
        assert_eq!(empty.numel(), 0);
    }

    #[test]
    fn arange_argmin_argmax_and_split() {
        let tensor = Tensor::arange(0.0, 5.0, 1.0, DType::Float32).unwrap();
        assert_eq!(tensor.as_f64_vec(), vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        assert_eq!(tensor.argmin().unwrap(), 0);
        assert_eq!(tensor.argmax().unwrap(), 4);

        let matrix = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();
        let parts = matrix.split(&[1, 2], 1).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].shape().dims(), &[2, 1]);
        assert_eq!(parts[1].shape().dims(), &[2, 2]);
        let chunks = matrix.chunk(1, 0).unwrap();
        assert_eq!(chunks.len(), 2);
    }

    #[test]
    fn view_mutation_uses_copy_on_write() {
        let source = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        let mut view = source.narrow(0, 0, 1).unwrap();
        view.fill(9.0).unwrap();
        assert_eq!(source.get(&[0, 0]).unwrap(), 1.0);
        assert_eq!(source.get(&[1, 1]).unwrap(), 4.0);

        let mut independent = source.clone();
        independent.fill(7.0).unwrap();
        assert_eq!(source.get(&[0, 0]).unwrap(), 1.0);
    }

    #[test]
    fn macro_and_squeeze_unsqueeze() {
        let tensor = tensor![1.0, 2.0, 3.0].unwrap();
        assert_eq!(tensor.shape().dims(), &[3]);
        let reshaped = tensor.reshape([1, 3]).unwrap();
        let squeezed = reshaped.squeeze().unwrap();
        assert_eq!(squeezed.shape().dims(), &[3]);
        let unsqueezed = squeezed.unsqueeze(1).unwrap();
        assert_eq!(unsqueezed.shape().dims(), &[3, 1]);
    }

    #[test]
    fn cat_stack_where_and_reductions() {
        let left = Tensor::from_slice_f32(&[1.0, 2.0], [2]).unwrap();
        let right = Tensor::from_slice_f32(&[3.0, 4.0], [2]).unwrap();
        let concatenated = Tensor::cat(&[left.clone(), right.clone()], 0).unwrap();
        assert_eq!(concatenated.as_f64_vec(), vec![1.0, 2.0, 3.0, 4.0]);
        let stacked = Tensor::stack(&[left.clone(), right.clone()], 0).unwrap();
        assert_eq!(stacked.shape().dims(), &[2, 2]);

        let condition = Tensor::from_slice_bool(&[true, false, true, false], [2, 2]).unwrap();
        let x = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        let y = Tensor::from_slice_f32(&[10.0, 20.0, 30.0, 40.0], [2, 2]).unwrap();
        let selected = Tensor::r#where(&condition, &x, &y).unwrap();
        assert_eq!(selected.as_f64_vec(), vec![1.0, 20.0, 3.0, 40.0]);

        let matrix = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        let sums = matrix.sum_dim(1, false).unwrap();
        assert_eq!(sums.as_f64_vec(), vec![3.0, 7.0]);
        let means = matrix.mean_dim(1, false).unwrap();
        assert_eq!(means.as_f64_vec(), vec![1.5, 3.5]);
    }

    #[test]
    fn matmul_trace_and_unary_operations() {
        let left = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        let right = Tensor::from_slice_f32(&[5.0, 6.0, 7.0, 8.0], [2, 2]).unwrap();
        let result = left.matmul(&right).unwrap();
        assert_eq!(result.as_f64_vec(), vec![19.0, 22.0, 43.0, 50.0]);
        assert_eq!(left.trace().unwrap().as_f64_vec(), vec![5.0]);

        let vector_a = Tensor::from_slice_f32(&[1.0, 2.0, 3.0], [3]).unwrap();
        let vector_b = Tensor::from_slice_f32(&[4.0, 5.0, 6.0], [3]).unwrap();
        assert_eq!(vector_a.dot(&vector_b).unwrap().as_f64_vec(), vec![32.0]);
        assert_eq!(vector_a.outer(&vector_b).unwrap().shape().dims(), &[3, 3]);

        assert_eq!(
            left.neg().unwrap().as_f64_vec(),
            vec![-1.0, -2.0, -3.0, -4.0]
        );
    }

    #[test]
    fn batched_matmul_and_backward() {
        let mut left =
            Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [2, 2, 2]).unwrap();
        let right =
            Tensor::from_slice_f32(&[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0], [2, 2, 2]).unwrap();
        left = left.requires_grad_(true).unwrap();
        let result = left.bmm(&right).unwrap();
        assert_eq!(
            result.as_f64_vec(),
            vec![1.0, 2.0, 3.0, 4.0, 10.0, 12.0, 14.0, 16.0]
        );
        result.sum_tensor().unwrap().backward().unwrap();
        assert!(left.grad().is_some());
        assert_eq!(left.grad().unwrap().shape().dims(), &[2, 2, 2]);
    }

    #[test]
    fn arithmetic_backward_accumulates_leaf_gradients() {
        let mut x = Tensor::from_slice_f32(&[2.0, 3.0], [2]).unwrap();
        x = x.requires_grad_(true).unwrap();
        let y = x.mul(&x).unwrap();
        y.sum_tensor().unwrap().backward().unwrap();
        assert_eq!(x.grad().unwrap().as_f64_vec(), vec![4.0, 6.0]);
    }

    #[test]
    fn repeated_backward_and_higher_order_graphs() {
        let x = Tensor::from_slice_f64(&[2.0], [1])
            .unwrap()
            .requires_grad_(true)
            .unwrap();
        let output = x.mul(&x).unwrap().sum_tensor().unwrap();
        output.backward().unwrap();
        output
            .backward_with_options(&Tensor::scalar(1.0).unwrap(), false, false)
            .unwrap();
        assert_eq!(x.grad().unwrap().as_f64_vec(), vec![8.0]);

        let mut cubic_input = Tensor::scalar(3.0).unwrap().requires_grad_(true).unwrap();
        let cubic = cubic_input.pow(3.0).unwrap();
        let seed = Tensor::scalar(1.0).unwrap();
        cubic.backward_with_options(&seed, false, true).unwrap();
        let first = cubic_input.grad().unwrap();
        assert!(first.requires_grad());
        assert_eq!(first.as_f64_vec(), vec![27.0]);

        cubic_input.zero_grad();
        first.backward_with_options(&seed, false, true).unwrap();
        let second = cubic_input.grad().unwrap();
        assert!(second.requires_grad());
        assert_eq!(second.as_f64_vec(), vec![18.0]);

        cubic_input.zero_grad();
        second.backward().unwrap();
        assert_eq!(cubic_input.grad().unwrap().as_f64_vec(), vec![6.0]);

        let nonsmooth = x.floor().unwrap().sum_tensor().unwrap();
        let error = nonsmooth
            .backward_with_options(&Tensor::scalar(1.0).unwrap(), true, true)
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::UnsupportedOperator);
    }

    #[test]
    fn cat_where_transpose_and_index_select_backward() {
        let a = Tensor::from_slice_f64(&[1.0, 2.0], [2])
            .unwrap()
            .requires_grad_(true)
            .unwrap();
        let b = Tensor::from_slice_f64(&[3.0], [1])
            .unwrap()
            .requires_grad_(true)
            .unwrap();
        Tensor::cat(&[a.clone(), b.clone()], 0)
            .unwrap()
            .sum_tensor()
            .unwrap()
            .backward()
            .unwrap();
        assert_eq!(a.grad().unwrap().as_f64_vec(), vec![1.0, 1.0]);
        assert_eq!(b.grad().unwrap().as_f64_vec(), vec![1.0]);

        let condition = Tensor::from_slice_bool(&[true, false], [2]).unwrap();
        let selected = Tensor::r#where(&condition, &a, &a).unwrap();
        selected.sum_tensor().unwrap().backward().unwrap();
        assert_eq!(a.grad().unwrap().as_f64_vec(), vec![2.0, 2.0]);

        let matrix = Tensor::from_slice_f64(&[1.0, 2.0, 3.0, 4.0], [2, 2])
            .unwrap()
            .requires_grad_(true)
            .unwrap();
        matrix
            .transpose(0, 1)
            .unwrap()
            .sum_tensor()
            .unwrap()
            .backward()
            .unwrap();
        assert_eq!(matrix.grad().unwrap().as_f64_vec(), vec![1.0; 4]);

        let vector = Tensor::from_slice_f64(&[5.0, 6.0, 7.0], [3])
            .unwrap()
            .requires_grad_(true)
            .unwrap();
        vector
            .index_select(0, &[1, 1, 0])
            .unwrap()
            .sum_tensor()
            .unwrap()
            .backward()
            .unwrap();
        assert_eq!(vector.grad().unwrap().as_f64_vec(), vec![1.0, 2.0, 0.0]);

        let source = Tensor::from_slice_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
            .unwrap()
            .requires_grad_(true)
            .unwrap();
        source
            .gather(1, &[2, 0, 1, 1], &[2, 2])
            .unwrap()
            .sum_tensor()
            .unwrap()
            .backward()
            .unwrap();
        assert_eq!(
            source.grad().unwrap().as_f64_vec(),
            vec![1.0, 0.0, 1.0, 0.0, 2.0, 0.0]
        );

        let sliced = Tensor::from_slice_f64(&[1.0, 2.0, 3.0, 4.0], [4])
            .unwrap()
            .requires_grad_(true)
            .unwrap();
        sliced
            .slice(0, 0, 4, 2)
            .unwrap()
            .sum_tensor()
            .unwrap()
            .backward()
            .unwrap();
        assert_eq!(
            sliced.grad().unwrap().as_f64_vec(),
            vec![1.0, 0.0, 1.0, 0.0]
        );
    }

    #[test]
    fn hooks_transform_gradients_and_saved_mutations_are_rejected() {
        let x = Tensor::from_slice_f64(&[2.0], [1])
            .unwrap()
            .requires_grad_(true)
            .unwrap();
        x.register_hook(|gradient| gradient.mul_scalar(2.0))
            .unwrap();
        x.mul(&x).unwrap().sum_tensor().unwrap().backward().unwrap();
        assert_eq!(x.grad().unwrap().as_f64_vec(), vec![8.0]);

        let mut mutated = Tensor::from_slice_f64(&[3.0], [1])
            .unwrap()
            .requires_grad_(true)
            .unwrap();
        let output = mutated.mul(&mutated).unwrap().sum_tensor().unwrap();
        mutated.fill(4.0).unwrap();
        let error = output.backward().unwrap_err();
        assert_eq!(error.kind(), ErrorKind::AutogradViolation);

        let mut additive = Tensor::from_slice_f64(&[1.0], [1])
            .unwrap()
            .requires_grad_(true)
            .unwrap();
        let output = additive.add(&additive).unwrap().sum_tensor().unwrap();
        additive.fill(5.0).unwrap();
        output.backward().unwrap();
        assert_eq!(additive.grad().unwrap().as_f64_vec(), vec![2.0]);
    }

    #[test]
    fn gradcheck_compares_analytic_and_finite_difference_gradients() {
        let input = Tensor::from_slice_f64(&[0.5, 1.5], [2]).unwrap();
        assert!(gradcheck(
            |value| value.mul(value)?.sum_tensor(),
            &input,
            1e-6,
            1e-5,
            1e-4,
        )
        .unwrap());
    }

    #[test]
    fn mse_and_matmul_backward() {
        let mut weight = Tensor::from_slice_f32(&[1.0, 2.0], [2, 1]).unwrap();
        weight = weight.requires_grad_(true).unwrap();
        let input = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        let target = Tensor::from_slice_f32(&[0.0, 3.0], [2, 1]).unwrap();
        let prediction = input.matmul(&weight).unwrap();
        let mse = prediction
            .sub(&target)
            .unwrap()
            .pow(2.0)
            .unwrap()
            .sum_tensor()
            .unwrap();
        mse.mul_scalar(1.0 / prediction.numel() as f64)
            .unwrap()
            .backward()
            .unwrap();
        assert!(weight.grad().is_some());
    }

    #[test]
    fn no_grad_detach_and_reshape_backward() {
        let mut x = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        x = x.requires_grad_(true).unwrap();
        let detached = x.detach();
        assert!(!detached.requires_grad());

        let result = {
            let _guard = no_grad();
            x.mul(&x).unwrap()
        };
        assert!(!result.requires_grad());

        let mut reshape_input = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        reshape_input = reshape_input.requires_grad_(true).unwrap();
        let reshaped = reshape_input.reshape([4]).unwrap();
        reshaped.sum_tensor().unwrap().backward().unwrap();
        assert_eq!(
            reshape_input.grad().unwrap().as_f64_vec(),
            vec![1.0, 1.0, 1.0, 1.0]
        );
    }

    #[test]
    fn stable_softmax_and_rng() {
        let values = Tensor::from_slice_f32(&[1000.0, 1001.0, 1002.0], [3]).unwrap();
        let softmax = values.softmax(0).unwrap();
        let sum = softmax.sum().unwrap();
        assert!((sum - 1.0).abs() < 1e-5);

        let mut generator = CPUGenerator::new(1234);
        let state_before = generator.state();
        let mut uniform = Tensor::zeros([100], TensorOptions::with_dtype(DType::Float64)).unwrap();
        generator.uniform(&mut uniform, -1.0, 1.0).unwrap();
        assert_ne!(generator.state(), state_before);
        assert!(uniform
            .as_f64_vec()
            .iter()
            .all(|&value| (-1.0..1.0).contains(&value)));

        let state = generator.state();
        let mut restored = Tensor::zeros([16], TensorOptions::with_dtype(DType::Float64)).unwrap();
        generator.normal(&mut restored, 0.0, 1.0).unwrap();
        let restored_values = restored.as_f64_vec();
        generator.set_state(state);
        let mut replay = Tensor::zeros([16], TensorOptions::with_dtype(DType::Float64)).unwrap();
        generator.normal(&mut replay, 0.0, 1.0).unwrap();
        assert_eq!(restored_values, replay.as_f64_vec());
    }

    #[test]
    fn logsumexp_index_topk_and_cumsum() {
        let matrix = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        let result = matrix.logsumexp(1, false).unwrap();
        assert_eq!(result.shape().dims(), &[2]);
        assert!(result.as_f64_vec()[0] > 2.0);

        let selected = matrix.index_select(1, &[1, 0]).unwrap();
        assert_eq!(selected.as_f64_vec(), vec![2.0, 1.0, 4.0, 3.0]);
        let cumsum = matrix.cumsum(1).unwrap();
        assert_eq!(cumsum.as_f64_vec(), vec![1.0, 3.0, 3.0, 7.0]);
        let cumprod = matrix.cumprod(1).unwrap();
        assert_eq!(cumprod.as_f64_vec(), vec![1.0, 2.0, 3.0, 12.0]);
        let boundaries = Tensor::from_slice_f32(&[1.0, 3.0, 5.0], [3]).unwrap();
        let probes = Tensor::from_slice_f32(&[0.0, 3.0, 6.0], [3]).unwrap();
        assert_eq!(
            boundaries
                .searchsorted(&probes, false)
                .unwrap()
                .as_f64_vec(),
            vec![0.0, 1.0, 3.0]
        );

        let (values, indices) = matrix.topk(1, 1, true).unwrap();
        assert_eq!(values.as_f64_vec(), vec![2.0, 4.0]);
        assert_eq!(indices.as_f64_vec(), vec![1.0, 1.0]);
    }
}
