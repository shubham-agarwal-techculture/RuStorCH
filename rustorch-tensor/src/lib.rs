//! Dense CPU tensors, shape metadata, views, and basic operators.

#![forbid(unsafe_code)]
#![allow(clippy::pedantic)]

use rustorch_core::{
    DType, Device, Error, ErrorKind, Layout, Result, Scalar, Shape, Strides, TensorOptions,
};
use std::fmt;
use std::sync::Arc;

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

/// A dense CPU tensor with PyTorch-style shape, strides, and storage offset.
#[derive(Debug)]
pub struct Tensor {
    storage: Arc<Storage>,
    shape: Shape,
    strides: Strides,
    storage_offset: usize,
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
        Ok(Self {
            storage: Arc::new(storage),
            shape,
            strides,
            storage_offset: 0,
        })
    }

    fn view(
        storage: Arc<Storage>,
        shape: Shape,
        strides: Strides,
        storage_offset: usize,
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
        Ok(())
    }

    /// Mutates a tensor in place by setting all elements.
    pub fn fill_(self, scalar: impl Into<Scalar>) -> Result<Self> {
        let mut result = self;
        result.fill(scalar)?;
        Ok(result)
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
            Self::view(
                Arc::clone(&self.storage),
                shape,
                strides,
                self.storage_offset,
            )
        } else {
            let contiguous = self.contiguous()?;
            let strides = Strides::contiguous(&shape);
            Self::view(
                Arc::clone(&contiguous.storage),
                shape,
                strides,
                contiguous.storage_offset,
            )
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
        Self::view(
            Arc::clone(&self.storage),
            shape,
            strides,
            self.storage_offset,
        )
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
        self.permute(&dims)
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
        )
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
        Self::view(Arc::clone(&self.storage), shape, strides, offset)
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

    /// Sums all elements.
    pub fn sum(&self) -> Result<f64> {
        if self.numel() == 0 {
            return Ok(0.0);
        }
        Ok(self.as_f64_vec().iter().copied().sum())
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
        binary_op(self, rhs, |left, right| left + right)
    }

    /// Subtracts another tensor with broadcasted shapes.
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        binary_op(self, rhs, |left, right| left - right)
    }

    /// Multiplies another tensor with broadcasted shapes.
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        binary_op(self, rhs, |left, right| left * right)
    }

    /// Divides another tensor with broadcasted shapes.
    pub fn div(&self, rhs: &Self) -> Result<Self> {
        binary_op(self, rhs, |left, right| left / right)
    }

    /// Adds a scalar.
    pub fn add_scalar(&self, scalar: impl Into<Scalar>) -> Result<Self> {
        scalar_op(self, scalar.into(), |left, right| left + right)
    }

    /// Returns element-wise equality as a boolean tensor.
    pub fn eq(&self, rhs: &Self) -> Result<Self> {
        binary_bool_op(self, rhs, |left, right| left == right)
    }
}

impl Clone for Tensor {
    fn clone(&self) -> Self {
        Self {
            storage: Arc::clone(&self.storage),
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            storage_offset: self.storage_offset,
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

fn binary_op(left: &Tensor, right: &Tensor, operation: impl Fn(f64, f64) -> f64) -> Result<Tensor> {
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
    Tensor::from_storage(storage, shape)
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
    operation: impl Fn(f64, f64) -> f64,
) -> Result<Tensor> {
    let scalar = scalar_to_f64(scalar);
    let values: Vec<f64> = tensor
        .as_f64_vec()
        .iter()
        .map(|&value| operation(value, scalar))
        .collect();
    let storage = storage_from_f64_vec(tensor.dtype(), &mut values.clone())?;
    Tensor::from_storage(storage, tensor.shape.clone())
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
}
