//! Safe tensor, state-dict, and checkpoint serialization.
#![forbid(unsafe_code)]
#![allow(clippy::pedantic)]

use rustorch_core::{DType, Error, ErrorKind, Result, Shape, Status, TensorOptions};
use rustorch_tensor::{CscTensor, CsrTensor, Tensor};
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::path::Path;

const TENSOR_MAGIC: &[u8; 8] = b"RUSTOR5\0";
const CHECKPOINT_MAGIC: &[u8; 8] = b"RCHK5\0\0\0";
const SPARSE_MAGIC: &[u8; 8] = b"RSPRS1\0\0";
const FORMAT_MAJOR: u16 = 1;
const FORMAT_MINOR: u16 = 0;
const MAX_ENTRIES: usize = 4096;
const MAX_TENSOR_ELEMENTS: usize = 100_000_000;
const MAX_FORMAT_BYTES: usize = 512 * 1024 * 1024;
const MAX_SPARSE_ENTRIES: usize = 1_000_000;
const MAX_SPARSE_MAJOR_SIZE: usize = 1_000_000;

/// A compressed sparse matrix restored from the sparse serialization format.
#[derive(Debug, Clone)]
pub enum SparseTensor {
    /// Compressed sparse row format.
    Csr(CsrTensor),
    /// Compressed sparse column format.
    Csc(CscTensor),
}

/// Serialization format status.
#[must_use]
pub fn status() -> Status {
    Status::Experimental
}

fn push_u16(output: &mut Vec<u8>, value: u16) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(output: &mut Vec<u8>, value: u32) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(output: &mut Vec<u8>, value: u64) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn take_u16(input: &[u8], offset: &mut usize) -> Result<u16> {
    let end = offset
        .checked_add(2)
        .ok_or_else(|| malformed("offset overflow"))?;
    let bytes: [u8; 2] = input
        .get(*offset..end)
        .ok_or_else(|| malformed("missing u16"))?
        .try_into()
        .map_err(|_| malformed("missing u16"))?;
    *offset += 2;
    Ok(u16::from_le_bytes(bytes))
}

fn take_u32(input: &[u8], offset: &mut usize) -> Result<u32> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| malformed("offset overflow"))?;
    let bytes: [u8; 4] = input
        .get(*offset..end)
        .ok_or_else(|| malformed("missing u32"))?
        .try_into()
        .map_err(|_| malformed("missing u32"))?;
    *offset += 4;
    Ok(u32::from_le_bytes(bytes))
}

fn take_u64(input: &[u8], offset: &mut usize) -> Result<u64> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| malformed("offset overflow"))?;
    let bytes: [u8; 8] = input
        .get(*offset..end)
        .ok_or_else(|| malformed("missing u64"))?
        .try_into()
        .map_err(|_| malformed("missing u64"))?;
    *offset += 8;
    Ok(u64::from_le_bytes(bytes))
}

fn take_bytes<'a>(input: &'a [u8], offset: &mut usize, length: usize) -> Result<&'a [u8]> {
    let end = offset
        .checked_add(length)
        .ok_or_else(|| malformed("offset overflow"))?;
    let bytes = input
        .get(*offset..end)
        .ok_or_else(|| malformed("truncated format data"))?;
    *offset = end;
    Ok(bytes)
}

fn checked_usize(value: u64, message: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| malformed(message))
}

fn checked_contiguous_strides(shape: &Shape) -> Result<Vec<usize>> {
    let mut strides = vec![0; shape.dims().len()];
    let mut stride = 1usize;
    for (index, &dimension) in shape.dims().iter().enumerate().rev() {
        strides[index] = stride;
        stride = stride
            .checked_mul(dimension)
            .filter(|value| *value <= MAX_TENSOR_ELEMENTS)
            .ok_or_else(|| malformed("tensor strides exceed element limit"))?;
    }
    Ok(strides)
}

fn read_limited(path: impl AsRef<Path>) -> Result<Vec<u8>> {
    let file =
        fs::File::open(path).map_err(|error| Error::new(ErrorKind::Io, error.to_string()))?;
    let mut input = Vec::new();
    file.take(MAX_FORMAT_BYTES as u64 + 1)
        .read_to_end(&mut input)
        .map_err(|error| Error::new(ErrorKind::Io, error.to_string()))?;
    if input.len() > MAX_FORMAT_BYTES {
        return Err(malformed("format exceeds size limit"));
    }
    Ok(input)
}

fn malformed(message: &str) -> Error {
    Error::new(ErrorKind::Serialization, message)
}

fn dtype_id(dtype: DType) -> u32 {
    match dtype {
        DType::Bool => 1,
        DType::Int8 => 2,
        DType::UInt8 => 3,
        DType::Int16 => 4,
        DType::UInt16 => 5,
        DType::Int32 => 6,
        DType::UInt32 => 7,
        DType::Int64 => 8,
        DType::UInt64 => 9,
        DType::Float16 => 10,
        DType::BFloat16 => 11,
        DType::Float32 => 12,
        DType::Float64 => 13,
    }
}

fn dtype_from_id(value: u32) -> Result<DType> {
    match value {
        1 => Ok(DType::Bool),
        2 => Ok(DType::Int8),
        3 => Ok(DType::UInt8),
        4 => Ok(DType::Int16),
        5 => Ok(DType::UInt16),
        6 => Ok(DType::Int32),
        7 => Ok(DType::UInt32),
        8 => Ok(DType::Int64),
        9 => Ok(DType::UInt64),
        10 => Ok(DType::Float16),
        11 => Ok(DType::BFloat16),
        12 => Ok(DType::Float32),
        13 => Ok(DType::Float64),
        _ => Err(malformed("unknown tensor dtype")),
    }
}

fn crc32(input: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for byte in input {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = if crc & 1 == 1 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn encode_tensor(name: &str, tensor: &Tensor) -> Result<Vec<u8>> {
    if tensor.storage_offset() != 0 {
        return Err(malformed(
            "serialized tensors must have zero storage offset",
        ));
    }
    if !tensor.is_contiguous() {
        return Err(malformed("serialized tensors must be contiguous"));
    }
    if tensor.numel() > MAX_TENSOR_ELEMENTS || tensor.numel() > MAX_FORMAT_BYTES / 8 {
        return Err(malformed("tensor exceeds serialization element limit"));
    }
    let name_bytes = name.as_bytes();
    if name_bytes.len() > u32::MAX as usize {
        return Err(malformed("tensor name is too large"));
    }
    let mut payload = Vec::with_capacity(tensor.numel() * 8);
    for value in tensor.as_f64_vec() {
        payload.extend_from_slice(&value.to_le_bytes());
    }
    let checksum = crc32(&payload);
    let mut output = Vec::new();
    push_u32(&mut output, name_bytes.len() as u32);
    output.extend_from_slice(name_bytes);
    push_u32(&mut output, dtype_id(tensor.dtype()));
    push_u32(&mut output, tensor.ndim() as u32);
    for &dimension in tensor.shape().dims() {
        push_u64(&mut output, dimension as u64);
    }
    push_u32(&mut output, tensor.strides().values().len() as u32);
    for &stride in tensor.strides().values() {
        push_u64(&mut output, stride as u64);
    }
    push_u64(&mut output, tensor.numel() as u64);
    push_u64(&mut output, payload.len() as u64);
    push_u32(&mut output, checksum);
    output.extend_from_slice(&payload);
    Ok(output)
}

fn decode_tensor(input: &[u8], offset: &mut usize) -> Result<(String, Tensor)> {
    let name_len = take_u32(input, offset)? as usize;
    if name_len > 1_048_576 {
        return Err(malformed("tensor name exceeds limit"));
    }
    let name_bytes = take_bytes(input, offset, name_len)?;
    let name = std::str::from_utf8(name_bytes)
        .map_err(|_| malformed("tensor name is not UTF-8"))?
        .to_owned();
    let dtype = dtype_from_id(take_u32(input, offset)?)?;
    let rank = take_u32(input, offset)? as usize;
    if rank > 64 {
        return Err(malformed("tensor rank exceeds limit"));
    }
    let mut dimensions = Vec::with_capacity(rank);
    for _ in 0..rank {
        let dimension = checked_usize(
            take_u64(input, offset)?,
            "tensor dimension exceeds platform limit",
        )?;
        if dimension > MAX_TENSOR_ELEMENTS {
            return Err(malformed("tensor dimension exceeds element limit"));
        }
        dimensions.push(dimension);
    }
    let stride_count = take_u32(input, offset)? as usize;
    if stride_count != rank {
        return Err(malformed("tensor stride rank mismatch"));
    }
    let mut strides = Vec::with_capacity(rank);
    for _ in 0..rank {
        strides.push(checked_usize(
            take_u64(input, offset)?,
            "tensor stride exceeds platform limit",
        )?);
    }
    let numel = checked_usize(
        take_u64(input, offset)?,
        "tensor element count exceeds platform limit",
    )?;
    if numel > MAX_TENSOR_ELEMENTS || numel > MAX_FORMAT_BYTES / 8 {
        return Err(malformed("tensor exceeds serialization element limit"));
    }
    let payload_len = checked_usize(
        take_u64(input, offset)?,
        "tensor payload exceeds platform limit",
    )?;
    let expected_payload_len = numel
        .checked_mul(8)
        .ok_or_else(|| malformed("tensor payload length overflow"))?;
    if payload_len != expected_payload_len {
        return Err(malformed("tensor payload length mismatch"));
    }
    let checksum = take_u32(input, offset)?;
    let payload = take_bytes(input, offset, payload_len)?;
    if crc32(payload) != checksum {
        return Err(malformed("tensor checksum mismatch"));
    }
    let shape = Shape::new(dimensions)?;
    if shape.numel() != numel {
        return Err(malformed("tensor shape element count mismatch"));
    }
    let contiguous = checked_contiguous_strides(&shape)?;
    if strides != contiguous {
        return Err(malformed("only contiguous tensor strides are supported"));
    }
    let mut tensor = Tensor::full(
        shape.clone(),
        rustorch_core::Scalar::Float(0.0),
        TensorOptions::with_dtype(dtype),
    )?;
    let mut values = Vec::with_capacity(numel);
    for chunk in payload.chunks_exact(8) {
        values.push(f64::from_le_bytes(
            chunk.try_into().map_err(|_| malformed("invalid payload"))?,
        ));
    }
    let mut index = 0usize;
    tensor.map_f64_(|_| {
        let value = values[index];
        index += 1;
        value
    })?;
    Ok((name, tensor.requires_grad_(false)?))
}

/// Serializes one tensor to bytes.
pub fn tensor_to_bytes(tensor: &Tensor) -> Result<Vec<u8>> {
    let mut output = TENSOR_MAGIC.to_vec();
    push_u16(&mut output, FORMAT_MAJOR);
    push_u16(&mut output, FORMAT_MINOR);
    push_u32(&mut output, 1);
    output.extend_from_slice(&encode_tensor("tensor", tensor)?);
    if output.len() > MAX_FORMAT_BYTES {
        return Err(malformed("tensor format exceeds size limit"));
    }
    Ok(output)
}

/// Deserializes one tensor from bytes.
pub fn tensor_from_bytes(input: &[u8]) -> Result<Tensor> {
    if input.len() > MAX_FORMAT_BYTES {
        return Err(malformed("tensor format exceeds size limit"));
    }
    if input.get(..8) != Some(TENSOR_MAGIC) {
        return Err(malformed("invalid tensor format magic"));
    }
    let mut offset = 8;
    if take_u16(input, &mut offset)? != FORMAT_MAJOR {
        return Err(malformed("unsupported tensor format major version"));
    }
    if take_u16(input, &mut offset)? > FORMAT_MINOR {
        return Err(malformed("unsupported tensor format minor version"));
    }
    if take_u32(input, &mut offset)? != 1 {
        return Err(malformed("tensor package must contain one tensor"));
    }
    let (_, tensor) = decode_tensor(input, &mut offset)?;
    if offset != input.len() {
        return Err(malformed("trailing tensor data"));
    }
    Ok(tensor)
}

/// Serializes a CSR or CSC matrix with bounded, versioned binary encoding.
pub fn sparse_tensor_to_bytes(tensor: &SparseTensor) -> Result<Vec<u8>> {
    let (format, shape, dtype, pointers, indices, values) = match tensor {
        SparseTensor::Csr(value) => (
            1_u8,
            value.shape(),
            value.dtype(),
            value.row_pointers(),
            value.column_indices(),
            value.values()?,
        ),
        SparseTensor::Csc(value) => (
            2_u8,
            value.shape(),
            value.dtype(),
            value.column_pointers(),
            value.row_indices(),
            value.values()?,
        ),
    };
    if shape.dims().len() != 2
        || shape
            .dims()
            .iter()
            .any(|dimension| *dimension > MAX_SPARSE_MAJOR_SIZE)
        || values.len() > MAX_SPARSE_ENTRIES
        || pointers.len() > MAX_SPARSE_MAJOR_SIZE + 1
        || indices.len() != values.len()
    {
        return Err(malformed("sparse tensor exceeds format limits"));
    }

    let mut output = SPARSE_MAGIC.to_vec();
    push_u16(&mut output, FORMAT_MAJOR);
    push_u16(&mut output, FORMAT_MINOR);
    output.push(format);
    push_u32(&mut output, dtype_id(dtype));
    for &dimension in shape.dims() {
        push_u64(
            &mut output,
            u64::try_from(dimension).map_err(|_| malformed("sparse dimension overflow"))?,
        );
    }
    push_u64(
        &mut output,
        u64::try_from(pointers.len()).map_err(|_| malformed("pointer count overflow"))?,
    );
    for pointer in pointers {
        push_u64(
            &mut output,
            u64::try_from(*pointer).map_err(|_| malformed("pointer value overflow"))?,
        );
    }
    push_u64(
        &mut output,
        u64::try_from(indices.len()).map_err(|_| malformed("index count overflow"))?,
    );
    for index in indices {
        push_u64(
            &mut output,
            u64::try_from(*index).map_err(|_| malformed("sparse index overflow"))?,
        );
    }
    push_u64(
        &mut output,
        u64::try_from(values.len()).map_err(|_| malformed("value count overflow"))?,
    );
    for value in values {
        output.extend_from_slice(&value.to_le_bytes());
    }
    if output.len() > MAX_FORMAT_BYTES {
        return Err(malformed("sparse tensor exceeds format size limit"));
    }
    Ok(output)
}

/// Deserializes and validates a bounded CSR or CSC sparse matrix.
pub fn sparse_tensor_from_bytes(input: &[u8]) -> Result<SparseTensor> {
    if input.len() > MAX_FORMAT_BYTES || input.get(..8) != Some(SPARSE_MAGIC) {
        return Err(malformed("invalid or oversized sparse tensor format"));
    }
    let mut offset = 8;
    if take_u16(input, &mut offset)? != FORMAT_MAJOR {
        return Err(malformed("unsupported sparse format major version"));
    }
    if take_u16(input, &mut offset)? > FORMAT_MINOR {
        return Err(malformed("unsupported sparse format minor version"));
    }
    let format = *input
        .get(offset)
        .ok_or_else(|| malformed("missing sparse format tag"))?;
    offset += 1;
    let dtype = dtype_from_id(take_u32(input, &mut offset)?)?;
    let rows = checked_usize(take_u64(input, &mut offset)?, "invalid sparse row count")?;
    let columns = checked_usize(take_u64(input, &mut offset)?, "invalid sparse column count")?;
    if rows > MAX_SPARSE_MAJOR_SIZE || columns > MAX_SPARSE_MAJOR_SIZE {
        return Err(malformed("sparse dimensions exceed format limits"));
    }
    let pointer_count = checked_usize(
        take_u64(input, &mut offset)?,
        "invalid sparse pointer count",
    )?;
    if pointer_count > MAX_SPARSE_MAJOR_SIZE + 1 {
        return Err(malformed("sparse pointer count exceeds limit"));
    }
    let mut pointers = Vec::with_capacity(pointer_count);
    for _ in 0..pointer_count {
        pointers.push(checked_usize(
            take_u64(input, &mut offset)?,
            "invalid sparse pointer",
        )?);
    }
    let index_count = checked_usize(take_u64(input, &mut offset)?, "invalid sparse index count")?;
    if index_count > MAX_SPARSE_ENTRIES {
        return Err(malformed("sparse entry count exceeds limit"));
    }
    let mut indices = Vec::with_capacity(index_count);
    for _ in 0..index_count {
        indices.push(checked_usize(
            take_u64(input, &mut offset)?,
            "invalid sparse index",
        )?);
    }
    let value_count = checked_usize(take_u64(input, &mut offset)?, "invalid sparse value count")?;
    if value_count != index_count {
        return Err(malformed("sparse index and value counts differ"));
    }
    let mut values = Vec::with_capacity(value_count);
    for _ in 0..value_count {
        let bytes: [u8; 8] = take_bytes(input, &mut offset, 8)?
            .try_into()
            .map_err(|_| malformed("invalid sparse value"))?;
        values.push(f64::from_le_bytes(bytes));
    }
    if offset != input.len() {
        return Err(malformed("trailing sparse tensor data"));
    }
    match format {
        1 => CsrTensor::new([rows, columns], pointers, indices, values, dtype)
            .map(SparseTensor::Csr)
            .map_err(|_| malformed("invalid CSR tensor payload")),
        2 => CscTensor::new([rows, columns], pointers, indices, values, dtype)
            .map(SparseTensor::Csc)
            .map_err(|_| malformed("invalid CSC tensor payload")),
        _ => Err(malformed("unknown sparse tensor format tag")),
    }
}

/// Saves one tensor atomically.
pub fn save_tensor(path: impl AsRef<Path>, tensor: &Tensor) -> Result<()> {
    atomic_write(path.as_ref(), &tensor_to_bytes(tensor)?)
}

/// Loads one tensor with format validation.
pub fn load_tensor(path: impl AsRef<Path>) -> Result<Tensor> {
    let input = read_limited(path)?;
    tensor_from_bytes(&input)
}

/// Serializes a named state dictionary.
pub fn state_dict_to_bytes(state: &BTreeMap<String, Tensor>) -> Result<Vec<u8>> {
    if state.len() > MAX_ENTRIES {
        return Err(malformed("state dict exceeds entry limit"));
    }
    let mut output = TENSOR_MAGIC.to_vec();
    push_u16(&mut output, FORMAT_MAJOR);
    push_u16(&mut output, FORMAT_MINOR);
    push_u32(&mut output, state.len() as u32);
    for (name, tensor) in state {
        let encoded = encode_tensor(name, tensor)?;
        let total = output
            .len()
            .checked_add(encoded.len())
            .ok_or_else(|| malformed("state dict size overflow"))?;
        if total > MAX_FORMAT_BYTES {
            return Err(malformed("state dict exceeds size limit"));
        }
        output.extend_from_slice(&encoded);
    }
    if output.len() > MAX_FORMAT_BYTES {
        return Err(malformed("state dict exceeds size limit"));
    }
    Ok(output)
}

/// Deserializes a named state dictionary.
pub fn state_dict_from_bytes(input: &[u8]) -> Result<BTreeMap<String, Tensor>> {
    if input.len() > MAX_FORMAT_BYTES {
        return Err(malformed("state dict exceeds size limit"));
    }
    if input.get(..8) != Some(TENSOR_MAGIC) {
        return Err(malformed("invalid state dict magic"));
    }
    let mut offset = 8;
    if take_u16(input, &mut offset)? != FORMAT_MAJOR {
        return Err(malformed("unsupported state dict major version"));
    }
    if take_u16(input, &mut offset)? > FORMAT_MINOR {
        return Err(malformed("unsupported state dict minor version"));
    }
    let count = take_u32(input, &mut offset)? as usize;
    if count > MAX_ENTRIES {
        return Err(malformed("state dict exceeds entry limit"));
    }
    let mut result = BTreeMap::new();
    for _ in 0..count {
        let (name, tensor) = decode_tensor(input, &mut offset)?;
        if result.insert(name.clone(), tensor).is_some() {
            return Err(malformed("duplicate state dict key"));
        }
    }
    if offset != input.len() {
        return Err(malformed("trailing state dict data"));
    }
    Ok(result)
}

/// Saves a state dictionary atomically.
pub fn save_state_dict(path: impl AsRef<Path>, state: &BTreeMap<String, Tensor>) -> Result<()> {
    atomic_write(path.as_ref(), &state_dict_to_bytes(state)?)
}

/// Loads a state dictionary with format validation.
pub fn load_state_dict(path: impl AsRef<Path>) -> Result<BTreeMap<String, Tensor>> {
    let input = read_limited(path)?;
    state_dict_from_bytes(&input)
}

/// Validates a strict state-dict load without mutating model state.
pub fn validate_state_dict(
    expected: &BTreeMap<String, Tensor>,
    actual: &BTreeMap<String, Tensor>,
) -> Result<()> {
    let mut defects = Vec::new();
    for (name, tensor) in expected {
        match actual.get(name) {
            None => defects.push(format!("missing key: {name}")),
            Some(actual_tensor) => {
                if actual_tensor.shape() != tensor.shape() {
                    defects.push(format!("shape mismatch: {name}"));
                }
                if actual_tensor.dtype() != tensor.dtype() {
                    defects.push(format!("dtype mismatch: {name}"));
                }
            }
        }
    }
    for name in actual.keys() {
        if !expected.contains_key(name) {
            defects.push(format!("unexpected key: {name}"));
        }
    }
    if defects.is_empty() {
        Ok(())
    } else {
        Err(malformed(&format!(
            "state dict validation failed: {}",
            defects.join("; ")
        )))
    }
}

fn safetensors_dtype(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::Bool => Ok("BOOL"),
        DType::UInt8 => Ok("U8"),
        DType::Int32 => Ok("I32"),
        DType::Float32 => Ok("F32"),
        DType::Float64 => Ok("F64"),
        _ => Err(malformed("SafeTensors adapter does not support this dtype")),
    }
}

fn safetensors_dtype_from_name(name: &str) -> Result<(DType, usize)> {
    match name {
        "BOOL" => Ok((DType::Bool, 1)),
        "U8" => Ok((DType::UInt8, 1)),
        "I32" => Ok((DType::Int32, 4)),
        "F32" => Ok((DType::Float32, 4)),
        "F64" => Ok((DType::Float64, 8)),
        _ => Err(malformed("unsupported SafeTensors dtype")),
    }
}

fn safetensors_tensor_payload(tensor: &Tensor) -> Result<Vec<u8>> {
    safetensors_dtype(tensor.dtype())?;
    if tensor.storage_offset() != 0 || !tensor.is_contiguous() {
        return Err(malformed(
            "SafeTensors export requires contiguous zero-offset tensors",
        ));
    }
    if tensor.numel() > MAX_TENSOR_ELEMENTS {
        return Err(malformed("tensor exceeds SafeTensors element limit"));
    }
    let payload_len = tensor
        .numel()
        .checked_mul(tensor.dtype().element_size())
        .filter(|length| *length <= MAX_FORMAT_BYTES)
        .ok_or_else(|| malformed("SafeTensors tensor exceeds size limit"))?;
    let mut payload = Vec::with_capacity(payload_len);
    for value in tensor.as_f64_vec() {
        match tensor.dtype() {
            DType::Bool => payload.push(u8::from(value != 0.0)),
            DType::UInt8 => payload.push(value as u8),
            DType::Int32 => payload.extend_from_slice(&(value as i32).to_le_bytes()),
            DType::Float32 => payload.extend_from_slice(&(value as f32).to_le_bytes()),
            DType::Float64 => payload.extend_from_slice(&value.to_le_bytes()),
            _ => return Err(malformed("unsupported SafeTensors dtype")),
        }
    }
    Ok(payload)
}

fn safetensors_tensor_from_payload(dtype: DType, shape: Shape, payload: &[u8]) -> Result<Tensor> {
    let element_size = match dtype {
        DType::Bool | DType::UInt8 => 1,
        DType::Int32 | DType::Float32 => 4,
        DType::Float64 => 8,
        _ => return Err(malformed("unsupported SafeTensors dtype")),
    };
    let expected_len = shape
        .numel()
        .checked_mul(element_size)
        .ok_or_else(|| malformed("SafeTensors payload length overflow"))?;
    if expected_len != payload.len() {
        return Err(malformed("SafeTensors payload length mismatch"));
    }
    if dtype == DType::Bool && payload.iter().any(|value| *value > 1) {
        return Err(malformed("invalid SafeTensors boolean payload"));
    }
    checked_contiguous_strides(&shape)?;
    let mut tensor = Tensor::full(
        shape,
        rustorch_core::Scalar::Float(0.0),
        TensorOptions::with_dtype(dtype),
    )?;
    let mut index = 0usize;
    tensor.map_f64_(|_| {
        let value = match dtype {
            DType::Bool => {
                let result = payload[index] != 0;
                index += 1;
                f64::from(result)
            }
            DType::UInt8 => {
                let result = payload[index];
                index += 1;
                f64::from(result)
            }
            DType::Int32 => {
                let result =
                    i32::from_le_bytes(payload[index..index + 4].try_into().unwrap_or([0; 4]));
                index += 4;
                f64::from(result)
            }
            DType::Float32 => {
                let result =
                    f32::from_le_bytes(payload[index..index + 4].try_into().unwrap_or([0; 4]));
                index += 4;
                f64::from(result)
            }
            DType::Float64 => {
                let result =
                    f64::from_le_bytes(payload[index..index + 8].try_into().unwrap_or([0; 8]));
                index += 8;
                result
            }
            _ => 0.0,
        };
        value
    })?;
    tensor.requires_grad_(false)
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SafeTensorHeaderEntry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

struct SafeTensorHeader {
    tensors: BTreeMap<String, SafeTensorHeaderEntry>,
    metadata: Option<BTreeMap<String, String>>,
}

impl<'de> serde::Deserialize<'de> for SafeTensorHeader {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct HeaderVisitor;

        impl<'de> serde::de::Visitor<'de> for HeaderVisitor {
            type Value = SafeTensorHeader;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a SafeTensors header object")
            }

            fn visit_map<M>(self, mut map: M) -> std::result::Result<Self::Value, M::Error>
            where
                M: serde::de::MapAccess<'de>,
            {
                let mut tensors = BTreeMap::new();
                let mut metadata = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "__metadata__" {
                        let value = map.next_value::<BTreeMap<String, String>>()?;
                        if metadata.replace(value).is_some() {
                            return Err(serde::de::Error::custom(
                                "duplicate SafeTensors metadata field",
                            ));
                        }
                    } else {
                        let entry = map.next_value::<SafeTensorHeaderEntry>()?;
                        if tensors.insert(key, entry).is_some() {
                            return Err(serde::de::Error::custom(
                                "duplicate SafeTensors tensor name",
                            ));
                        }
                    }
                }
                Ok(SafeTensorHeader { tensors, metadata })
            }
        }

        deserializer.deserialize_map(HeaderVisitor)
    }
}

/// Serializes contiguous Bool, UInt8, Int32, Float32, or Float64 tensors.
pub fn safetensors_tensor_to_bytes(tensor: &Tensor) -> Result<Vec<u8>> {
    let mut state = BTreeMap::new();
    state.insert("tensor".to_owned(), tensor.clone());
    safetensors_state_dict_to_bytes(&state)
}

/// Deserializes one tensor from the tested SafeTensors subset.
pub fn safetensors_tensor_from_bytes(input: &[u8]) -> Result<Tensor> {
    let mut state = safetensors_state_dict_from_bytes(input)?;
    if state.len() != 1 {
        return Err(malformed("SafeTensors package must contain one tensor"));
    }
    state
        .remove("tensor")
        .ok_or_else(|| malformed("SafeTensors tensor key is missing"))
}

/// Serializes a named state dictionary of contiguous Bool, UInt8, Int32,
/// Float32, or Float64 tensors using SafeTensors.
pub fn safetensors_state_dict_to_bytes(state: &BTreeMap<String, Tensor>) -> Result<Vec<u8>> {
    if state.len() > MAX_ENTRIES || state.contains_key("__metadata__") {
        return Err(malformed("invalid SafeTensors state dictionary"));
    }
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut estimated_header_size = 2usize;
    for (name, tensor) in state {
        if name.len() > 1_048_576 {
            return Err(malformed("SafeTensors tensor name exceeds limit"));
        }
        estimated_header_size = estimated_header_size
            .checked_add(name.len())
            .and_then(|size| size.checked_add(160))
            .ok_or_else(|| malformed("SafeTensors header size overflow"))?;
        if estimated_header_size > 1_048_576 {
            return Err(malformed("SafeTensors header exceeds limit"));
        }
        let expected_len = tensor
            .numel()
            .checked_mul(tensor.dtype().element_size())
            .and_then(|length| payload.len().checked_add(length))
            .ok_or_else(|| malformed("SafeTensors payload size overflow"))?;
        if expected_len > MAX_FORMAT_BYTES {
            return Err(malformed("SafeTensors package exceeds size limit"));
        }
        let bytes = safetensors_tensor_payload(tensor)?;
        let start = payload.len();
        let end = start
            .checked_add(bytes.len())
            .ok_or_else(|| malformed("SafeTensors payload length overflow"))?;
        if end > MAX_FORMAT_BYTES {
            return Err(malformed("SafeTensors package exceeds size limit"));
        }
        let entry = serde_json::json!({
            "dtype": safetensors_dtype(tensor.dtype())?,
            "shape": tensor.shape().dims(),
            "data_offsets": [start, end],
        });
        header.insert(name.clone(), entry);
        payload.extend_from_slice(&bytes);
    }
    let mut header_bytes = serde_json::to_vec(&header)
        .map_err(|_| malformed("could not encode SafeTensors header"))?;
    while (8 + header_bytes.len()) % 8 != 0 {
        header_bytes.push(b' ');
    }
    if header_bytes.len() > 1_048_576 {
        return Err(malformed("SafeTensors header exceeds limit"));
    }
    let total_len = 8usize
        .checked_add(header_bytes.len())
        .and_then(|length| length.checked_add(payload.len()))
        .ok_or_else(|| malformed("SafeTensors package size overflow"))?;
    if total_len > MAX_FORMAT_BYTES {
        return Err(malformed("SafeTensors package exceeds size limit"));
    }
    let mut output = Vec::with_capacity(total_len);
    push_u64(&mut output, header_bytes.len() as u64);
    output.extend_from_slice(&header_bytes);
    output.extend_from_slice(&payload);
    Ok(output)
}

/// Deserializes a named state dictionary from the tested SafeTensors subset.
pub fn safetensors_state_dict_from_bytes(input: &[u8]) -> Result<BTreeMap<String, Tensor>> {
    if input.len() > MAX_FORMAT_BYTES || input.len() < 8 {
        return Err(malformed("invalid SafeTensors package size"));
    }
    let header_len = checked_usize(
        u64::from_le_bytes(
            input[..8]
                .try_into()
                .map_err(|_| malformed("truncated SafeTensors header length"))?,
        ),
        "SafeTensors header exceeds platform limit",
    )?;
    if header_len == 0 || header_len > 1_048_576 || header_len % 8 != 0 {
        return Err(malformed("SafeTensors header exceeds limit"));
    }
    let payload_start = 8usize
        .checked_add(header_len)
        .ok_or_else(|| malformed("SafeTensors header length overflow"))?;
    if payload_start > input.len() {
        return Err(malformed("truncated SafeTensors header"));
    }
    let header: SafeTensorHeader = serde_json::from_slice(&input[8..payload_start])
        .map_err(|_| malformed("invalid SafeTensors JSON header"))?;
    let _metadata = header.metadata;
    if header.tensors.len() > MAX_ENTRIES {
        return Err(malformed("SafeTensors entry limit exceeded"));
    }
    let payload = &input[payload_start..];
    let mut entries = Vec::new();
    for (name, entry) in header.tensors {
        let (dtype, element_size) = safetensors_dtype_from_name(&entry.dtype)?;
        let dimensions = entry
            .shape
            .into_iter()
            .map(|dimension| {
                checked_usize(dimension, "SafeTensors dimension exceeds platform limit")
            })
            .collect::<Result<Vec<_>>>()?;
        if dimensions.len() > 64
            || dimensions
                .iter()
                .any(|dimension| *dimension > MAX_TENSOR_ELEMENTS)
        {
            return Err(malformed("SafeTensors rank exceeds limit"));
        }
        let shape = Shape::new(dimensions)?;
        if shape.numel() > MAX_TENSOR_ELEMENTS {
            return Err(malformed("SafeTensors tensor exceeds element limit"));
        }
        let start = checked_usize(
            entry.data_offsets[0],
            "SafeTensors offset exceeds platform limit",
        )?;
        let end = checked_usize(
            entry.data_offsets[1],
            "SafeTensors offset exceeds platform limit",
        )?;
        let expected_len = shape
            .numel()
            .checked_mul(element_size)
            .ok_or_else(|| malformed("SafeTensors payload length overflow"))?;
        if start > end || end.checked_sub(start) != Some(expected_len) || end > payload.len() {
            return Err(malformed("SafeTensors payload length mismatch"));
        }
        entries.push((name.clone(), dtype, shape, start, end));
    }
    entries.sort_by_key(|entry| (entry.3, entry.4));
    let mut expected_offset = 0usize;
    for entry in &entries {
        if entry.3 != expected_offset {
            return Err(malformed("SafeTensors payload ranges overlap or have gaps"));
        }
        expected_offset = entry.4;
    }
    if expected_offset != payload.len() {
        return Err(malformed("SafeTensors payload has unreferenced bytes"));
    }
    let mut result = BTreeMap::new();
    for (name, dtype, shape, start, end) in entries {
        let tensor = safetensors_tensor_from_payload(dtype, shape, &payload[start..end])?;
        if result.insert(name, tensor).is_some() {
            return Err(malformed("duplicate SafeTensors tensor name"));
        }
    }
    Ok(result)
}

/// A portable checkpoint containing state and string metadata.
#[derive(Debug, Clone)]
pub struct Checkpoint {
    /// Model state.
    pub state: BTreeMap<String, Tensor>,
    /// Epoch, step, seed, and other string metadata.
    pub metadata: BTreeMap<String, String>,
}

/// Saves a checkpoint atomically.
pub fn save_checkpoint(path: impl AsRef<Path>, checkpoint: &Checkpoint) -> Result<()> {
    atomic_write(path.as_ref(), &checkpoint_to_bytes(checkpoint)?)
}

fn checkpoint_to_bytes(checkpoint: &Checkpoint) -> Result<Vec<u8>> {
    let state_bytes = state_dict_to_bytes(&checkpoint.state)?;
    if checkpoint.metadata.len() > MAX_ENTRIES {
        return Err(malformed("checkpoint metadata exceeds entry limit"));
    }
    let mut output = CHECKPOINT_MAGIC.to_vec();
    push_u16(&mut output, FORMAT_MAJOR);
    push_u16(&mut output, FORMAT_MINOR);
    push_u64(&mut output, state_bytes.len() as u64);
    push_u32(&mut output, crc32(&state_bytes));
    push_u32(&mut output, checkpoint.metadata.len() as u32);
    for (key, value) in &checkpoint.metadata {
        let key_bytes = key.as_bytes();
        let value_bytes = value.as_bytes();
        if key_bytes.len() > 1_048_576 || value_bytes.len() > 1_048_576 {
            return Err(malformed("checkpoint metadata field exceeds limit"));
        }
        let field_size = 8usize
            .checked_add(key_bytes.len())
            .and_then(|size| size.checked_add(value_bytes.len()))
            .and_then(|size| output.len().checked_add(size))
            .ok_or_else(|| malformed("checkpoint size overflow"))?;
        if field_size > MAX_FORMAT_BYTES {
            return Err(malformed("checkpoint exceeds size limit"));
        }
        push_u32(&mut output, key_bytes.len() as u32);
        output.extend_from_slice(key_bytes);
        push_u32(&mut output, value_bytes.len() as u32);
        output.extend_from_slice(value_bytes);
    }
    output.extend_from_slice(&state_bytes);
    if output.len() + 4 > MAX_FORMAT_BYTES {
        return Err(malformed("checkpoint exceeds size limit"));
    }
    let package_checksum = crc32(&output);
    push_u32(&mut output, package_checksum);
    Ok(output)
}

/// Loads a checkpoint with checksums and metadata limits.
pub fn load_checkpoint(path: impl AsRef<Path>) -> Result<Checkpoint> {
    let input = read_limited(path)?;
    checkpoint_from_bytes(&input)
}

fn checkpoint_from_bytes(input: &[u8]) -> Result<Checkpoint> {
    if input.len() > MAX_FORMAT_BYTES || input.len() < 28 {
        return Err(malformed("invalid checkpoint package size"));
    }
    if input.get(..8) != Some(CHECKPOINT_MAGIC) {
        return Err(malformed("invalid checkpoint magic"));
    }
    let mut offset = 8;
    if take_u16(&input, &mut offset)? != FORMAT_MAJOR {
        return Err(malformed("unsupported checkpoint major version"));
    }
    if take_u16(&input, &mut offset)? > FORMAT_MINOR {
        return Err(malformed("unsupported checkpoint minor version"));
    }
    let checksum_offset = input.len() - 4;
    let package_checksum = take_u32(&input[checksum_offset..], &mut 0usize)?;
    if package_checksum != crc32(&input[..checksum_offset]) {
        return Err(malformed("checkpoint package checksum mismatch"));
    }
    let state_len = checked_usize(
        take_u64(&input, &mut offset)?,
        "checkpoint state exceeds platform limit",
    )?;
    let state_checksum = take_u32(&input, &mut offset)?;
    let metadata_count = take_u32(&input, &mut offset)? as usize;
    if metadata_count > MAX_ENTRIES {
        return Err(malformed("checkpoint metadata exceeds entry limit"));
    }
    let mut metadata = BTreeMap::new();
    for _ in 0..metadata_count {
        let key_len = take_u32(&input, &mut offset)? as usize;
        if key_len > 1_048_576 {
            return Err(malformed("checkpoint key exceeds limit"));
        }
        let key_bytes = take_bytes(&input, &mut offset, key_len)?;
        let key = std::str::from_utf8(key_bytes)
            .map_err(|_| malformed("checkpoint key is not UTF-8"))?
            .to_owned();
        let value_len = take_u32(&input, &mut offset)? as usize;
        if value_len > 1_048_576 {
            return Err(malformed("checkpoint value exceeds limit"));
        }
        let value_bytes = take_bytes(&input, &mut offset, value_len)?;
        let value = std::str::from_utf8(value_bytes)
            .map_err(|_| malformed("checkpoint value is not UTF-8"))?
            .to_owned();
        if metadata.insert(key.clone(), value).is_some() {
            return Err(malformed("duplicate checkpoint metadata key"));
        }
    }
    if offset.checked_add(state_len) != Some(checksum_offset) {
        return Err(malformed("checkpoint state length mismatch"));
    }
    let state_bytes = take_bytes(&input, &mut offset, state_len)?;
    if crc32(state_bytes) != state_checksum {
        return Err(malformed("checkpoint state checksum mismatch"));
    }
    let state = state_dict_from_bytes(state_bytes)?;
    Ok(Checkpoint { state, metadata })
}

const TRAINING_STATE_KIND: &str = "__rustorch_training_state_kind";
const TRAINING_STATE_NAME: &str = "__rustorch_training_state_name";
const TRAINING_STATE_STEP: &str = "__rustorch_training_state_step";
const TRAINING_STATE_LR: &str = "__rustorch_training_state_learning_rate";
const TRAINING_STATE_METADATA: &str = "__rustorch_training_state_metadata";

/// Caller-provided optimizer state data; tensor names and metadata are opaque to this crate.
#[derive(Debug, Clone)]
pub struct OptimizerState {
    /// Optimizer identifier, for example `SGD` or `Adam`.
    pub name: String,
    /// Optimizer update count.
    pub step: u64,
    /// Learning rate at the time of saving.
    pub learning_rate: f64,
    /// Opaque tensor state such as momentum buffers or Adam moments.
    pub tensors: BTreeMap<String, Tensor>,
    /// Opaque configuration and auxiliary values.
    pub metadata: BTreeMap<String, String>,
}

/// Caller-provided scheduler state data.
#[derive(Debug, Clone)]
pub struct SchedulerState {
    /// Scheduler identifier, for example `StepLR`.
    pub name: String,
    /// Scheduler update count.
    pub step: u64,
    /// Learning rate at the time of saving.
    pub learning_rate: f64,
    /// Opaque configuration and auxiliary values.
    pub metadata: BTreeMap<String, String>,
}

fn training_state_bytes(
    kind: &str,
    name: &str,
    step: u64,
    learning_rate: f64,
    tensors: BTreeMap<String, Tensor>,
    metadata: &BTreeMap<String, String>,
) -> Result<Vec<u8>> {
    if name.is_empty() || !learning_rate.is_finite() || learning_rate < 0.0 {
        return Err(malformed("invalid optimizer or scheduler state"));
    }
    let metadata = serde_json::to_string(metadata)
        .map_err(|_| malformed("could not encode training state metadata"))?;
    let checkpoint = Checkpoint {
        state: tensors,
        metadata: BTreeMap::from([
            (TRAINING_STATE_KIND.to_owned(), kind.to_owned()),
            (TRAINING_STATE_NAME.to_owned(), name.to_owned()),
            (TRAINING_STATE_STEP.to_owned(), step.to_string()),
            (TRAINING_STATE_LR.to_owned(), learning_rate.to_string()),
            (TRAINING_STATE_METADATA.to_owned(), metadata),
        ]),
    };
    checkpoint_to_bytes(&checkpoint)
}

fn parse_training_state(
    bytes: &[u8],
    expected_kind: &str,
) -> Result<(
    String,
    u64,
    f64,
    BTreeMap<String, Tensor>,
    BTreeMap<String, String>,
)> {
    let checkpoint = checkpoint_from_bytes(bytes)?;
    let metadata = checkpoint.metadata;
    if metadata.len() != 5
        || metadata.get(TRAINING_STATE_KIND).map(String::as_str) != Some(expected_kind)
    {
        return Err(malformed("training state kind or metadata is invalid"));
    }
    let name = metadata
        .get(TRAINING_STATE_NAME)
        .ok_or_else(|| malformed("training state name is missing"))?
        .clone();
    let step = metadata
        .get(TRAINING_STATE_STEP)
        .ok_or_else(|| malformed("training state step is missing"))?
        .parse::<u64>()
        .map_err(|_| malformed("invalid training state step"))?;
    let learning_rate = metadata
        .get(TRAINING_STATE_LR)
        .ok_or_else(|| malformed("training state learning rate is missing"))?
        .parse::<f64>()
        .map_err(|_| malformed("invalid training state learning rate"))?;
    if name.is_empty() || !learning_rate.is_finite() || learning_rate < 0.0 {
        return Err(malformed("invalid optimizer or scheduler state"));
    }
    let auxiliary = metadata
        .get(TRAINING_STATE_METADATA)
        .ok_or_else(|| malformed("training state metadata is missing"))?;
    let auxiliary = serde_json::from_str::<BTreeMap<String, String>>(auxiliary)
        .map_err(|_| malformed("invalid training state metadata"))?;
    Ok((name, step, learning_rate, checkpoint.state, auxiliary))
}

/// Serializes opaque optimizer state in the checksummed checkpoint envelope.
pub fn optimizer_state_to_bytes(state: &OptimizerState) -> Result<Vec<u8>> {
    training_state_bytes(
        "optimizer",
        &state.name,
        state.step,
        state.learning_rate,
        state.tensors.clone(),
        &state.metadata,
    )
}

/// Deserializes opaque optimizer state from the checksummed checkpoint envelope.
pub fn optimizer_state_from_bytes(input: &[u8]) -> Result<OptimizerState> {
    let (name, step, learning_rate, tensors, metadata) = parse_training_state(input, "optimizer")?;
    Ok(OptimizerState {
        name,
        step,
        learning_rate,
        tensors,
        metadata,
    })
}

/// Serializes opaque scheduler state in the checksummed checkpoint envelope.
pub fn scheduler_state_to_bytes(state: &SchedulerState) -> Result<Vec<u8>> {
    training_state_bytes(
        "scheduler",
        &state.name,
        state.step,
        state.learning_rate,
        BTreeMap::new(),
        &state.metadata,
    )
}

/// Deserializes opaque scheduler state from the checksummed checkpoint envelope.
pub fn scheduler_state_from_bytes(input: &[u8]) -> Result<SchedulerState> {
    let (name, step, learning_rate, tensors, metadata) = parse_training_state(input, "scheduler")?;
    if !tensors.is_empty() {
        return Err(malformed("scheduler state cannot contain tensor state"));
    }
    Ok(SchedulerState {
        name,
        step,
        learning_rate,
        metadata,
    })
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| Error::new(ErrorKind::Io, error.to_string()))?;
    }
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("checkpoint");
    let temp = path.with_file_name(format!(".{file_name}.{}.tmp", std::process::id()));
    let mut file =
        fs::File::create(&temp).map_err(|error| Error::new(ErrorKind::Io, error.to_string()))?;
    file.write_all(bytes)
        .map_err(|error| Error::new(ErrorKind::Io, error.to_string()))?;
    file.sync_all()
        .map_err(|error| Error::new(ErrorKind::Io, error.to_string()))?;
    drop(file);
    if path.exists() {
        fs::remove_file(path).map_err(|error| Error::new(ErrorKind::Io, error.to_string()))?;
    }
    fs::rename(&temp, path).map_err(|error| {
        let _ = fs::remove_file(&temp);
        Error::new(ErrorKind::Io, error.to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustorch_core::DType;
    use rustorch_tensor::CooTensor;

    fn test_path(extension: &str) -> std::path::PathBuf {
        let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("target");
        fs::create_dir_all(&directory).unwrap();
        directory.join(format!(
            "rustorch-serialize-test-{}.{}",
            std::process::id(),
            extension
        ))
    }

    #[test]
    fn tensor_bytes_round_trip() {
        let tensor = Tensor::from_slice_f64(&[1.25, -2.5, 3.75], [3]).unwrap();
        let bytes = tensor_to_bytes(&tensor).unwrap();
        let restored = tensor_from_bytes(&bytes).unwrap();
        assert_eq!(restored.shape(), tensor.shape());
        assert_eq!(restored.dtype(), DType::Float64);
        assert_eq!(restored.as_f64_vec(), tensor.as_f64_vec());
    }

    #[test]
    fn tensor_decoder_rejects_trailing_data() {
        let tensor = Tensor::from_slice_f64(&[1.0], [1]).unwrap();
        let mut bytes = tensor_to_bytes(&tensor).unwrap();
        bytes.push(0);
        assert!(tensor_from_bytes(&bytes).is_err());
    }

    #[test]
    fn sparse_csr_and_csc_round_trip_with_validation() {
        let coo = CooTensor::new(
            [3, 4],
            &[vec![0, 0, 2, 1], vec![3, 1, 0, 2]],
            &[4.0, 2.0, 5.0, 7.0],
            DType::Float64,
        )
        .unwrap();
        let csr = coo.to_csr().unwrap();
        let csc = coo.to_csc().unwrap();

        for sparse in [SparseTensor::Csr(csr), SparseTensor::Csc(csc)] {
            let bytes = sparse_tensor_to_bytes(&sparse).unwrap();
            let restored = sparse_tensor_from_bytes(&bytes).unwrap();
            match (sparse, restored) {
                (SparseTensor::Csr(expected), SparseTensor::Csr(actual)) => {
                    assert_eq!(actual.row_pointers(), expected.row_pointers());
                    assert_eq!(actual.column_indices(), expected.column_indices());
                    assert_eq!(actual.values().unwrap(), expected.values().unwrap());
                }
                (SparseTensor::Csc(expected), SparseTensor::Csc(actual)) => {
                    assert_eq!(actual.column_pointers(), expected.column_pointers());
                    assert_eq!(actual.row_indices(), expected.row_indices());
                    assert_eq!(actual.values().unwrap(), expected.values().unwrap());
                }
                _ => panic!("sparse format changed during round trip"),
            }
        }

        let mut malformed =
            sparse_tensor_to_bytes(&SparseTensor::Csr(coo.to_csr().unwrap())).unwrap();
        malformed.push(0);
        assert!(sparse_tensor_from_bytes(&malformed).is_err());
    }

    #[test]
    fn state_dict_rejects_trailing_data() {
        let mut state = BTreeMap::new();
        state.insert(
            "weight".to_owned(),
            Tensor::from_slice_f32(&[1.0, 2.0], [2]).unwrap(),
        );
        let mut bytes = state_dict_to_bytes(&state).unwrap();
        bytes.push(7);
        assert!(state_dict_from_bytes(&bytes).is_err());
    }

    #[test]
    fn checkpoint_round_trip() {
        let mut state = BTreeMap::new();
        state.insert(
            "weight".to_owned(),
            Tensor::from_slice_f64(&[4.0, 5.0], [2]).unwrap(),
        );
        let mut metadata = BTreeMap::new();
        metadata.insert("epoch".to_owned(), "7".to_owned());
        metadata.insert("seed".to_owned(), "42".to_owned());
        let checkpoint = Checkpoint { state, metadata };
        let path = test_path("chk");
        save_checkpoint(&path, &checkpoint).unwrap();
        let restored = load_checkpoint(&path).unwrap();
        assert_eq!(
            restored.metadata.get("epoch").map(String::as_str),
            Some("7")
        );
        assert_eq!(
            restored.state.get("weight").unwrap().as_f64_vec(),
            vec![4.0, 5.0]
        );
        let _ = fs::remove_file(path);
    }

    #[test]
    fn safetensors_state_dict_round_trip_and_rejects_oversized_header() {
        let mut state = BTreeMap::new();
        state.insert(
            "weights".to_owned(),
            Tensor::from_slice_f32(&[1.5, -2.0], [2]).unwrap(),
        );
        state.insert(
            "bias".to_owned(),
            Tensor::from_slice_i32(&[3, -4], [2]).unwrap(),
        );
        let bytes = safetensors_state_dict_to_bytes(&state).unwrap();
        let restored = safetensors_state_dict_from_bytes(&bytes).unwrap();
        assert_eq!(
            restored["weights"].as_f64_vec(),
            state["weights"].as_f64_vec()
        );
        assert_eq!(restored["bias"].dtype(), DType::Int32);
        state.insert(
            "double".to_owned(),
            Tensor::from_slice_f64(&[0.125], [1]).unwrap(),
        );
        state.insert(
            "bytes".to_owned(),
            Tensor::from_slice_u8(&[0, 255], [2]).unwrap(),
        );
        state.insert(
            "mask".to_owned(),
            Tensor::from_slice_bool(&[true, false], [2]).unwrap(),
        );
        let all_types =
            safetensors_state_dict_from_bytes(&safetensors_state_dict_to_bytes(&state).unwrap())
                .unwrap();
        for name in ["double", "bytes", "mask"] {
            assert_eq!(all_types[name].as_f64_vec(), state[name].as_f64_vec());
            assert_eq!(all_types[name].dtype(), state[name].dtype());
        }
        let mut invalid = bytes;
        invalid[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(safetensors_state_dict_from_bytes(&invalid).is_err());
    }

    #[test]
    fn safetensors_rejects_duplicate_json_fields() {
        let header = br#"{"x":{"dtype":"F32","dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bytes = Vec::new();
        let mut padded_header = header.to_vec();
        while (8 + padded_header.len()) % 8 != 0 {
            padded_header.push(b' ');
        }
        push_u64(&mut bytes, padded_header.len() as u64);
        bytes.extend_from_slice(&padded_header);
        bytes.extend_from_slice(&[0; 4]);
        assert!(safetensors_state_dict_from_bytes(&bytes).is_err());
    }

    #[test]
    fn optimizer_and_scheduler_state_round_trip() {
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "momentum.weight".to_owned(),
            Tensor::from_slice_f64(&[0.25, 0.5], [2]).unwrap(),
        );
        let optimizer = OptimizerState {
            name: "SGD".to_owned(),
            step: 9,
            learning_rate: 0.01,
            tensors,
            metadata: BTreeMap::from([("momentum".to_owned(), "0.9".to_owned())]),
        };
        let restored =
            optimizer_state_from_bytes(&optimizer_state_to_bytes(&optimizer).unwrap()).unwrap();
        assert_eq!(restored.name, "SGD");
        assert_eq!(restored.step, 9);
        assert_eq!(
            restored.tensors["momentum.weight"].as_f64_vec(),
            vec![0.25, 0.5]
        );

        let scheduler = SchedulerState {
            name: "StepLR".to_owned(),
            step: 4,
            learning_rate: 0.005,
            metadata: BTreeMap::from([("gamma".to_owned(), "0.5".to_owned())]),
        };
        let restored =
            scheduler_state_from_bytes(&scheduler_state_to_bytes(&scheduler).unwrap()).unwrap();
        assert_eq!(restored.name, "StepLR");
        assert_eq!(restored.step, 4);
        assert_eq!(restored.metadata["gamma"], "0.5");
    }

    #[test]
    fn strict_state_dict_validation_reports_mismatches() {
        let mut expected = BTreeMap::new();
        expected.insert(
            "weight".to_owned(),
            Tensor::from_slice_f64(&[1.0], [1]).unwrap(),
        );
        let mut actual = BTreeMap::new();
        actual.insert(
            "bias".to_owned(),
            Tensor::from_slice_f32(&[1.0], [1]).unwrap(),
        );
        let error = validate_state_dict(&expected, &actual).unwrap_err();
        assert!(error.message().contains("missing key: weight"));
        assert!(error.message().contains("unexpected key: bias"));
    }
}
