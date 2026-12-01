//! Safe tensor, state-dict, and checkpoint serialization.
#![forbid(unsafe_code)]
#![allow(clippy::pedantic)]

use rustorch_core::{DType, Error, ErrorKind, Result, Shape, Status, TensorOptions};
use rustorch_tensor::Tensor;
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::Path;

const TENSOR_MAGIC: &[u8; 8] = b"RUSTOR5\0";
const CHECKPOINT_MAGIC: &[u8; 8] = b"RCHK5\0\0\0";
const FORMAT_MAJOR: u16 = 1;
const FORMAT_MINOR: u16 = 0;
const MAX_ENTRIES: usize = 4096;
const MAX_TENSOR_ELEMENTS: usize = 100_000_000;
const MAX_FORMAT_BYTES: usize = 512 * 1024 * 1024;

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
    let bytes: [u8; 2] = input
        .get(*offset..*offset + 2)
        .ok_or_else(|| malformed("missing u16"))?
        .try_into()
        .map_err(|_| malformed("missing u16"))?;
    *offset += 2;
    Ok(u16::from_le_bytes(bytes))
}

fn take_u32(input: &[u8], offset: &mut usize) -> Result<u32> {
    let bytes: [u8; 4] = input
        .get(*offset..*offset + 4)
        .ok_or_else(|| malformed("missing u32"))?
        .try_into()
        .map_err(|_| malformed("missing u32"))?;
    *offset += 4;
    Ok(u32::from_le_bytes(bytes))
}

fn take_u64(input: &[u8], offset: &mut usize) -> Result<u64> {
    let bytes: [u8; 8] = input
        .get(*offset..*offset + 8)
        .ok_or_else(|| malformed("missing u64"))?
        .try_into()
        .map_err(|_| malformed("missing u64"))?;
    *offset += 8;
    Ok(u64::from_le_bytes(bytes))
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
    if tensor.numel() > MAX_TENSOR_ELEMENTS {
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
    let name_bytes = input
        .get(*offset..*offset + name_len)
        .ok_or_else(|| malformed("missing tensor name"))?;
    *offset += name_len;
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
        let dimension = take_u64(input, offset)? as usize;
        dimensions.push(dimension);
    }
    let stride_count = take_u32(input, offset)? as usize;
    if stride_count != rank {
        return Err(malformed("tensor stride rank mismatch"));
    }
    let mut strides = Vec::with_capacity(rank);
    for _ in 0..rank {
        strides.push(take_u64(input, offset)? as usize);
    }
    let numel = take_u64(input, offset)? as usize;
    if numel > MAX_TENSOR_ELEMENTS {
        return Err(malformed("tensor exceeds serialization element limit"));
    }
    let payload_len = take_u64(input, offset)? as usize;
    if payload_len != numel * 8 {
        return Err(malformed("tensor payload length mismatch"));
    }
    let checksum = take_u32(input, offset)?;
    let payload = input
        .get(*offset..*offset + payload_len)
        .ok_or_else(|| malformed("truncated tensor payload"))?;
    *offset += payload_len;
    if crc32(payload) != checksum {
        return Err(malformed("tensor checksum mismatch"));
    }
    let shape = Shape::new(dimensions)?;
    if shape.numel() != numel {
        return Err(malformed("tensor shape element count mismatch"));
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
    let contiguous = rustorch_core::Strides::contiguous(&shape);
    if strides != contiguous.values() {
        return Err(malformed("only contiguous tensor strides are supported"));
    }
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
    let _minor = take_u16(input, &mut offset)?;
    if take_u32(input, &mut offset)? != 1 {
        return Err(malformed("tensor package must contain one tensor"));
    }
    let (_, tensor) = decode_tensor(input, &mut offset)?;
    Ok(tensor)
}

/// Saves one tensor atomically.
pub fn save_tensor(path: impl AsRef<Path>, tensor: &Tensor) -> Result<()> {
    atomic_write(path.as_ref(), &tensor_to_bytes(tensor)?)
}

/// Loads one tensor with format validation.
pub fn load_tensor(path: impl AsRef<Path>) -> Result<Tensor> {
    let input = fs::read(path).map_err(|error| Error::new(ErrorKind::Io, error.to_string()))?;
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
        output.extend_from_slice(&encode_tensor(name, tensor)?);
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
    let _minor = take_u16(input, &mut offset)?;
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
    let input = fs::read(path).map_err(|error| Error::new(ErrorKind::Io, error.to_string()))?;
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
        push_u32(&mut output, key_bytes.len() as u32);
        output.extend_from_slice(key_bytes);
        push_u32(&mut output, value_bytes.len() as u32);
        output.extend_from_slice(value_bytes);
    }
    output.extend_from_slice(&state_bytes);
    let package_checksum = crc32(&output);
    push_u32(&mut output, package_checksum);
    atomic_write(path.as_ref(), &output)
}

/// Loads a checkpoint with checksums and metadata limits.
pub fn load_checkpoint(path: impl AsRef<Path>) -> Result<Checkpoint> {
    let input = fs::read(path).map_err(|error| Error::new(ErrorKind::Io, error.to_string()))?;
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
    let _minor = take_u16(&input, &mut offset)?;
    let checksum_offset = input.len() - 4;
    let package_checksum = take_u32(&input[checksum_offset..], &mut 0usize)?;
    if package_checksum != crc32(&input[..checksum_offset]) {
        return Err(malformed("checkpoint package checksum mismatch"));
    }
    let state_len = take_u64(&input, &mut offset)? as usize;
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
        let key_bytes = input
            .get(offset..offset + key_len)
            .ok_or_else(|| malformed("truncated checkpoint key"))?;
        offset += key_len;
        let key = std::str::from_utf8(key_bytes)
            .map_err(|_| malformed("checkpoint key is not UTF-8"))?
            .to_owned();
        let value_len = take_u32(&input, &mut offset)? as usize;
        if value_len > 1_048_576 {
            return Err(malformed("checkpoint value exceeds limit"));
        }
        let value_bytes = input
            .get(offset..offset + value_len)
            .ok_or_else(|| malformed("truncated checkpoint value"))?;
        offset += value_len;
        let value = std::str::from_utf8(value_bytes)
            .map_err(|_| malformed("checkpoint value is not UTF-8"))?
            .to_owned();
        if metadata.insert(key.clone(), value).is_some() {
            return Err(malformed("duplicate checkpoint metadata key"));
        }
    }
    if offset + state_len != checksum_offset {
        return Err(malformed("checkpoint state length mismatch"));
    }
    let state_bytes = &input[offset..offset + state_len];
    if crc32(state_bytes) != state_checksum {
        return Err(malformed("checkpoint state checksum mismatch"));
    }
    let state = state_dict_from_bytes(state_bytes)?;
    Ok(Checkpoint { state, metadata })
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
        let dir = std::env::temp_dir();
        let path = dir.join(format!("rustorch-phase5-{}.chk", std::process::id()));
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
