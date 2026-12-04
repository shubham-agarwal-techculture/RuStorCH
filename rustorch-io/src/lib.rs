//! NumPy, text, and CSV I/O adapters.
#![forbid(unsafe_code)]
#![allow(clippy::pedantic)]

use rustorch_core::{DType, Error, ErrorKind, Result, Scalar, Shape, Status, TensorOptions};
use rustorch_tensor::Tensor;
use std::fs;
use std::io::Read;
use std::path::Path;

const MAX_IO_BYTES: usize = 512 * 1024 * 1024;
const MAX_NPY_HEADER_BYTES: usize = 1_048_576;

/// I/O subsystem status.
#[must_use]
pub fn status() -> Status {
    Status::Experimental
}

fn io_error(error: impl ToString) -> Error {
    Error::new(ErrorKind::Io, error.to_string())
}

fn read_limited(path: impl AsRef<Path>) -> Result<Vec<u8>> {
    let file = fs::File::open(path).map_err(io_error)?;
    let mut input = Vec::new();
    file.take(MAX_IO_BYTES as u64 + 1)
        .read_to_end(&mut input)
        .map_err(io_error)?;
    if input.len() > MAX_IO_BYTES {
        return Err(Error::new(
            ErrorKind::Serialization,
            "input exceeds I/O size limit",
        ));
    }
    Ok(input)
}

fn validate_dimensions(dimensions: &[usize]) -> Result<()> {
    let mut stride = 1usize;
    for &dimension in dimensions.iter().rev() {
        stride = stride
            .checked_mul(dimension)
            .filter(|value| *value <= 100_000_000)
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Serialization,
                    "NumPy dimensions exceed element limit",
                )
            })?;
    }
    Ok(())
}

fn dtype_npy(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::UInt8 => Ok("<u1"),
        DType::Int32 => Ok("<i4"),
        DType::Int64 => Ok("<i8"),
        DType::Float32 => Ok("<f4"),
        DType::Float64 => Ok("<f8"),
        DType::Bool => Ok("|b1"),
        _ => Err(Error::new(
            ErrorKind::UnsupportedDtype,
            "NumPy adapter supports bool, u8, i32, i64, f32, and f64",
        )),
    }
}

fn dtype_from_npy(descriptor: &str) -> Result<DType> {
    match descriptor {
        "|b1" | "<b1" => Ok(DType::Bool),
        "<u1" | "|u1" => Ok(DType::UInt8),
        "<i4" => Ok(DType::Int32),
        "<i8" => Ok(DType::Int64),
        "<f4" => Ok(DType::Float32),
        "<f8" => Ok(DType::Float64),
        _ => Err(Error::new(
            ErrorKind::UnsupportedDtype,
            "unsupported NumPy dtype",
        )),
    }
}

fn header_field_value<'a>(header: &'a str, field: &str) -> Result<&'a str> {
    let single = format!("'{field}'");
    let double = format!("\"{field}\"");
    let positions = [single.as_str(), double.as_str()]
        .iter()
        .flat_map(|marker| header.match_indices(marker).map(|(index, _)| index))
        .collect::<Vec<_>>();
    if positions.len() != 1 {
        return Err(Error::new(
            ErrorKind::Serialization,
            "NumPy header field is missing or duplicated",
        ));
    }
    let after_key = &header[positions[0] + field.len() + 2..];
    let after_space = after_key.trim_start();
    let value = after_space
        .strip_prefix(':')
        .ok_or_else(|| Error::new(ErrorKind::Serialization, "invalid NumPy header field"))?;
    Ok(value.trim_start())
}

fn parse_fortran_order(header: &str) -> Result<bool> {
    let value = header_field_value(header, "fortran_order")?;
    if let Some(after_false) = value.strip_prefix("False") {
        if after_false.chars().next().map_or(true, |character| {
            character.is_whitespace() || character == ',' || character == '}'
        }) {
            return Ok(false);
        }
    }
    if let Some(after_true) = value.strip_prefix("True") {
        if after_true.chars().next().map_or(true, |character| {
            character.is_whitespace() || character == ',' || character == '}'
        }) {
            return Ok(true);
        }
    }
    Err(Error::new(
        ErrorKind::Serialization,
        "invalid NumPy fortran_order field",
    ))
}

fn parse_shape(header: &str) -> Result<Vec<usize>> {
    let rest = header_field_value(header, "shape")?;
    let tuple = rest
        .strip_prefix('(')
        .ok_or_else(|| Error::new(ErrorKind::Serialization, "invalid NumPy shape"))?;
    let close = tuple
        .find(')')
        .ok_or_else(|| Error::new(ErrorKind::Serialization, "invalid NumPy shape"))?;
    let trailing = tuple[close + 1..].trim_start();
    if !trailing.starts_with(',') && !trailing.starts_with('}') {
        return Err(Error::new(ErrorKind::Serialization, "invalid NumPy shape"));
    }
    let inside = &tuple[..close];
    if inside.trim().is_empty() {
        return Ok(Vec::new());
    }
    let mut dimensions = Vec::new();
    let values = inside.split(',').collect::<Vec<_>>();
    for (index, value) in values.iter().enumerate() {
        let value = value.trim();
        if value.is_empty() {
            if index + 1 == values.len() && index > 0 {
                continue;
            }
            return Err(Error::new(
                ErrorKind::Serialization,
                "invalid NumPy dimension",
            ));
        }
        dimensions.push(
            value
                .parse::<usize>()
                .map_err(|_| Error::new(ErrorKind::Serialization, "invalid NumPy dimension"))?,
        );
    }
    Ok(dimensions)
}

fn parse_npy_header(header: &str) -> Result<(DType, Vec<usize>)> {
    let value = header_field_value(header, "descr")?;
    let quote = value.chars().next().ok_or_else(|| {
        Error::new(
            ErrorKind::UnsupportedDtype,
            "unsupported NumPy header descriptor",
        )
    })?;
    if quote != '\'' && quote != '"' {
        return Err(Error::new(
            ErrorKind::UnsupportedDtype,
            "unsupported NumPy header descriptor",
        ));
    }
    let end = value[1..].find(quote).ok_or_else(|| {
        Error::new(
            ErrorKind::UnsupportedDtype,
            "unsupported NumPy header descriptor",
        )
    })?;
    let trailing = value[end + 2..].trim_start();
    if !trailing.starts_with(',') && !trailing.starts_with('}') {
        return Err(Error::new(
            ErrorKind::UnsupportedDtype,
            "invalid NumPy header descriptor",
        ));
    }
    let descriptor = &value[1..end + 1];
    Ok((dtype_from_npy(descriptor)?, parse_shape(header)?))
}

fn tensor_payload(tensor: &Tensor) -> Result<Vec<u8>> {
    let mut output = Vec::with_capacity(tensor.nbytes());
    match tensor.dtype() {
        DType::Bool => {
            for value in tensor.as_f64_vec() {
                output.push(u8::from(value != 0.0));
            }
        }
        DType::UInt8 => {
            for value in tensor.as_f64_vec() {
                output.push(value as u8);
            }
        }
        DType::Int32 => {
            for value in tensor.as_f64_vec() {
                output.extend_from_slice(&(value as i32).to_le_bytes());
            }
        }
        DType::Int64 => {
            for value in tensor.as_f64_vec() {
                output.extend_from_slice(&(value as i64).to_le_bytes());
            }
        }
        DType::Float32 => {
            for value in tensor.as_f64_vec() {
                output.extend_from_slice(&(value as f32).to_le_bytes());
            }
        }
        DType::Float64 => {
            for value in tensor.as_f64_vec() {
                output.extend_from_slice(&value.to_le_bytes());
            }
        }
        _ => {
            return Err(Error::new(
                ErrorKind::UnsupportedDtype,
                "unsupported NumPy tensor dtype",
            ))
        }
    }
    Ok(output)
}

/// Saves a tensor in NumPy `.npy` format.
pub fn save_npy(path: impl AsRef<Path>, tensor: &Tensor) -> Result<()> {
    if !tensor.is_contiguous() {
        return Err(Error::new(
            ErrorKind::InvalidStride,
            "NumPy export requires contiguous tensor",
        ));
    }
    let descriptor = dtype_npy(tensor.dtype())?;
    if tensor.nbytes() > MAX_IO_BYTES {
        return Err(Error::new(
            ErrorKind::Serialization,
            "NumPy output exceeds size limit",
        ));
    }
    let shape = tensor.shape().dims();
    let shape_text = if shape.is_empty() {
        "()".to_owned()
    } else if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        let values = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        format!("({values})")
    };
    let header_text =
        format!("{{'descr': '{descriptor}', 'fortran_order': False, 'shape': {shape_text}, }}\n");
    let mut header = header_text.as_bytes().to_vec();
    let padding = (16 - ((10 + header.len()) % 16)) % 16;
    header.resize(header.len() + padding, b' ');
    header.push(b'\n');
    let mut output = vec![0x93];
    output.extend_from_slice(b"NUMPY");
    output.extend_from_slice(&1u8.to_le_bytes());
    output.extend_from_slice(&0u8.to_le_bytes());
    output.extend_from_slice(&(header.len() as u16).to_le_bytes());
    output.extend_from_slice(&header);
    output.extend_from_slice(&tensor_payload(tensor)?);
    fs::write(path, output).map_err(io_error)
}

/// Loads a tensor from NumPy `.npy` format.
pub fn load_npy(path: impl AsRef<Path>) -> Result<Tensor> {
    let input = read_limited(path)?;
    if input.len() < 10 || &input[..6] != b"\x93NUMPY" {
        return Err(Error::new(ErrorKind::Serialization, "invalid NumPy magic"));
    }
    let major = input[6];
    if input[7] != 0 {
        return Err(Error::new(
            ErrorKind::Serialization,
            "unsupported NumPy minor version",
        ));
    }
    let header_len = if major == 1 {
        u16::from_le_bytes([input[8], input[9]]) as usize
    } else if major == 2 {
        if input.len() < 12 {
            return Err(Error::new(
                ErrorKind::Serialization,
                "truncated NumPy header",
            ));
        }
        u32::from_le_bytes([input[8], input[9], input[10], input[11]]) as usize
    } else {
        return Err(Error::new(
            ErrorKind::Serialization,
            "unsupported NumPy format version",
        ));
    };
    let header_start: usize = if major == 1 { 10 } else { 12 };
    let header_end = header_start
        .checked_add(header_len)
        .ok_or_else(|| Error::new(ErrorKind::Serialization, "NumPy header overflow"))?;
    if header_len > MAX_NPY_HEADER_BYTES || header_end > input.len() {
        return Err(Error::new(
            ErrorKind::Serialization,
            "NumPy header exceeds limit or is truncated",
        ));
    }
    let header = std::str::from_utf8(&input[header_start..header_end])
        .map_err(|_| Error::new(ErrorKind::Serialization, "invalid NumPy header UTF-8"))?;
    let (dtype, dimensions) = parse_npy_header(header)?;
    if parse_fortran_order(header)? {
        return Err(Error::new(
            ErrorKind::Serialization,
            "Fortran-ordered NumPy arrays are unsupported",
        ));
    }
    if dimensions.len() > 64 || dimensions.iter().any(|dimension| *dimension > 100_000_000) {
        return Err(Error::new(
            ErrorKind::Serialization,
            "NumPy dimension exceeds element limit",
        ));
    }
    validate_dimensions(&dimensions)?;
    let shape = Shape::new(dimensions)?;
    let payload = &input[header_end..];
    let element_size = dtype.element_size();
    let expected_payload = shape
        .numel()
        .checked_mul(element_size)
        .ok_or_else(|| Error::new(ErrorKind::Serialization, "NumPy payload size overflow"))?;
    if expected_payload > MAX_IO_BYTES || payload.len() != expected_payload {
        return Err(Error::new(
            ErrorKind::Serialization,
            "NumPy payload length mismatch",
        ));
    }
    if dtype == DType::Bool && payload.iter().any(|value| *value > 1) {
        return Err(Error::new(
            ErrorKind::Serialization,
            "invalid NumPy boolean payload",
        ));
    }
    let mut tensor = Tensor::full(shape, Scalar::Float(0.0), TensorOptions::with_dtype(dtype))?;
    let mut index = 0usize;
    tensor.map_f64_(|_| {
        let value = match dtype {
            DType::Bool => f64::from(payload[index] != 0),
            DType::UInt8 => f64::from(payload[index]),
            DType::Int32 => {
                i32::from_le_bytes(payload[index..index + 4].try_into().unwrap_or([0; 4])) as f64
            }
            DType::Int64 => {
                i64::from_le_bytes(payload[index..index + 8].try_into().unwrap_or([0; 8])) as f64
            }
            DType::Float32 => {
                f32::from_le_bytes(payload[index..index + 4].try_into().unwrap_or([0; 4])) as f64
            }
            DType::Float64 => {
                f64::from_le_bytes(payload[index..index + 8].try_into().unwrap_or([0; 8]))
            }
            _ => 0.0,
        };
        index += element_size;
        value
    })?;
    Ok(tensor)
}

/// Reads a UTF-8 text file line by line.
pub fn read_lines(path: impl AsRef<Path>) -> Result<Vec<String>> {
    let text = String::from_utf8(read_limited(path)?)
        .map_err(|error| Error::new(ErrorKind::Serialization, error.to_string()))?;
    Ok(text.lines().map(ToOwned::to_owned).collect())
}

/// Reads a simple CSV file into string rows.
pub fn read_csv(path: impl AsRef<Path>, delimiter: char) -> Result<Vec<Vec<String>>> {
    if delimiter == '"' {
        return Err(Error::new(
            ErrorKind::InvalidIndex,
            "CSV delimiter cannot be a quote",
        ));
    }
    let text = String::from_utf8(read_limited(path)?)
        .map_err(|error| Error::new(ErrorKind::Serialization, error.to_string()))?;
    let mut rows = Vec::new();
    for line in text.lines() {
        let mut row = Vec::new();
        let mut field = String::new();
        let mut quoted = false;
        let mut chars = line.chars().peekable();
        while let Some(character) = chars.next() {
            if character == '"' {
                if quoted && chars.peek() == Some(&'"') {
                    field.push('"');
                    chars.next();
                } else {
                    quoted = !quoted;
                }
            } else if character == delimiter && !quoted {
                row.push(field);
                field = String::new();
            } else {
                field.push(character);
            }
        }
        if quoted {
            return Err(Error::new(
                ErrorKind::Serialization,
                "unterminated CSV quote",
            ));
        }
        row.push(field);
        rows.push(row);
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_path(extension: &str) -> std::path::PathBuf {
        let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("target");
        fs::create_dir_all(&directory).unwrap();
        directory.join(format!(
            "rustorch-io-test-{}.{}",
            std::process::id(),
            extension
        ))
    }

    #[test]
    fn npy_round_trip() {
        let tensor = Tensor::from_slice_f64(&[1.0, 2.5, -3.0], [3]).unwrap();
        let path = test_path("npy");
        save_npy(&path, &tensor).unwrap();
        let restored = load_npy(&path).unwrap();
        assert_eq!(restored.shape(), tensor.shape());
        assert_eq!(restored.dtype(), DType::Float64);
        assert_eq!(restored.as_f64_vec(), tensor.as_f64_vec());
        let _ = fs::remove_file(path);
    }

    #[test]
    fn npy_loader_rejects_fortran_order() {
        let tensor = Tensor::from_slice_f64(&[1.0, 2.0], [2]).unwrap();
        let path = test_path("bad-npy");
        save_npy(&path, &tensor).unwrap();
        let mut bytes = fs::read(&path).unwrap();
        let marker = b"'fortran_order': False";
        let position = bytes
            .windows(marker.len())
            .position(|window| window == marker)
            .unwrap();
        bytes[position + marker.len() - 5] = b'T';
        fs::write(&path, bytes).unwrap();
        assert!(load_npy(&path).is_err());
        let _ = fs::remove_file(path);
    }

    #[test]
    fn npy_loader_rejects_truncated_payload() {
        let tensor = Tensor::from_slice_f32(&[1.0, 2.0], [2]).unwrap();
        let path = test_path("truncated-npy");
        save_npy(&path, &tensor).unwrap();
        let mut bytes = fs::read(&path).unwrap();
        bytes.pop();
        fs::write(&path, bytes).unwrap();
        assert!(load_npy(&path).is_err());
        let _ = fs::remove_file(path);
    }

    #[test]
    fn csv_quotes_and_lines() {
        let path = test_path("csv");
        fs::write(&path, "name,value\n\"Doe, Jane\",\"10\"\n").unwrap();
        let rows = read_csv(&path, ',').unwrap();
        assert_eq!(rows[1], vec!["Doe, Jane", "10"]);
        let _ = fs::remove_file(path);
    }
}
