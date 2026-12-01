//! NumPy, text, and CSV I/O adapters.
#![forbid(unsafe_code)]
#![allow(clippy::pedantic)]

use rustorch_core::{DType, Error, ErrorKind, Result, Scalar, Shape, Status, TensorOptions};
use rustorch_tensor::Tensor;
use std::fs;
use std::path::Path;

/// I/O subsystem status.
#[must_use]
pub fn status() -> Status {
    Status::Experimental
}

fn io_error(error: impl ToString) -> Error {
    Error::new(ErrorKind::Io, error.to_string())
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

fn parse_shape(header: &str) -> Result<Vec<usize>> {
    let shape_marker = header.find("('shape':").or_else(|| header.find("'shape':"));
    let marker = shape_marker
        .ok_or_else(|| Error::new(ErrorKind::Serialization, "NumPy header has no shape"))?;
    let rest = &header[marker..];
    let open = rest
        .find('(')
        .ok_or_else(|| Error::new(ErrorKind::Serialization, "invalid NumPy shape"))?;
    let close = rest[open..]
        .find(')')
        .ok_or_else(|| Error::new(ErrorKind::Serialization, "invalid NumPy shape"))?;
    let inside = &rest[open + 1..open + close];
    if inside.trim().is_empty() {
        return Ok(Vec::new());
    }
    let mut dimensions = Vec::new();
    for value in inside.split(',') {
        let value = value.trim().trim_end_matches(',');
        if !value.is_empty() {
            dimensions.push(
                value
                    .parse::<usize>()
                    .map_err(|_| Error::new(ErrorKind::Serialization, "invalid NumPy dimension"))?,
            );
        }
    }
    if dimensions.is_empty() && inside.contains(',') {
        return Ok(Vec::new());
    }
    Ok(dimensions)
}

fn parse_npy_header(header: &str) -> Result<(DType, Vec<usize>)> {
    let descriptor = if header.contains("'descr': '<f8'") || header.contains("\"descr\": \"<f8\"") {
        "<f8"
    } else if header.contains("'descr': '<f4'") || header.contains("\"descr\": \"<f4\"") {
        "<f4"
    } else if header.contains("'descr': '<i8'") || header.contains("\"descr\": \"<i8\"") {
        "<i8"
    } else if header.contains("'descr': '<i4'") || header.contains("\"descr\": \"<i4\"") {
        "<i4"
    } else if header.contains("'descr': '<u1'") || header.contains("\"descr\": \"<u1\"") {
        "<u1"
    } else if header.contains("'descr': '|b1'") || header.contains("\"descr\": \"|b1\"") {
        "|b1"
    } else {
        return Err(Error::new(
            ErrorKind::UnsupportedDtype,
            "unsupported NumPy header descriptor",
        ));
    };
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
    let input = fs::read(path).map_err(io_error)?;
    if input.len() < 10 || &input[..6] != b"\x93NUMPY" {
        return Err(Error::new(ErrorKind::Serialization, "invalid NumPy magic"));
    }
    let major = input[6];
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
    if header_end > input.len() {
        return Err(Error::new(
            ErrorKind::Serialization,
            "truncated NumPy header",
        ));
    }
    let header = std::str::from_utf8(&input[header_start..header_end])
        .map_err(|_| Error::new(ErrorKind::Serialization, "invalid NumPy header UTF-8"))?;
    let (dtype, dimensions) = parse_npy_header(header)?;
    let shape = Shape::new(dimensions)?;
    let payload = &input[header_end..];
    let element_size = dtype.element_size();
    if payload.len() != shape.numel() * element_size {
        return Err(Error::new(
            ErrorKind::Serialization,
            "NumPy payload length mismatch",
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
    let text = fs::read_to_string(path).map_err(io_error)?;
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
    let text = fs::read_to_string(path).map_err(io_error)?;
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

    #[test]
    fn npy_round_trip() {
        let tensor = Tensor::from_slice_f64(&[1.0, 2.5, -3.0], [3]).unwrap();
        let path = std::env::temp_dir().join(format!("rustorch-phase5-{}.npy", std::process::id()));
        save_npy(&path, &tensor).unwrap();
        let restored = load_npy(&path).unwrap();
        assert_eq!(restored.shape(), tensor.shape());
        assert_eq!(restored.dtype(), DType::Float64);
        assert_eq!(restored.as_f64_vec(), tensor.as_f64_vec());
        let _ = fs::remove_file(path);
    }

    #[test]
    fn csv_quotes_and_lines() {
        let path = std::env::temp_dir().join(format!("rustorch-phase5-{}.csv", std::process::id()));
        fs::write(&path, "name,value\n\"Doe, Jane\",\"10\"\n").unwrap();
        let rows = read_csv(&path, ',').unwrap();
        assert_eq!(rows[1], vec!["Doe, Jane", "10"]);
        let _ = fs::remove_file(path);
    }
}
