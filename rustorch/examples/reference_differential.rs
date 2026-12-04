//! Emit deterministic tensor outputs for the pinned PyTorch differential job.

use rustorch::Tensor;

fn tensor_json(tensor: &Tensor) -> String {
    let shape = tensor
        .shape()
        .dims()
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let values = tensor
        .as_f64_vec()
        .iter()
        .map(|value| format!("{value:.12}"))
        .collect::<Vec<_>>()
        .join(",");
    format!("{{\"shape\":[{shape}],\"values\":[{values}]}}")
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let left = Tensor::from_slice_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2usize, 3][..])?;
    let right = Tensor::from_slice_f64(&[2.0, 0.0, 1.0, 2.0, 3.0, 4.0], &[3usize, 2][..])?;
    let addend = Tensor::from_slice_f64(&[1.0, 2.0, 3.0], &[3usize][..])?;

    let results = [
        ("matmul", left.matmul(&right)?),
        ("add", left.add(&addend)?),
        ("sum_dim", left.sum_dim(0, false)?),
        ("softmax", left.softmax(1)?),
    ];
    let payload = results
        .iter()
        .map(|(name, tensor)| format!("\"{name}\":{}", tensor_json(tensor)))
        .collect::<Vec<_>>()
        .join(",");
    println!("{{{payload}}}");
    Ok(())
}
