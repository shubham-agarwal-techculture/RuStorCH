//! Export a small matrix multiply and ReLU graph as ONNX.

use rustorch_compile::{export_onnx_protobuf, GraphAttribute, GraphBuilder, GraphOp, GraphValue};
use rustorch_core::{DType, Device, Layout};
use rustorch_tensor::Tensor;
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("provide an output .onnx path")?;
    let mut builder = GraphBuilder::new("linear-relu");
    let input = builder.input("input", &[1, 2], DType::Float64, Device::Cpu)?;
    let weight = builder.constant(
        "weight",
        Tensor::from_slice_f64(&[1.0, 0.0, 0.0, 1.0], &[2usize, 2][..])?,
    );
    let weight_value = GraphValue {
        id: weight.value_id,
        name: weight.name,
        dtype: weight.tensor.dtype(),
        shape: weight.tensor.shape().clone(),
        layout: Layout::Strided,
        device: Device::Cpu,
    };
    let transposed = builder.node(
        GraphOp::Transpose,
        &[weight_value],
        vec![GraphAttribute::Permutation(vec![1, 0])],
        "transpose weight",
    )?;
    let product = builder.node(GraphOp::MatMul, &[input, transposed], Vec::new(), "linear")?;
    let output = builder.node(GraphOp::Relu, &[product], Vec::new(), "relu")?;
    let graph = builder.finish(&[output])?;
    fs::write(path, export_onnx_protobuf(&graph)?)?;
    Ok(())
}
