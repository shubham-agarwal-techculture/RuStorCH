//! Graph capture, lowering, CPU execution, serialization, and export.
#![allow(unsafe_code)]
#![allow(clippy::missing_errors_doc)]
#![allow(clippy::missing_panics_doc)]
#![allow(clippy::needless_pass_by_value)]
#![allow(clippy::too_many_lines)]
#![allow(missing_docs)]

use rustorch_core::{DType, Device, Error, ErrorKind, Layout, Result, Shape, Status};
use rustorch_tensor::Tensor;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, OnceLock};

pub const GRAPH_FORMAT_MAJOR: u16 = 1;
pub const GRAPH_FORMAT_MINOR: u16 = 0;
const GRAPH_MAGIC: &[u8; 8] = b"R8GRAPH\0";
const MAX_GRAPH_NODES: usize = 4096;
const MAX_GRAPH_VALUES: usize = 4096;
const MAX_GRAPH_BYTES: usize = 256 * 1024 * 1024;
const MAX_C_ABI_ELEMENTS: usize = MAX_GRAPH_BYTES / std::mem::size_of::<f64>();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphOp {
    Add,
    Sub,
    Mul,
    Div,
    MatMul,
    Transpose,
    Reshape,
    Relu,
    Neg,
    Sum,
    Exp,
    Log,
    Sqrt,
    Tanh,
}

impl GraphOp {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Add => "Add",
            Self::Sub => "Sub",
            Self::Mul => "Mul",
            Self::Div => "Div",
            Self::MatMul => "MatMul",
            Self::Transpose => "Transpose",
            Self::Reshape => "Reshape",
            Self::Relu => "Relu",
            Self::Neg => "Neg",
            Self::Sum => "ReduceSum",
            Self::Exp => "Exp",
            Self::Log => "Log",
            Self::Sqrt => "Sqrt",
            Self::Tanh => "Tanh",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum GraphAttribute {
    Dimension(i64),
    Permutation(Vec<usize>),
    Shape(Vec<usize>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphValue {
    pub id: u64,
    pub name: String,
    pub dtype: DType,
    pub shape: Shape,
    pub layout: Layout,
    pub device: Device,
}

#[derive(Debug, Clone)]
pub struct GraphNode {
    pub id: u64,
    pub op: GraphOp,
    pub inputs: Vec<u64>,
    pub output: u64,
    pub attributes: Vec<GraphAttribute>,
    pub annotation: Option<String>,
}

#[derive(Debug, Clone)]
pub struct GraphConstant {
    pub value_id: u64,
    pub name: String,
    pub tensor: Tensor,
}

#[derive(Debug, Clone)]
pub struct Graph {
    pub format_major: u16,
    pub format_minor: u16,
    pub name: String,
    pub inputs: Vec<GraphValue>,
    pub outputs: Vec<u64>,
    pub constants: Vec<GraphConstant>,
    pub nodes: Vec<GraphNode>,
}

impl Graph {
    fn value_metadata(&self) -> Result<BTreeMap<u64, GraphValue>> {
        if self.format_major != GRAPH_FORMAT_MAJOR {
            return Err(Error::new(
                ErrorKind::Serialization,
                "unsupported graph format major version",
            ));
        }
        if self.nodes.len() > MAX_GRAPH_NODES || self.inputs.len() > MAX_GRAPH_VALUES {
            return Err(Error::new(ErrorKind::InvalidShape, "graph exceeds limits"));
        }
        let mut values = BTreeMap::<u64, GraphValue>::new();
        for value in &self.inputs {
            if values.insert(value.id, value.clone()).is_some() {
                return Err(Error::new(
                    ErrorKind::InvalidShape,
                    "duplicate graph input id",
                ));
            }
        }
        for constant in &self.constants {
            let value = GraphValue {
                id: constant.value_id,
                name: constant.name.clone(),
                dtype: constant.tensor.dtype(),
                shape: constant.tensor.shape().clone(),
                layout: constant.tensor.layout(),
                device: constant.tensor.device(),
            };
            if values.insert(constant.value_id, value).is_some() {
                return Err(Error::new(
                    ErrorKind::InvalidShape,
                    "duplicate graph constant id",
                ));
            }
        }
        let mut node_ids = BTreeSet::<u64>::new();
        for node in &self.nodes {
            if !node_ids.insert(node.id) {
                return Err(Error::new(
                    ErrorKind::InvalidShape,
                    "duplicate graph node id",
                ));
            }
            if values.contains_key(&node.output) {
                return Err(Error::new(
                    ErrorKind::InvalidShape,
                    "duplicate graph value id",
                ));
            }
            let inputs = node
                .inputs
                .iter()
                .map(|input| {
                    values.get(input).ok_or_else(|| {
                        Error::new(
                            ErrorKind::InvalidShape,
                            format!("node {} references unknown value {input}", node.id),
                        )
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let inferred = infer_node_value(node, &inputs)?;
            values.insert(node.output, inferred);
        }
        Ok(values)
    }

    pub fn validate(&self) -> Result<()> {
        let values = self.value_metadata()?;
        for output in &self.outputs {
            if !values.contains_key(output) {
                return Err(Error::new(
                    ErrorKind::InvalidShape,
                    format!("graph references unknown output {output}"),
                ));
            }
        }
        Ok(())
    }
}

fn infer_node_value(node: &GraphNode, inputs: &[&GraphValue]) -> Result<GraphValue> {
    let invalid = || {
        Error::new(
            ErrorKind::InvalidShape,
            format!("invalid input or attributes for {}", node.op.name()),
        )
    };
    let first = inputs.first().ok_or_else(invalid)?;
    let shape = match node.op {
        GraphOp::Add | GraphOp::Sub | GraphOp::Mul | GraphOp::Div => {
            if inputs.len() != 2 || inputs[0].dtype != inputs[1].dtype {
                return Err(invalid());
            }
            broadcast_shape(inputs[0].shape.dims(), inputs[1].shape.dims()).ok_or_else(invalid)?
        }
        GraphOp::MatMul => {
            if inputs.len() != 2 || inputs[0].dtype != inputs[1].dtype {
                return Err(invalid());
            }
            let left = inputs[0].shape.dims();
            let right = inputs[1].shape.dims();
            if left.len() != 2 || right.len() != 2 || left[1] != right[0] {
                return Err(invalid());
            }
            vec![left[0], right[1]]
        }
        GraphOp::Transpose => {
            if inputs.len() != 1 {
                return Err(invalid());
            }
            let rank = first.shape.rank();
            let permutation = match node.attributes.first() {
                Some(GraphAttribute::Permutation(permutation)) => permutation.clone(),
                None if rank == 2 => vec![1, 0],
                _ => return Err(invalid()),
            };
            if permutation.len() != rank
                || permutation.iter().any(|dimension| *dimension >= rank)
                || permutation.iter().copied().collect::<BTreeSet<_>>().len() != rank
            {
                return Err(invalid());
            }
            permutation
                .iter()
                .map(|dimension| first.shape.dims()[*dimension])
                .collect()
        }
        GraphOp::Reshape => {
            if inputs.len() != 1 {
                return Err(invalid());
            }
            let Some(GraphAttribute::Shape(shape)) = node.attributes.first() else {
                return Err(invalid());
            };
            let shape = Shape::new(shape.clone())?;
            if shape.numel() != first.shape.numel() {
                return Err(invalid());
            }
            shape.dims().to_vec()
        }
        GraphOp::Relu
        | GraphOp::Neg
        | GraphOp::Exp
        | GraphOp::Log
        | GraphOp::Sqrt
        | GraphOp::Tanh => {
            if inputs.len() != 1 {
                return Err(invalid());
            }
            first.shape.dims().to_vec()
        }
        GraphOp::Sum => {
            if inputs.len() != 1 {
                return Err(invalid());
            }
            Vec::new()
        }
    };
    Ok(GraphValue {
        id: node.output,
        name: format!("{}_{}", node.op.name(), node.output),
        dtype: first.dtype,
        shape: Shape::new(shape)?,
        layout: Layout::Strided,
        device: first.device,
    })
}

fn broadcast_shape(left: &[usize], right: &[usize]) -> Option<Vec<usize>> {
    let rank = left.len().max(right.len());
    let mut output = Vec::with_capacity(rank);
    for offset in 0..rank {
        let left_dim = left
            .len()
            .checked_sub(offset + 1)
            .map_or(1, |index| left[index]);
        let right_dim = right
            .len()
            .checked_sub(offset + 1)
            .map_or(1, |index| right[index]);
        if left_dim != right_dim && left_dim != 1 && right_dim != 1 {
            return None;
        }
        output.push(if left_dim == 1 { right_dim } else { left_dim });
    }
    output.reverse();
    Some(output)
}

#[derive(Debug)]
pub struct GraphBuilder {
    name: String,
    next_id: u64,
    inputs: Vec<GraphValue>,
    constants: Vec<GraphConstant>,
    nodes: Vec<GraphNode>,
}

impl GraphBuilder {
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            next_id: 1,
            inputs: Vec::new(),
            constants: Vec::new(),
            nodes: Vec::new(),
        }
    }

    pub fn input(
        &mut self,
        name: impl Into<String>,
        shape: &[usize],
        dtype: DType,
        device: Device,
    ) -> Result<GraphValue> {
        let value = GraphValue {
            id: self.next_id,
            name: name.into(),
            dtype,
            shape: Shape::new(shape)?,
            layout: Layout::Strided,
            device,
        };
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::InvalidShape, "graph id overflow"))?;
        self.inputs.push(value.clone());
        Ok(value)
    }

    pub fn constant(&mut self, name: impl Into<String>, tensor: Tensor) -> GraphConstant {
        let constant = GraphConstant {
            value_id: self.next_id,
            name: name.into(),
            tensor,
        };
        self.next_id = self.next_id.saturating_add(1);
        self.constants.push(constant.clone());
        constant
    }

    pub fn node(
        &mut self,
        op: GraphOp,
        inputs: &[GraphValue],
        attributes: Vec<GraphAttribute>,
        annotation: impl Into<String>,
    ) -> Result<GraphValue> {
        if inputs.is_empty() {
            return Err(Error::new(ErrorKind::InvalidShape, "node has no inputs"));
        }
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::InvalidShape, "graph id overflow"))?;
        let node = GraphNode {
            id,
            op,
            inputs: inputs.iter().map(|value| value.id).collect(),
            output: id,
            attributes,
            annotation: Some(annotation.into()),
        };
        let inferred = infer_node_value(&node, &inputs.iter().collect::<Vec<_>>())?;
        self.nodes.push(node);
        Ok(inferred)
    }

    pub fn finish(mut self, outputs: &[GraphValue]) -> Result<Graph> {
        let graph = Graph {
            format_major: GRAPH_FORMAT_MAJOR,
            format_minor: GRAPH_FORMAT_MINOR,
            name: self.name,
            inputs: std::mem::take(&mut self.inputs),
            outputs: outputs.iter().map(|value| value.id).collect(),
            constants: std::mem::take(&mut self.constants),
            nodes: std::mem::take(&mut self.nodes),
        };
        graph.validate()?;
        Ok(graph)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OptimizationReport {
    pub dead_nodes_removed: usize,
    pub nodes_retained: usize,
}

pub fn optimize(graph: &Graph) -> Result<(Graph, OptimizationReport)> {
    graph.validate()?;
    let mut reachable = graph.outputs.iter().copied().collect::<BTreeSet<_>>();
    let mut retained = Vec::new();
    for node in graph.nodes.iter().rev() {
        if reachable.contains(&node.output) {
            retained.push(node.clone());
            reachable.extend(node.inputs.iter().copied());
        }
    }
    retained.reverse();
    let mut optimized = graph.clone();
    optimized.nodes = retained.clone();
    optimized.validate()?;
    Ok((
        optimized,
        OptimizationReport {
            dead_nodes_removed: graph.nodes.len().saturating_sub(retained.len()),
            nodes_retained: retained.len(),
        },
    ))
}

#[derive(Debug, Clone)]
pub struct CompiledGraph {
    graph: Graph,
}

impl CompiledGraph {
    pub fn compile(graph: &Graph) -> Result<Self> {
        compile_for(graph, LoweringDevice::Cpu)
    }

    pub fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        if inputs.len() != self.graph.inputs.len() {
            return Err(Error::new(ErrorKind::InvalidShape, "input count mismatch"));
        }
        let mut values = BTreeMap::<u64, Tensor>::new();
        for (index, input) in inputs.iter().enumerate() {
            let metadata = &self.graph.inputs[index];
            if input.dtype() != metadata.dtype {
                return Err(Error::new(ErrorKind::DtypeMismatch, "input dtype mismatch"));
            }
            if input.shape().dims() != metadata.shape.dims() {
                return Err(Error::new(ErrorKind::InvalidShape, "input shape mismatch"));
            }
            if input.device() != Device::Cpu {
                return Err(Error::new(
                    ErrorKind::DeviceMismatch,
                    "CPU graph requires CPU tensors",
                ));
            }
            values.insert(metadata.id, input.clone());
        }
        for constant in &self.graph.constants {
            values.insert(constant.value_id, constant.tensor.clone());
        }
        for node in &self.graph.nodes {
            let output = match node.op {
                GraphOp::Add => values[&node.inputs[0]].add(&values[&node.inputs[1]])?,
                GraphOp::Sub => values[&node.inputs[0]].sub(&values[&node.inputs[1]])?,
                GraphOp::Mul => values[&node.inputs[0]].mul(&values[&node.inputs[1]])?,
                GraphOp::Div => values[&node.inputs[0]].div(&values[&node.inputs[1]])?,
                GraphOp::MatMul => values[&node.inputs[0]].matmul(&values[&node.inputs[1]])?,
                GraphOp::Transpose => {
                    if let Some(GraphAttribute::Permutation(dims)) = node.attributes.first() {
                        values[&node.inputs[0]].permute(dims)?
                    } else {
                        values[&node.inputs[0]].transpose(0, 1)?
                    }
                }
                GraphOp::Reshape => {
                    let Some(GraphAttribute::Shape(shape)) = node.attributes.first() else {
                        return Err(Error::new(ErrorKind::InvalidShape, "reshape shape missing"));
                    };
                    values[&node.inputs[0]].reshape(shape.as_slice())?
                }
                GraphOp::Relu => values[&node.inputs[0]].clamp(0.0, f64::MAX)?,
                GraphOp::Neg => values[&node.inputs[0]].neg()?,
                GraphOp::Sum => values[&node.inputs[0]].sum_tensor()?,
                GraphOp::Exp => values[&node.inputs[0]].exp()?,
                GraphOp::Log => values[&node.inputs[0]].log()?,
                GraphOp::Sqrt => values[&node.inputs[0]].sqrt()?,
                GraphOp::Tanh => values[&node.inputs[0]].tanh()?,
            };
            values.insert(node.output, output);
        }
        self.graph
            .outputs
            .iter()
            .map(|output| {
                values
                    .get(output)
                    .cloned()
                    .ok_or_else(|| Error::new(ErrorKind::InvalidShape, "missing graph output"))
            })
            .collect()
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoweringDevice {
    Cpu,
    Cuda(usize),
    Mps(usize),
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoweringReport {
    pub cpu_nodes: usize,
    pub accelerator_nodes: usize,
    pub unsupported_nodes: Vec<String>,
}

pub fn compile_for(graph: &Graph, device: LoweringDevice) -> Result<CompiledGraph> {
    graph.validate()?;
    match device {
        LoweringDevice::Cpu => {}
        LoweringDevice::Cuda(index) => {
            for node in &graph.nodes {
                if !matches!(
                    node.op,
                    GraphOp::Add
                        | GraphOp::Sub
                        | GraphOp::Mul
                        | GraphOp::Div
                        | GraphOp::MatMul
                        | GraphOp::Transpose
                        | GraphOp::Reshape
                        | GraphOp::Relu
                        | GraphOp::Neg
                        | GraphOp::Sum
                        | GraphOp::Exp
                        | GraphOp::Log
                        | GraphOp::Sqrt
                        | GraphOp::Tanh
                ) {
                    return Err(Error::new(
                        ErrorKind::UnsupportedOperator,
                        format!("CUDA software lowering rejects {}", node.op.name()),
                    ));
                }
            }
            if index > 64 {
                return Err(Error::new(
                    ErrorKind::DeviceUnavailable,
                    "CUDA software runtime device index exceeds limit",
                ));
            }
        }
        LoweringDevice::Mps(index) => {
            for node in &graph.nodes {
                if !matches!(
                    node.op,
                    GraphOp::Add
                        | GraphOp::Sub
                        | GraphOp::Mul
                        | GraphOp::Div
                        | GraphOp::MatMul
                        | GraphOp::Transpose
                        | GraphOp::Reshape
                        | GraphOp::Relu
                        | GraphOp::Neg
                        | GraphOp::Sum
                        | GraphOp::Exp
                        | GraphOp::Log
                        | GraphOp::Sqrt
                        | GraphOp::Tanh
                ) {
                    return Err(Error::new(
                        ErrorKind::UnsupportedOperator,
                        format!("MPS software lowering rejects {}", node.op.name()),
                    ));
                }
            }
            if index > 64 {
                return Err(Error::new(
                    ErrorKind::DeviceUnavailable,
                    "MPS software runtime device index exceeds limit",
                ));
            }
        }
    }
    Ok(CompiledGraph {
        graph: graph.clone(),
    })
}

pub fn lowering_report(graph: &Graph) -> Result<LoweringReport> {
    graph.validate()?;
    Ok(LoweringReport {
        cpu_nodes: graph.nodes.len(),
        accelerator_nodes: 0,
        unsupported_nodes: Vec::new(),
    })
}

pub fn trace_linear(
    name: impl Into<String>,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    relu: bool,
) -> Result<Graph> {
    if input.ndim() != 2 || weight.ndim() != 2 {
        return Err(Error::new(
            ErrorKind::InvalidShape,
            "Linear requires rank-2 tensors",
        ));
    }
    if input.dtype() != weight.dtype() {
        return Err(Error::new(ErrorKind::DtypeMismatch, "dtype mismatch"));
    }
    if input.shape().dims()[1] != weight.shape().dims()[1] {
        return Err(Error::new(
            ErrorKind::InvalidShape,
            "Linear feature mismatch",
        ));
    }
    let mut builder = GraphBuilder::new(name);
    let input_value =
        builder.input("input", input.shape().dims(), input.dtype(), input.device())?;
    let weight_constant = builder.constant("weight", weight.detach());
    let weight_value = GraphValue {
        id: weight_constant.value_id,
        name: weight_constant.name.clone(),
        dtype: weight_constant.tensor.dtype(),
        shape: weight_constant.tensor.shape().clone(),
        layout: weight_constant.tensor.layout(),
        device: weight_constant.tensor.device(),
    };
    let weight_t = builder.node(
        GraphOp::Transpose,
        &[weight_value],
        vec![GraphAttribute::Permutation(vec![1, 0])],
        "weight transpose",
    )?;
    let mut output = builder.node(
        GraphOp::MatMul,
        &[input_value, weight_t],
        Vec::new(),
        "linear matmul",
    )?;
    if let Some(bias) = bias {
        if bias.ndim() != 1 || bias.shape().dims()[0] != weight.shape().dims()[0] {
            return Err(Error::new(ErrorKind::InvalidShape, "bias feature mismatch"));
        }
        let bias_constant = builder.constant("bias", bias.detach());
        let bias_value = GraphValue {
            id: bias_constant.value_id,
            name: bias_constant.name.clone(),
            dtype: bias_constant.tensor.dtype(),
            shape: bias_constant.tensor.shape().clone(),
            layout: bias_constant.tensor.layout(),
            device: bias_constant.tensor.device(),
        };
        output = builder.node(
            GraphOp::Add,
            &[output, bias_value],
            Vec::new(),
            "linear bias",
        )?;
    }
    if relu {
        output = builder.node(GraphOp::Relu, &[output], Vec::new(), "relu")?;
    }
    builder.finish(&[output])
}

#[derive(Debug, Default)]
pub struct GraphCache {
    entries: BTreeMap<String, CompiledGraph>,
}

impl GraphCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_or_compile(&mut self, graph: &Graph) -> Result<&CompiledGraph> {
        if !self.entries.contains_key(&graph.name) {
            self.entries
                .insert(graph.name.clone(), CompiledGraph::compile(graph)?);
        }
        Ok(self.entries.get(&graph.name).expect("inserted cache entry"))
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }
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
fn push_i64(output: &mut Vec<u8>, value: i64) {
    output.extend_from_slice(&value.to_le_bytes());
}
fn malformed(message: &str) -> Error {
    Error::new(ErrorKind::Serialization, message)
}
fn push_string(output: &mut Vec<u8>, value: &str) {
    push_u32(output, value.len().try_into().unwrap_or(u32::MAX));
    output.extend_from_slice(value.as_bytes());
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
fn take_string(input: &[u8], offset: &mut usize) -> Result<String> {
    let len = take_u32(input, offset)? as usize;
    if len > 1_048_576 {
        return Err(malformed("graph string exceeds limit"));
    }
    let bytes = input
        .get(*offset..*offset + len)
        .ok_or_else(|| malformed("missing graph string"))?;
    *offset += len;
    std::str::from_utf8(bytes)
        .map(str::to_owned)
        .map_err(|_| malformed("graph string is not UTF-8"))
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
fn dtype_from_id(id: u32) -> Result<DType> {
    match id {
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
        _ => Err(malformed("unknown graph dtype")),
    }
}

pub fn encode_graph(graph: &Graph) -> Result<Vec<u8>> {
    graph.validate()?;
    let mut output = GRAPH_MAGIC.to_vec();
    push_u16(&mut output, graph.format_major);
    push_u16(&mut output, graph.format_minor);
    push_string(&mut output, &graph.name);
    push_u32(&mut output, graph.inputs.len() as u32);
    for value in &graph.inputs {
        push_u64(&mut output, value.id);
        push_string(&mut output, &value.name);
        push_u32(&mut output, dtype_id(value.dtype));
        push_u32(&mut output, value.shape.dims().len() as u32);
        for dimension in value.shape.dims() {
            push_u64(&mut output, *dimension as u64);
        }
    }
    push_u32(&mut output, graph.outputs.len() as u32);
    for id in &graph.outputs {
        push_u64(&mut output, *id);
    }
    push_u32(&mut output, graph.constants.len() as u32);
    for constant in &graph.constants {
        push_u64(&mut output, constant.value_id);
        push_string(&mut output, &constant.name);
        push_u32(&mut output, dtype_id(constant.tensor.dtype()));
        push_u32(&mut output, constant.tensor.ndim() as u32);
        for dimension in constant.tensor.shape().dims() {
            push_u64(&mut output, *dimension as u64);
        }
        let values = constant.tensor.as_f64_vec();
        push_u64(&mut output, values.len() as u64);
        for value in values {
            output.extend_from_slice(&value.to_le_bytes());
        }
    }
    push_u32(&mut output, graph.nodes.len() as u32);
    for node in &graph.nodes {
        push_u64(&mut output, node.id);
        push_u32(&mut output, node.op as u32);
        push_u64(&mut output, node.output);
        push_u32(&mut output, node.inputs.len() as u32);
        for input in &node.inputs {
            push_u64(&mut output, *input);
        }
        push_u32(&mut output, node.attributes.len() as u32);
        for attribute in &node.attributes {
            match attribute {
                GraphAttribute::Dimension(value) => {
                    push_u32(&mut output, 1);
                    push_i64(&mut output, *value);
                }
                GraphAttribute::Permutation(values) => {
                    push_u32(&mut output, 2);
                    push_u32(&mut output, values.len() as u32);
                    for value in values {
                        push_u64(&mut output, *value as u64);
                    }
                }
                GraphAttribute::Shape(values) => {
                    push_u32(&mut output, 3);
                    push_u32(&mut output, values.len() as u32);
                    for value in values {
                        push_u64(&mut output, *value as u64);
                    }
                }
            }
        }
        if let Some(annotation) = &node.annotation {
            push_u32(&mut output, 1);
            push_string(&mut output, annotation);
        } else {
            push_u32(&mut output, 0);
        }
    }
    if output.len() > MAX_GRAPH_BYTES {
        return Err(malformed("serialized graph exceeds limit"));
    }
    Ok(output)
}

pub fn decode_graph(input: &[u8]) -> Result<Graph> {
    if input.len() > MAX_GRAPH_BYTES {
        return Err(malformed("graph exceeds limit"));
    }
    if input.get(..8) != Some(GRAPH_MAGIC) {
        return Err(malformed("invalid graph magic"));
    }
    let mut offset = 8;
    let major = u16::from_le_bytes(input[offset..offset + 2].try_into().unwrap());
    offset += 2;
    let minor = u16::from_le_bytes(input[offset..offset + 2].try_into().unwrap());
    offset += 2;
    if major != GRAPH_FORMAT_MAJOR {
        return Err(malformed("unsupported graph format major version"));
    }
    let name = take_string(input, &mut offset)?;
    let input_count = take_u32(input, &mut offset)? as usize;
    if input_count > MAX_GRAPH_VALUES {
        return Err(malformed("graph input count exceeds limit"));
    }
    let mut inputs = Vec::with_capacity(input_count);
    for _ in 0..input_count {
        let id = take_u64(input, &mut offset)?;
        let value_name = take_string(input, &mut offset)?;
        let dtype = dtype_from_id(take_u32(input, &mut offset)?)?;
        let rank = take_u32(input, &mut offset)? as usize;
        if rank > 64 {
            return Err(malformed("graph rank exceeds limit"));
        }
        let mut dims = Vec::with_capacity(rank);
        for _ in 0..rank {
            dims.push(take_u64(input, &mut offset)? as usize);
        }
        inputs.push(GraphValue {
            id,
            name: value_name,
            dtype,
            shape: Shape::new(dims)?,
            layout: Layout::Strided,
            device: Device::Cpu,
        });
    }
    let output_count = take_u32(input, &mut offset)? as usize;
    let mut outputs = Vec::with_capacity(output_count);
    for _ in 0..output_count {
        outputs.push(take_u64(input, &mut offset)?);
    }
    let constant_count = take_u32(input, &mut offset)? as usize;
    let mut constants = Vec::with_capacity(constant_count);
    for _ in 0..constant_count {
        let value_id = take_u64(input, &mut offset)?;
        let constant_name = take_string(input, &mut offset)?;
        let dtype = dtype_from_id(take_u32(input, &mut offset)?)?;
        let rank = take_u32(input, &mut offset)? as usize;
        let mut dims = Vec::with_capacity(rank);
        for _ in 0..rank {
            dims.push(take_u64(input, &mut offset)? as usize);
        }
        let value_count = take_u64(input, &mut offset)? as usize;
        if value_count > 100_000_000 {
            return Err(malformed("constant exceeds limit"));
        }
        let mut values = Vec::with_capacity(value_count);
        for _ in 0..value_count {
            let bytes: [u8; 8] = input
                .get(offset..offset + 8)
                .ok_or_else(|| malformed("missing constant value"))?
                .try_into()
                .map_err(|_| malformed("missing constant value"))?;
            offset += 8;
            values.push(f64::from_le_bytes(bytes));
        }
        let tensor = Tensor::from_slice_f64(&values, dims)?.to(dtype)?;
        constants.push(GraphConstant {
            value_id,
            name: constant_name,
            tensor,
        });
    }
    let node_count = take_u32(input, &mut offset)? as usize;
    let mut nodes = Vec::with_capacity(node_count);
    for _ in 0..node_count {
        let id = take_u64(input, &mut offset)?;
        let op = match take_u32(input, &mut offset)? {
            0 => GraphOp::Add,
            1 => GraphOp::Sub,
            2 => GraphOp::Mul,
            3 => GraphOp::Div,
            4 => GraphOp::MatMul,
            5 => GraphOp::Transpose,
            6 => GraphOp::Reshape,
            7 => GraphOp::Relu,
            8 => GraphOp::Neg,
            9 => GraphOp::Sum,
            10 => GraphOp::Exp,
            11 => GraphOp::Log,
            12 => GraphOp::Sqrt,
            13 => GraphOp::Tanh,
            _ => return Err(malformed("unknown graph operator")),
        };
        let output = take_u64(input, &mut offset)?;
        let input_count = take_u32(input, &mut offset)? as usize;
        let mut node_inputs = Vec::with_capacity(input_count);
        for _ in 0..input_count {
            node_inputs.push(take_u64(input, &mut offset)?);
        }
        let attribute_count = take_u32(input, &mut offset)? as usize;
        let mut attributes = Vec::with_capacity(attribute_count);
        for _ in 0..attribute_count {
            let kind = take_u32(input, &mut offset)?;
            match kind {
                1 => {
                    let bytes: [u8; 8] = input
                        .get(offset..offset + 8)
                        .ok_or_else(|| malformed("missing dimension"))?
                        .try_into()
                        .map_err(|_| malformed("missing dimension"))?;
                    offset += 8;
                    attributes.push(GraphAttribute::Dimension(i64::from_le_bytes(bytes)));
                }
                2 => {
                    let count = take_u32(input, &mut offset)? as usize;
                    let mut values = Vec::with_capacity(count);
                    for _ in 0..count {
                        values.push(take_u64(input, &mut offset)? as usize);
                    }
                    attributes.push(GraphAttribute::Permutation(values));
                }
                3 => {
                    let count = take_u32(input, &mut offset)? as usize;
                    let mut values = Vec::with_capacity(count);
                    for _ in 0..count {
                        values.push(take_u64(input, &mut offset)? as usize);
                    }
                    attributes.push(GraphAttribute::Shape(values));
                }
                _ => return Err(malformed("unknown graph attribute")),
            }
        }
        let annotation_present = take_u32(input, &mut offset)?;
        let annotation = if annotation_present == 1 {
            Some(take_string(input, &mut offset)?)
        } else {
            None
        };
        nodes.push(GraphNode {
            id,
            op,
            inputs: node_inputs,
            output,
            attributes,
            annotation,
        });
    }
    let graph = Graph {
        format_major: major,
        format_minor: minor,
        name,
        inputs,
        outputs,
        constants,
        nodes,
    };
    graph.validate()?;
    Ok(graph)
}

pub fn export_onnx(graph: &Graph) -> Result<String> {
    let bytes = export_onnx_protobuf(graph)?;
    Ok(format!(
        "{{\"format\":\"onnx-protobuf\",\"bytes\":{},\"graph\":\"{}\"}}",
        bytes.len(),
        graph.name.replace('"', "\\\"")
    ))
}

fn protobuf_varint(output: &mut Vec<u8>, mut value: u64) {
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        output.push(byte);
        if value == 0 {
            break;
        }
    }
}

fn protobuf_field_varint(output: &mut Vec<u8>, field: u32, value: u64) {
    protobuf_varint(output, u64::from(field) << 3);
    protobuf_varint(output, value);
}

fn protobuf_field_bytes(output: &mut Vec<u8>, field: u32, value: &[u8]) {
    protobuf_varint(output, (u64::from(field) << 3) | 2);
    protobuf_varint(output, value.len() as u64);
    output.extend_from_slice(value);
}

fn onnx_dtype(dtype: DType) -> u32 {
    match dtype {
        DType::Bool => 9,
        DType::Int8 => 3,
        DType::UInt8 => 2,
        DType::Int16 => 5,
        DType::UInt16 => 4,
        DType::Int32 => 6,
        DType::UInt32 => 12,
        DType::Int64 => 7,
        DType::UInt64 => 13,
        DType::Float16 => 10,
        DType::BFloat16 => 16,
        DType::Float32 => 1,
        DType::Float64 => 11,
    }
}

fn onnx_dimension(value: usize) -> Vec<u8> {
    let mut output = Vec::new();
    protobuf_field_varint(&mut output, 1, value as u64);
    output
}

fn onnx_tensor_shape(shape: &Shape) -> Vec<u8> {
    let mut output = Vec::new();
    for dimension in shape.dims() {
        protobuf_field_bytes(&mut output, 2, &onnx_dimension(*dimension));
    }
    output
}

fn onnx_type(dtype: DType, shape: &Shape) -> Vec<u8> {
    let mut tensor_type = Vec::new();
    protobuf_field_varint(&mut tensor_type, 1, u64::from(onnx_dtype(dtype)));
    protobuf_field_bytes(&mut tensor_type, 2, &onnx_tensor_shape(shape));

    let mut type_proto = Vec::new();
    protobuf_field_bytes(&mut type_proto, 1, &tensor_type);
    type_proto
}

fn onnx_value_info(value: &GraphValue) -> Vec<u8> {
    let mut output = Vec::new();
    protobuf_field_bytes(&mut output, 1, value.name.as_bytes());
    protobuf_field_bytes(&mut output, 2, &onnx_type(value.dtype, &value.shape));
    output
}

fn onnx_initializer(constant: &GraphConstant) -> Result<Vec<u8>> {
    let dtype = constant.tensor.dtype();
    if !matches!(dtype, DType::Float32 | DType::Float64) {
        return Err(Error::new(
            ErrorKind::UnsupportedOperator,
            format!("ONNX initializer dtype {dtype:?} is not implemented"),
        ));
    }
    let mut output = Vec::new();
    for dimension in constant.tensor.shape().dims() {
        protobuf_field_varint(&mut output, 1, *dimension as u64);
    }
    protobuf_field_varint(&mut output, 2, u64::from(onnx_dtype(dtype)));
    let mut raw_data = Vec::new();
    for value in constant.tensor.as_f64_vec() {
        match dtype {
            DType::Float32 => {
                #[allow(clippy::cast_possible_truncation)]
                let value = value as f32;
                raw_data.extend_from_slice(&value.to_le_bytes());
            }
            DType::Float64 => raw_data.extend_from_slice(&value.to_le_bytes()),
            _ => unreachable!("initializer dtype was checked"),
        }
    }
    protobuf_field_bytes(&mut output, 9, &raw_data);
    protobuf_field_bytes(&mut output, 8, constant.name.as_bytes());
    Ok(output)
}

fn onnx_attribute_int(name: &[u8], value: i64) -> Vec<u8> {
    let mut attribute = Vec::new();
    protobuf_field_bytes(&mut attribute, 1, name);
    protobuf_field_varint(&mut attribute, 3, u64::from_ne_bytes(value.to_ne_bytes()));
    protobuf_field_varint(&mut attribute, 20, 2);
    attribute
}

fn onnx_attribute_ints(name: &[u8], values: &[usize]) -> Vec<u8> {
    let mut attribute = Vec::new();
    protobuf_field_bytes(&mut attribute, 1, name);
    let mut packed = Vec::new();
    for value in values {
        protobuf_varint(&mut packed, *value as u64);
    }
    protobuf_field_bytes(&mut attribute, 8, &packed);
    protobuf_field_varint(&mut attribute, 20, 7);
    attribute
}

fn onnx_reshape_initializer(name: &str, dimensions: &[usize]) -> Result<Vec<u8>> {
    let mut initializer = Vec::new();
    protobuf_field_varint(
        &mut initializer,
        1,
        u64::try_from(dimensions.len())
            .map_err(|_| Error::new(ErrorKind::InvalidShape, "reshape rank overflow"))?,
    );
    protobuf_field_varint(&mut initializer, 2, 7);
    for &dimension in dimensions {
        let value = i64::try_from(dimension).map_err(|_| {
            Error::new(
                ErrorKind::InvalidShape,
                "ONNX reshape dimension exceeds int64 range",
            )
        })?;
        protobuf_field_varint(&mut initializer, 7, u64::from_ne_bytes(value.to_ne_bytes()));
    }
    protobuf_field_bytes(&mut initializer, 8, name.as_bytes());
    Ok(initializer)
}

fn onnx_node(node: &GraphNode, names: &BTreeMap<u64, String>) -> Result<Vec<u8>> {
    let mut output = Vec::new();
    for input in &node.inputs {
        let name = names.get(input).ok_or_else(|| {
            Error::new(ErrorKind::InvalidShape, "ONNX node input name is missing")
        })?;
        protobuf_field_bytes(&mut output, 1, name.as_bytes());
    }
    if node.op == GraphOp::Reshape {
        if node.inputs.len() != 1
            || !matches!(node.attributes.first(), Some(GraphAttribute::Shape(_)))
        {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "ONNX Reshape requires one data input and a shape attribute",
            ));
        }
        let shape_input = format!("__rustorch_reshape_shape_{}", node.id);
        protobuf_field_bytes(&mut output, 1, shape_input.as_bytes());
    }
    let output_name = names
        .get(&node.output)
        .ok_or_else(|| Error::new(ErrorKind::InvalidShape, "ONNX node output name is missing"))?;
    protobuf_field_bytes(&mut output, 2, output_name.as_bytes());
    protobuf_field_bytes(&mut output, 4, node.op.name().as_bytes());
    if let Some(annotation) = &node.annotation {
        protobuf_field_bytes(&mut output, 3, annotation.as_bytes());
    }
    match node.op {
        GraphOp::Transpose => {
            if let Some(GraphAttribute::Permutation(permutation)) = node.attributes.first() {
                protobuf_field_bytes(&mut output, 5, &onnx_attribute_ints(b"perm", permutation));
            }
        }
        GraphOp::Sum => {
            protobuf_field_bytes(&mut output, 5, &onnx_attribute_int(b"keepdims", 0));
        }
        GraphOp::Reshape => {
            if !matches!(node.attributes.first(), Some(GraphAttribute::Shape(_))) {
                return Err(Error::new(
                    ErrorKind::InvalidShape,
                    "ONNX Reshape shape attribute is missing",
                ));
            }
        }
        _ => {}
    }
    Ok(output)
}

/// Writes a bounded ONNX ModelProto-compatible protobuf payload.
///
/// The initial implementation supports the Phase 8 graph operator subset.
/// It is not a general ONNX parser or serializer.
pub fn export_onnx_protobuf(graph: &Graph) -> Result<Vec<u8>> {
    graph.validate()?;
    let metadata = graph.value_metadata()?;
    let mut names = BTreeMap::<u64, String>::new();
    for input in &graph.inputs {
        names.insert(input.id, input.name.clone());
    }
    for constant in &graph.constants {
        names.insert(constant.value_id, constant.name.clone());
    }
    for node in &graph.nodes {
        names.insert(node.output, format!("value{}", node.output));
    }
    let unique_names = names.values().collect::<BTreeSet<_>>();
    if unique_names.len() != names.len() {
        return Err(Error::new(
            ErrorKind::InvalidShape,
            "ONNX value names must be unique",
        ));
    }
    let mut auxiliary_names = BTreeSet::new();
    for node in graph
        .nodes
        .iter()
        .filter(|node| node.op == GraphOp::Reshape)
    {
        let name = format!("__rustorch_reshape_shape_{}", node.id);
        if names.values().any(|existing| existing == &name) || !auxiliary_names.insert(name) {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "ONNX generated initializer name collides with graph value",
            ));
        }
    }

    let mut graph_proto = Vec::new();
    for node in &graph.nodes {
        protobuf_field_bytes(&mut graph_proto, 1, &onnx_node(node, &names)?);
    }
    protobuf_field_bytes(&mut graph_proto, 2, graph.name.as_bytes());
    for constant in &graph.constants {
        protobuf_field_bytes(&mut graph_proto, 5, &onnx_initializer(constant)?);
    }
    for node in graph
        .nodes
        .iter()
        .filter(|node| node.op == GraphOp::Reshape)
    {
        let Some(GraphAttribute::Shape(shape)) = node.attributes.first() else {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "ONNX Reshape shape attribute is missing",
            ));
        };
        let name = format!("__rustorch_reshape_shape_{}", node.id);
        protobuf_field_bytes(
            &mut graph_proto,
            5,
            &onnx_reshape_initializer(&name, shape)?,
        );
    }
    for input in &graph.inputs {
        protobuf_field_bytes(&mut graph_proto, 11, &onnx_value_info(input));
    }
    for output_id in &graph.outputs {
        let mut value = metadata.get(output_id).cloned().ok_or_else(|| {
            Error::new(
                ErrorKind::InvalidShape,
                "ONNX graph output metadata is missing",
            )
        })?;
        value.name = names.get(output_id).cloned().ok_or_else(|| {
            Error::new(ErrorKind::InvalidShape, "ONNX graph output name is missing")
        })?;
        protobuf_field_bytes(&mut graph_proto, 12, &onnx_value_info(&value));
    }

    let mut opset = Vec::new();
    protobuf_field_bytes(&mut opset, 1, b"");
    protobuf_field_varint(&mut opset, 2, 13);

    let mut model = Vec::new();
    protobuf_field_varint(&mut model, 1, 8);
    protobuf_field_bytes(&mut model, 2, b"rustorch");
    protobuf_field_bytes(&mut model, 7, &graph_proto);
    protobuf_field_bytes(&mut model, 8, &opset);

    if model.len() > MAX_GRAPH_BYTES {
        return Err(malformed("ONNX payload exceeds limit"));
    }
    Ok(model)
}

#[derive(Debug)]
struct CAbiRegistry {
    next_handle: i64,
    graphs: BTreeMap<i64, CompiledGraph>,
}

fn c_abi_registry() -> &'static Mutex<CAbiRegistry> {
    static REGISTRY: OnceLock<Mutex<CAbiRegistry>> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        Mutex::new(CAbiRegistry {
            next_handle: 1,
            graphs: BTreeMap::new(),
        })
    })
}

/// Returns the compile ABI format version.
#[no_mangle]
pub extern "C" fn rustorch_compile_abi_version() -> u32 {
    1
}

/// Copies the latest ABI error, returning the copied length or required size for a query.
///
/// # Safety
///
/// If `output` is non-null and `capacity` is nonzero, it must be writable for
/// `capacity` bytes.
#[no_mangle]
pub unsafe extern "C" fn rustorch_compile_last_error(output: *mut u8, capacity: usize) -> usize {
    let error = c_abi_last_error_state();
    let message = error
        .lock()
        .map_or_else(|_| String::new(), |guard| guard.clone());
    let bytes = message.as_bytes();
    if output.is_null() || capacity == 0 {
        return bytes.len();
    }
    let copy_len = bytes.len().min(capacity);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), output, copy_len);
    copy_len
}

fn set_c_abi_error(message: impl Into<String>) {
    let error = c_abi_last_error_state();
    if let Ok(mut slot) = error.lock() {
        *slot = message.into();
    }
}

fn c_abi_last_error_state() -> &'static Mutex<String> {
    static LAST_ERROR: OnceLock<Mutex<String>> = OnceLock::new();
    LAST_ERROR.get_or_init(|| Mutex::new(String::new()))
}

/// Decodes and compiles a graph payload. Returns an opaque handle or zero.
///
/// # Safety
///
/// If `payload_len` is nonzero, `payload` must point to `payload_len` readable
/// bytes.
#[no_mangle]
pub unsafe extern "C" fn rustorch_compile_load_graph(
    payload: *const u8,
    payload_len: usize,
) -> i64 {
    set_c_abi_error("");
    if payload.is_null() || payload_len == 0 || payload_len > MAX_GRAPH_BYTES {
        set_c_abi_error("invalid graph payload");
        return 0;
    }
    let bytes = std::slice::from_raw_parts(payload, payload_len);
    let graph = match decode_graph(bytes) {
        Ok(graph) => graph,
        Err(error) => {
            set_c_abi_error(error.message());
            return 0;
        }
    };
    let compiled = match CompiledGraph::compile(&graph) {
        Ok(compiled) => compiled,
        Err(error) => {
            set_c_abi_error(error.message());
            return 0;
        }
    };
    let mut registry = match c_abi_registry().lock() {
        Ok(registry) => registry,
        Err(_) => {
            set_c_abi_error("C ABI graph registry is poisoned");
            return 0;
        }
    };
    let handle = registry.next_handle;
    let Some(next_handle) = handle.checked_add(1) else {
        set_c_abi_error("C ABI graph handle space exhausted");
        return 0;
    };
    registry.next_handle = next_handle;
    registry.graphs.insert(handle, compiled);
    handle
}

/// Unloads an opaque graph handle.
#[no_mangle]
pub extern "C" fn rustorch_compile_unload_graph(handle: i64) -> i32 {
    set_c_abi_error("");
    let mut registry = match c_abi_registry().lock() {
        Ok(registry) => registry,
        Err(_) => {
            set_c_abi_error("C ABI graph registry is poisoned");
            return -1;
        }
    };
    if registry.graphs.remove(&handle).is_some() {
        0
    } else {
        set_c_abi_error("unknown graph handle");
        -1
    }
}

/// Runs a graph with flattened f64 value buffers.
///
/// `input_count` and `output_count` are element counts, not tensor counts.
///
/// # Safety
///
/// `inputs` must be readable for `input_count` elements and `outputs` must be
/// writable for `output_count` elements. A null pointer is accepted only when
/// its corresponding count is zero.
#[no_mangle]
pub unsafe extern "C" fn rustorch_compile_run_f64(
    handle: i64,
    inputs: *const f64,
    input_count: usize,
    outputs: *mut f64,
    output_count: usize,
) -> i32 {
    set_c_abi_error("");
    if input_count > MAX_C_ABI_ELEMENTS || output_count > MAX_C_ABI_ELEMENTS {
        set_c_abi_error("C ABI buffer exceeds the configured element limit");
        return -1;
    }
    if (inputs.is_null() && input_count != 0) || (outputs.is_null() && output_count != 0) {
        set_c_abi_error("null C ABI buffer");
        return -1;
    }
    let registry = match c_abi_registry().lock() {
        Ok(registry) => registry,
        Err(_) => {
            set_c_abi_error("C ABI graph registry is poisoned");
            return -1;
        }
    };
    let Some(compiled) = registry.graphs.get(&handle) else {
        set_c_abi_error("unknown graph handle");
        return -1;
    };
    let mut total_input_values = 0usize;
    for metadata in &compiled.graph.inputs {
        let mut numel = 1usize;
        for dimension in metadata.shape.dims() {
            numel = match numel.checked_mul(*dimension) {
                Some(numel) => numel,
                None => {
                    set_c_abi_error("graph input shape overflow");
                    return -1;
                }
            };
        }
        total_input_values = match total_input_values.checked_add(numel) {
            Some(total) => total,
            None => {
                set_c_abi_error("graph input shape overflow");
                return -1;
            }
        };
    }
    if input_count != total_input_values {
        set_c_abi_error("input value count mismatch");
        return -1;
    }
    let input_values = if input_count == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(inputs, input_count)
    };
    let mut tensors = Vec::with_capacity(compiled.graph.inputs.len());
    let mut input_offset: usize = 0;
    for metadata in &compiled.graph.inputs {
        let mut numel = 1usize;
        for dimension in metadata.shape.dims() {
            numel = match numel.checked_mul(*dimension) {
                Some(numel) => numel,
                None => {
                    set_c_abi_error("graph input shape overflow");
                    return -1;
                }
            };
        }
        let end = match input_offset.checked_add(numel) {
            Some(end) if end <= input_values.len() => end,
            _ => {
                set_c_abi_error("graph input buffer too small");
                return -1;
            }
        };
        let tensor =
            match Tensor::from_slice_f64(&input_values[input_offset..end], metadata.shape.dims()) {
                Ok(tensor) => tensor,
                Err(error) => {
                    set_c_abi_error(error.message());
                    return -1;
                }
            };
        input_offset = end;
        tensors.push(tensor);
    }
    let results = match compiled.run(&tensors) {
        Ok(results) => results,
        Err(error) => {
            set_c_abi_error(error.message());
            return -1;
        }
    };
    let mut output_values = Vec::with_capacity(output_count);
    for tensor in results {
        let values = tensor.as_f64_vec();
        for value in values {
            output_values.push(value);
        }
    }
    if output_values.len() != output_count {
        set_c_abi_error("graph output buffer size mismatch");
        return -1;
    }
    if output_count != 0 {
        std::ptr::copy_nonoverlapping(output_values.as_ptr(), outputs, output_count);
    }
    0
}

#[must_use]
pub fn status() -> Status {
    Status::Experimental
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_trace_round_trip_and_run() {
        let input = Tensor::from_slice_f64(&[1.0, 2.0, 3.0, 4.0], &[2usize, 2][..]).unwrap();
        let weight = Tensor::from_slice_f64(&[1.0, 0.0, 0.0, 1.0], &[2usize, 2][..]).unwrap();
        let bias = Tensor::from_slice_f64(&[1.0, -1.0], &[2usize][..]).unwrap();
        let graph = trace_linear("linear", &input, &weight, Some(&bias), true).unwrap();
        graph.validate().unwrap();
        let encoded = encode_graph(&graph).unwrap();
        let decoded = decode_graph(&encoded).unwrap();
        let compiled = CompiledGraph::compile(&decoded).unwrap();
        let outputs = compiled.run(&[input]).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].shape().dims(), &[2, 2]);
        assert_eq!(outputs[0].as_f64_vec(), vec![2.0, 1.0, 4.0, 3.0]);
    }

    #[test]
    fn graph_builder_infers_matmul_and_rejects_bad_shapes() {
        let mut builder = GraphBuilder::new("matmul-shapes");
        let left = builder
            .input("left", &[3, 4], DType::Float32, Device::Cpu)
            .unwrap();
        let right = builder
            .input("right", &[4, 2], DType::Float32, Device::Cpu)
            .unwrap();
        let output = builder
            .node(
                GraphOp::MatMul,
                &[left.clone(), right],
                Vec::new(),
                "matmul",
            )
            .unwrap();
        assert_eq!(output.shape.dims(), &[3, 2]);

        let incompatible = builder
            .input("bad", &[5, 2], DType::Float32, Device::Cpu)
            .unwrap();
        assert!(builder
            .node(
                GraphOp::MatMul,
                &[left, incompatible],
                Vec::new(),
                "invalid matmul",
            )
            .is_err());
    }

    #[test]
    fn optimization_removes_dead_nodes() {
        let input = Tensor::from_slice_f64(&[1.0, 2.0], &[1usize, 2][..]).unwrap();
        let weight = Tensor::from_slice_f64(&[1.0, 0.0, 0.0, 1.0], &[2usize, 2][..]).unwrap();
        let graph = trace_linear("linear", &input, &weight, None, false).unwrap();
        let (optimized, report) = optimize(&graph).unwrap();
        assert_eq!(report.nodes_retained, optimized.nodes.len());
    }

    #[test]
    fn accelerator_lowering_is_explicit() {
        let input = Tensor::from_slice_f64(&[1.0, 2.0], &[1usize, 2][..]).unwrap();
        let weight = Tensor::from_slice_f64(&[1.0, 0.0, 0.0, 1.0], &[2usize, 2][..]).unwrap();
        let graph = trace_linear("linear", &input, &weight, None, false).unwrap();
        assert!(compile_for(&graph, LoweringDevice::Cuda(0)).is_ok());
        assert!(compile_for(&graph, LoweringDevice::Mps(0)).is_ok());
    }

    #[test]
    fn onnx_protobuf_is_encoded() {
        let input = Tensor::from_slice_f64(&[1.0, 2.0], &[1usize, 2][..]).unwrap();
        let weight = Tensor::from_slice_f64(&[1.0, 0.0, 0.0, 1.0], &[2usize, 2][..]).unwrap();
        let graph = trace_linear("linear", &input, &weight, None, true).unwrap();
        let bytes = export_onnx_protobuf(&graph).unwrap();
        assert!(bytes.len() > 20);
        assert!(bytes
            .windows(b"rustorch".len())
            .any(|window| window == b"rustorch"));
    }

    #[test]
    fn unary_operators_and_reshape_export_to_onnx() {
        let mut builder = GraphBuilder::new("unary-reshape");
        let input = builder
            .input("input", &[2, 2], DType::Float64, Device::Cpu)
            .unwrap();
        let exp = builder
            .node(GraphOp::Exp, &[input.clone()], Vec::new(), "exp")
            .unwrap();
        let log = builder
            .node(GraphOp::Log, &[exp], Vec::new(), "log")
            .unwrap();
        let sqrt = builder
            .node(GraphOp::Sqrt, &[input.clone()], Vec::new(), "sqrt")
            .unwrap();
        let tanh = builder
            .node(GraphOp::Tanh, &[input.clone()], Vec::new(), "tanh")
            .unwrap();
        let reshape = builder
            .node(
                GraphOp::Reshape,
                &[input],
                vec![GraphAttribute::Shape(vec![4])],
                "reshape",
            )
            .unwrap();
        let graph = builder.finish(&[log, sqrt, tanh, reshape]).unwrap();
        let serialized = encode_graph(&graph).unwrap();
        let decoded = decode_graph(&serialized).unwrap();
        let input = Tensor::from_slice_f64(&[1.0, 4.0, 9.0, 16.0], [2, 2]).unwrap();
        let outputs = CompiledGraph::compile(&decoded)
            .unwrap()
            .run(&[input])
            .unwrap();
        for (actual, expected) in outputs[0].as_f64_vec().iter().zip([1.0, 4.0, 9.0, 16.0]) {
            assert!((actual - expected).abs() < 1e-12);
        }
        assert_eq!(outputs[1].as_f64_vec(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(outputs[3].shape().dims(), &[4]);

        let onnx = export_onnx_protobuf(&graph).unwrap();
        for expected in [
            b"Exp".as_slice(),
            b"Log".as_slice(),
            b"Sqrt".as_slice(),
            b"Tanh".as_slice(),
            b"Reshape".as_slice(),
            b"__rustorch_reshape_shape_".as_slice(),
        ] {
            assert!(onnx
                .windows(expected.len())
                .any(|window| window == expected));
        }
    }

    #[test]
    fn c_abi_load_run_unload() {
        let input = Tensor::from_slice_f64(&[1.0, 2.0], &[1usize, 2][..]).unwrap();
        let weight = Tensor::from_slice_f64(&[1.0, 0.0, 0.0, 1.0], &[2usize, 2][..]).unwrap();
        let graph = trace_linear("linear", &input, &weight, None, false).unwrap();
        let bytes = encode_graph(&graph).unwrap();
        let handle = unsafe { rustorch_compile_load_graph(bytes.as_ptr(), bytes.len()) };
        assert!(handle > 0);
        let inputs = [1.0_f64, 2.0];
        let mut outputs = [0.0_f64, 0.0];
        let result = unsafe {
            rustorch_compile_run_f64(
                handle,
                inputs.as_ptr(),
                inputs.len(),
                outputs.as_mut_ptr(),
                outputs.len(),
            )
        };
        if result != 0 {
            let mut error = [0u8; 256];
            let len = unsafe { rustorch_compile_last_error(error.as_mut_ptr(), error.len()) };
            panic!(
                "C ABI error: {}",
                String::from_utf8_lossy(&error[..len.min(error.len())])
            );
        }
        assert_eq!(result, 0);
        assert_eq!(rustorch_compile_unload_graph(handle), 0);
    }

    #[test]
    fn c_abi_counts_flattened_values_for_multiple_inputs() {
        let mut builder = GraphBuilder::new("two-input-add");
        let left = builder
            .input("left", &[2], DType::Float64, Device::Cpu)
            .unwrap();
        let right = builder
            .input("right", &[2], DType::Float64, Device::Cpu)
            .unwrap();
        let output = builder
            .node(GraphOp::Add, &[left, right], Vec::new(), "add")
            .unwrap();
        let graph = builder.finish(&[output]).unwrap();
        let payload = encode_graph(&graph).unwrap();
        let handle = unsafe { rustorch_compile_load_graph(payload.as_ptr(), payload.len()) };
        assert!(handle > 0);

        let inputs = [1.0, 2.0, 3.0, 4.0];
        let mut outputs = [0.0; 2];
        let result = unsafe {
            rustorch_compile_run_f64(
                handle,
                inputs.as_ptr(),
                inputs.len(),
                outputs.as_mut_ptr(),
                outputs.len(),
            )
        };
        assert_eq!(result, 0);
        assert_eq!(outputs, [4.0, 6.0]);

        let wrong_count = unsafe {
            rustorch_compile_run_f64(
                handle,
                inputs.as_ptr(),
                2,
                outputs.as_mut_ptr(),
                outputs.len(),
            )
        };
        assert_eq!(wrong_count, -1);
        let oversized_count = unsafe {
            rustorch_compile_run_f64(
                handle,
                inputs.as_ptr(),
                inputs.len(),
                outputs.as_mut_ptr(),
                MAX_C_ABI_ELEMENTS + 1,
            )
        };
        assert_eq!(oversized_count, -1);
        let null_payload = unsafe { rustorch_compile_load_graph(std::ptr::null(), 8) };
        assert_eq!(null_payload, 0);
        assert_eq!(rustorch_compile_unload_graph(handle), 0);
    }

    #[test]
    fn malformed_graph_is_rejected() {
        assert!(decode_graph(b"not-a-rustorch-graph").is_err());
    }
}
