//! Neural-network modules, parameters, containers, and losses.
#![forbid(unsafe_code)]
#![allow(clippy::pedantic)]

use rustorch_core::{DType, Error, ErrorKind, Result, Scalar, TensorOptions};
use rustorch_tensor::Tensor;
use std::collections::BTreeMap;

/// A trainable parameter owned by a module.
#[derive(Debug, Clone)]
pub struct Parameter {
    value: Tensor,
}

impl Parameter {
    /// Creates a trainable parameter.
    pub fn new(value: Tensor) -> Result<Self> {
        let value = value.requires_grad_(true)?;
        Ok(Self { value })
    }

    /// Creates a parameter filled with a scalar.
    pub fn full(shape: &[usize], value: impl Into<Scalar>, dtype: DType) -> Result<Self> {
        let tensor =
            Tensor::full(shape, value, TensorOptions::with_dtype(dtype))?.requires_grad_(true)?;
        Ok(Self { value: tensor })
    }

    /// Returns the underlying tensor.
    pub fn value(&self) -> &Tensor {
        &self.value
    }

    /// Returns a mutable underlying tensor.
    pub fn value_mut(&mut self) -> &mut Tensor {
        &mut self.value
    }

    /// Clears the parameter gradient.
    pub fn zero_grad(&mut self) {
        self.value.zero_grad();
    }

    /// Sets an explicit parameter gradient for optimizer use.
    pub fn set_grad(&mut self, gradient: Tensor) -> Result<()> {
        self.value.set_grad(gradient)
    }

    /// Scales the accumulated gradient in place.
    pub fn scale_grad_(&mut self, scale: f64) -> Result<()> {
        self.value.scale_grad_(scale)
    }

    /// Clamps each accumulated gradient element.
    pub fn clamp_grad_(&mut self, min: f64, max: f64) -> Result<()> {
        self.value.clamp_grad_(min, max)
    }

    /// Sets requires-grad state.
    pub fn requires_grad(mut self, enabled: bool) -> Result<Self> {
        self.value = self.value.requires_grad_(enabled)?;
        Ok(self)
    }
}

/// A module can transform one tensor to another tensor.
pub trait Module {
    /// Runs the module forward pass.
    fn forward(&self, input: &Tensor) -> Result<Tensor>;

    /// Returns trainable parameters.
    fn parameters(&self) -> Vec<&Parameter> {
        Vec::new()
    }

    /// Returns mutable trainable parameters.
    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        Vec::new()
    }

    /// Returns trainable parameters keyed by their module-local names.
    fn named_parameters(&self) -> BTreeMap<String, &Parameter> {
        self.parameters()
            .into_iter()
            .enumerate()
            .map(|(index, parameter)| (index.to_string(), parameter))
            .collect()
    }

    /// Returns registered non-trainable buffers keyed by their module-local names.
    fn named_buffers(&self) -> BTreeMap<String, Tensor> {
        BTreeMap::new()
    }

    /// Exports module parameters to an in-memory state dict.
    fn state_dict(&self) -> BTreeMap<String, Tensor> {
        BTreeMap::new()
    }

    /// Loads parameters from an in-memory state dict.
    fn load_state_dict(&mut self, _state: &BTreeMap<String, Tensor>) -> Result<()> {
        Ok(())
    }

    /// Sets training mode.
    fn train(&mut self, _enabled: bool) {}

    /// Zeroes all module gradients.
    fn zero_grad(&mut self) {
        for parameter in self.parameters_mut() {
            parameter.zero_grad();
        }
    }
}

/// A linear transformation.
#[derive(Debug)]
pub struct Linear {
    weight: Parameter,
    bias: Option<Parameter>,
    training: bool,
}

impl Linear {
    /// Creates a linear layer.
    pub fn new(in_features: usize, out_features: usize, bias: bool) -> Result<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "linear feature sizes must be non-zero",
            ));
        }
        let weight = Parameter::full(
            &[out_features, in_features],
            Scalar::Float(0.0),
            DType::Float64,
        )?;
        let bias = if bias {
            Some(Parameter::full(
                &[out_features],
                Scalar::Float(0.0),
                DType::Float64,
            )?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            training: true,
        })
    }

    /// Sets all linear parameters to deterministic test values.
    pub fn initialize(&mut self, weight_value: f64, bias_value: f64) -> Result<()> {
        self.weight.value_mut().fill(weight_value)?;
        if let Some(bias) = &mut self.bias {
            bias.value_mut().fill(bias_value)?;
        }
        Ok(())
    }

    /// Returns the weight parameter.
    pub fn weight(&self) -> &Parameter {
        &self.weight
    }

    /// Returns the mutable weight parameter.
    pub fn weight_mut(&mut self) -> &mut Parameter {
        &mut self.weight
    }

    /// Returns the bias parameter.
    pub fn bias(&self) -> Option<&Parameter> {
        self.bias.as_ref()
    }

    /// Returns the mutable bias parameter.
    pub fn bias_mut(&mut self) -> Option<&mut Parameter> {
        self.bias.as_mut()
    }
}

impl Module for Linear {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if input.ndim() != 2 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "Linear currently requires a rank-2 input",
            ));
        }
        if input.shape().dims()[1] != self.weight.value().shape().dims()[1] {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "Linear input features do not match the weight",
            ));
        }
        let weight_t = self.weight.value().transpose(0, 1)?;
        let mut output = input.matmul(&weight_t)?;
        if let Some(bias) = &self.bias {
            output = output.add(bias.value())?;
        }
        Ok(output)
    }

    fn parameters(&self) -> Vec<&Parameter> {
        let mut result = vec![&self.weight];
        if let Some(bias) = &self.bias {
            result.push(bias);
        }
        result
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        let mut result = vec![&mut self.weight];
        if let Some(bias) = &mut self.bias {
            result.push(bias);
        }
        result
    }

    fn named_parameters(&self) -> BTreeMap<String, &Parameter> {
        let mut result = BTreeMap::new();
        result.insert("weight".to_owned(), &self.weight);
        if let Some(bias) = &self.bias {
            result.insert("bias".to_owned(), bias);
        }
        result
    }

    fn state_dict(&self) -> BTreeMap<String, Tensor> {
        let mut state = BTreeMap::new();
        state.insert("weight".to_owned(), self.weight.value().clone());
        if let Some(bias) = &self.bias {
            state.insert("bias".to_owned(), bias.value().clone());
        }
        state
    }

    fn load_state_dict(&mut self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        let weight = state
            .get("weight")
            .ok_or_else(|| Error::new(ErrorKind::Serialization, "missing Linear weight"))?;
        if weight.shape() != self.weight.value().shape() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "Linear weight shape mismatch",
            ));
        }
        self.weight.value = weight.clone().requires_grad_(true)?;
        if let Some(bias) = &mut self.bias {
            let bias_value = state
                .get("bias")
                .ok_or_else(|| Error::new(ErrorKind::Serialization, "missing Linear bias"))?;
            if bias_value.shape() != bias.value().shape() {
                return Err(Error::new(
                    ErrorKind::InvalidShape,
                    "Linear bias shape mismatch",
                ));
            }
            bias.value = bias_value.clone().requires_grad_(true)?;
        }
        Ok(())
    }

    fn train(&mut self, enabled: bool) {
        self.training = enabled;
    }
}

/// A sequential container.
pub struct Sequential {
    modules: Vec<Box<dyn Module>>,
    training: bool,
}

impl std::fmt::Debug for Sequential {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Sequential")
            .field("module_count", &self.modules.len())
            .field("training", &self.training)
            .finish()
    }
}

impl Sequential {
    /// Creates an empty sequential container.
    pub fn new() -> Self {
        Self {
            modules: Vec::new(),
            training: true,
        }
    }

    /// Adds a module.
    pub fn append(mut self, module: impl Module + 'static) -> Self {
        self.modules.push(Box::new(module));
        self
    }
}

impl Default for Sequential {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Sequential {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let mut output = input.clone();
        for module in &self.modules {
            output = module.forward(&output)?;
        }
        Ok(output)
    }

    fn parameters(&self) -> Vec<&Parameter> {
        let mut result = Vec::new();
        for module in &self.modules {
            result.extend(module.parameters());
        }
        result
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        let mut result = Vec::new();
        for module in &mut self.modules {
            result.extend(module.parameters_mut());
        }
        result
    }

    fn named_parameters(&self) -> BTreeMap<String, &Parameter> {
        let mut result = BTreeMap::new();
        for (index, module) in self.modules.iter().enumerate() {
            for (name, parameter) in module.named_parameters() {
                result.insert(format!("{index}.{name}"), parameter);
            }
        }
        result
    }

    fn named_buffers(&self) -> BTreeMap<String, Tensor> {
        let mut result = BTreeMap::new();
        for (index, module) in self.modules.iter().enumerate() {
            for (name, buffer) in module.named_buffers() {
                result.insert(format!("{index}.{name}"), buffer);
            }
        }
        result
    }

    fn state_dict(&self) -> BTreeMap<String, Tensor> {
        let mut result = BTreeMap::new();
        for (index, module) in self.modules.iter().enumerate() {
            for (name, tensor) in module.state_dict() {
                result.insert(format!("{index}.{name}"), tensor);
            }
        }
        result
    }

    fn load_state_dict(&mut self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        for (index, module) in self.modules.iter_mut().enumerate() {
            let prefix = format!("{index}.");
            let child_state = state
                .iter()
                .filter_map(|(name, tensor)| {
                    name.strip_prefix(&prefix)
                        .map(|local| (local.to_owned(), tensor.clone()))
                })
                .collect();
            module.load_state_dict(&child_state)?;
        }
        Ok(())
    }

    fn train(&mut self, enabled: bool) {
        self.training = enabled;
        for module in &mut self.modules {
            module.train(enabled);
        }
    }
}

/// An ordered collection of child modules with recursive parameter and state traversal.
pub struct ModuleList {
    modules: Vec<Box<dyn Module>>,
    training: bool,
}

impl std::fmt::Debug for ModuleList {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ModuleList")
            .field("module_count", &self.modules.len())
            .field("training", &self.training)
            .finish()
    }
}

impl ModuleList {
    /// Creates an empty module list.
    pub fn new() -> Self {
        Self {
            modules: Vec::new(),
            training: true,
        }
    }

    /// Appends a module and returns the list for builder-style construction.
    pub fn append(mut self, module: impl Module + 'static) -> Self {
        self.modules.push(Box::new(module));
        self
    }

    /// Adds a module to the list.
    pub fn push(&mut self, module: impl Module + 'static) {
        self.modules.push(Box::new(module));
    }

    /// Returns the number of child modules.
    pub fn len(&self) -> usize {
        self.modules.len()
    }

    /// Returns whether the list is empty.
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    /// Returns an indexed child module.
    pub fn get(&self, index: usize) -> Option<&dyn Module> {
        self.modules.get(index).map(Box::as_ref)
    }
}

impl Default for ModuleList {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for ModuleList {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let mut output = input.clone();
        for module in &self.modules {
            output = module.forward(&output)?;
        }
        Ok(output)
    }

    fn parameters(&self) -> Vec<&Parameter> {
        self.modules
            .iter()
            .flat_map(|module| module.parameters())
            .collect()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        self.modules
            .iter_mut()
            .flat_map(|module| module.parameters_mut())
            .collect()
    }

    fn named_parameters(&self) -> BTreeMap<String, &Parameter> {
        let mut result = BTreeMap::new();
        for (index, module) in self.modules.iter().enumerate() {
            for (name, parameter) in module.named_parameters() {
                result.insert(format!("{index}.{name}"), parameter);
            }
        }
        result
    }

    fn named_buffers(&self) -> BTreeMap<String, Tensor> {
        let mut result = BTreeMap::new();
        for (index, module) in self.modules.iter().enumerate() {
            for (name, buffer) in module.named_buffers() {
                result.insert(format!("{index}.{name}"), buffer);
            }
        }
        result
    }

    fn state_dict(&self) -> BTreeMap<String, Tensor> {
        let mut result = BTreeMap::new();
        for (index, module) in self.modules.iter().enumerate() {
            for (name, tensor) in module.state_dict() {
                result.insert(format!("{index}.{name}"), tensor);
            }
        }
        result
    }

    fn load_state_dict(&mut self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        for (index, module) in self.modules.iter_mut().enumerate() {
            let prefix = format!("{index}.");
            let child_state = state
                .iter()
                .filter_map(|(name, tensor)| {
                    name.strip_prefix(&prefix)
                        .map(|local| (local.to_owned(), tensor.clone()))
                })
                .collect();
            module.load_state_dict(&child_state)?;
        }
        Ok(())
    }

    fn train(&mut self, enabled: bool) {
        self.training = enabled;
        for module in &mut self.modules {
            module.train(enabled);
        }
    }
}

/// A lexically ordered collection of named child modules.
#[derive(Default)]
pub struct ModuleDict {
    modules: BTreeMap<String, Box<dyn Module>>,
}

impl std::fmt::Debug for ModuleDict {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ModuleDict")
            .field("keys", &self.modules.keys())
            .finish()
    }
}

impl ModuleDict {
    /// Creates an empty module dictionary.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts/replaces a named module.
    pub fn insert(
        &mut self,
        name: impl Into<String>,
        module: impl Module + 'static,
    ) -> Option<Box<dyn Module>> {
        self.modules.insert(name.into(), Box::new(module))
    }

    /// Gets a named child module.
    pub fn get(&self, name: &str) -> Option<&dyn Module> {
        self.modules.get(name).map(Box::as_ref)
    }

    /// Runs one named child module.
    pub fn forward(&self, name: &str, input: &Tensor) -> Result<Tensor> {
        self.get(name)
            .ok_or_else(|| Error::new(ErrorKind::InvalidShape, "ModuleDict key was not found"))?
            .forward(input)
    }

    /// Returns the number of child modules.
    pub fn len(&self) -> usize {
        self.modules.len()
    }

    /// Returns whether the dictionary is empty.
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    /// Returns all trainable parameters.
    pub fn parameters(&self) -> Vec<&Parameter> {
        self.modules
            .values()
            .flat_map(|module| module.parameters())
            .collect()
    }

    /// Returns mutable trainable parameters.
    pub fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        self.modules
            .values_mut()
            .flat_map(|module| module.parameters_mut())
            .collect()
    }

    /// Returns fully qualified parameter names.
    pub fn named_parameters(&self) -> BTreeMap<String, &Parameter> {
        let mut result = BTreeMap::new();
        for (key, module) in &self.modules {
            for (name, parameter) in module.named_parameters() {
                result.insert(format!("{key}.{name}"), parameter);
            }
        }
        result
    }

    /// Returns fully qualified buffer names.
    pub fn named_buffers(&self) -> BTreeMap<String, Tensor> {
        let mut result = BTreeMap::new();
        for (key, module) in &self.modules {
            for (name, buffer) in module.named_buffers() {
                result.insert(format!("{key}.{name}"), buffer);
            }
        }
        result
    }

    /// Exports child module state under fully qualified names.
    pub fn state_dict(&self) -> BTreeMap<String, Tensor> {
        let mut result = BTreeMap::new();
        for (key, module) in &self.modules {
            for (name, tensor) in module.state_dict() {
                result.insert(format!("{key}.{name}"), tensor);
            }
        }
        result
    }

    /// Loads child module state from fully qualified names.
    pub fn load_state_dict(&mut self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        for (key, module) in &mut self.modules {
            let prefix = format!("{key}.");
            let child_state = state
                .iter()
                .filter_map(|(name, tensor)| {
                    name.strip_prefix(&prefix)
                        .map(|local| (local.to_owned(), tensor.clone()))
                })
                .collect();
            module.load_state_dict(&child_state)?;
        }
        Ok(())
    }
}

/// ReLU activation.
#[derive(Debug, Clone, Copy)]
pub struct ReLU;

impl Module for ReLU {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.clamp(0.0, f64::MAX)
    }
}

/// Sigmoid activation.
#[derive(Debug, Clone, Copy)]
pub struct Sigmoid;

impl Module for Sigmoid {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let values: Vec<f64> = input
            .as_f64_vec()
            .iter()
            .map(|&value| {
                if value >= 0.0 {
                    1.0 / (1.0 + (-value).exp())
                } else {
                    value.exp() / (1.0 + value.exp())
                }
            })
            .collect();
        Tensor::from_slice_f64(&values, input.shape().dims())
    }
}

/// Mean squared error.
pub fn mse_loss(input: &Tensor, target: &Tensor) -> Result<Tensor> {
    input.mse_loss(target)
}

/// Mean absolute error.
pub fn l1_loss(input: &Tensor, target: &Tensor) -> Result<Tensor> {
    let difference = input.sub(target)?;
    let mut values = difference.as_f64_vec();
    for value in &mut values {
        *value = value.abs();
    }
    let tensor = Tensor::from_slice_f64(&values, difference.shape().dims())?;
    tensor.sum_tensor()?.mul_scalar(1.0 / tensor.numel() as f64)
}

/// Stable binary cross entropy with logits.
pub fn bce_with_logits_loss(input: &Tensor, target: &Tensor) -> Result<Tensor> {
    if input.shape() != target.shape() {
        return Err(Error::new(ErrorKind::InvalidShape, "BCE shapes must match"));
    }
    let mut values = Vec::with_capacity(input.numel());
    for (&logit, target) in input.as_f64_vec().iter().zip(target.as_f64_vec()) {
        let loss = if logit >= 0.0 {
            logit - logit * target + (1.0 + (-logit).exp()).ln()
        } else {
            (1.0 - target) * (-logit) + (1.0 + logit.exp()).ln()
        };
        values.push(loss);
    }
    let tensor = Tensor::from_slice_f64(&values, input.shape().dims())?;
    tensor.sum_tensor()?.mul_scalar(1.0 / tensor.numel() as f64)
}

/// Returns the current implementation status.
#[must_use]
pub fn status() -> rustorch_core::Status {
    rustorch_core::Status::Experimental
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_forward_and_parameters() {
        let mut linear = Linear::new(2, 1, true).unwrap();
        linear.initialize(1.0, 0.5).unwrap();
        let input = Tensor::from_slice_f64(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        let output = linear.forward(&input).unwrap();
        assert_eq!(output.as_f64_vec(), vec![3.5, 7.5]);
        assert_eq!(linear.parameters().len(), 2);
    }

    #[test]
    fn sequential_and_losses() {
        let model = Sequential::new()
            .append(Linear::new(2, 2, true).unwrap())
            .append(ReLU);
        let input = Tensor::from_slice_f64(&[1.0, -1.0], [1, 2]).unwrap();
        let output = model.forward(&input).unwrap();
        assert_eq!(output.shape().dims(), &[1, 2]);

        let target = Tensor::from_slice_f64(&[1.0, 1.0, 1.0, 1.0], [4]).unwrap();
        let prediction = Tensor::from_slice_f64(&[2.0, 2.0, 2.0, 2.0], [4]).unwrap();
        assert_eq!(
            mse_loss(&prediction, &target).unwrap().as_f64_vec(),
            vec![1.0]
        );
        assert_eq!(
            l1_loss(&prediction, &target).unwrap().as_f64_vec(),
            vec![1.0]
        );
    }

    #[test]
    fn containers_preserve_names_through_recursive_state_traversal() {
        let mut modules = ModuleDict::new();
        modules.insert(
            "encoder",
            ModuleList::new().append(Linear::new(2, 2, true).unwrap()),
        );
        assert_eq!(
            modules
                .named_parameters()
                .keys()
                .cloned()
                .collect::<Vec<_>>(),
            vec!["encoder.0.bias".to_owned(), "encoder.0.weight".to_owned()]
        );
        let state = modules.state_dict();
        assert!(state.contains_key("encoder.0.weight"));
        modules.load_state_dict(&state).unwrap();
    }

    #[test]
    fn sequential_state_dict_uses_child_names() {
        let mut model = Sequential::new().append(Linear::new(2, 1, true).unwrap());
        let state = model.state_dict();
        assert!(state.contains_key("0.weight"));
        assert!(state.contains_key("0.bias"));
        model.load_state_dict(&state).unwrap();
    }
}
