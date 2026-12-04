//! Optimizers and learning-rate schedulers.
#![forbid(unsafe_code)]
#![allow(clippy::pedantic)]

use rustorch_core::{Error, ErrorKind, Result};
use rustorch_nn::Parameter;

/// Common optimizer interface.
pub trait Optimizer {
    /// Applies one parameter update.
    fn step(&mut self, parameters: &mut [Parameter]) -> Result<()>;
    /// Returns the current learning rate.
    fn learning_rate(&self) -> f64;
    /// Sets the learning rate.
    fn set_learning_rate(&mut self, learning_rate: f64);
}

/// Overrides optimizer settings for an explicit subset of a parameter slice.
#[derive(Debug, Clone, PartialEq)]
pub struct ParameterGroup {
    /// Indices into the slice passed to [`Optimizer::step`].
    pub parameter_indices: Vec<usize>,
    /// Optional per-group learning rate.
    pub learning_rate: Option<f64>,
    /// Optional per-group weight decay.
    pub weight_decay: Option<f64>,
}

impl ParameterGroup {
    /// Creates a parameter group with an explicit learning rate and decay.
    pub fn new(
        parameter_indices: impl Into<Vec<usize>>,
        learning_rate: Option<f64>,
        weight_decay: Option<f64>,
    ) -> Result<Self> {
        for value in [learning_rate, weight_decay].into_iter().flatten() {
            if !value.is_finite() || value < 0.0 {
                return Err(invalid(
                    "parameter group settings must be finite and non-negative",
                ));
            }
        }
        Ok(Self {
            parameter_indices: parameter_indices.into(),
            learning_rate,
            weight_decay,
        })
    }
}

fn invalid(message: &str) -> Error {
    Error::new(ErrorKind::InvalidShape, message)
}

fn group_settings(
    groups: &[ParameterGroup],
    count: usize,
    default_lr: f64,
    default_decay: f64,
) -> Result<Vec<(f64, f64)>> {
    let mut settings = vec![(default_lr, default_decay); count];
    let mut assigned = vec![false; count];
    for group in groups {
        for value in [group.learning_rate, group.weight_decay]
            .into_iter()
            .flatten()
        {
            if !value.is_finite() || value < 0.0 {
                return Err(invalid(
                    "parameter group settings must be finite and non-negative",
                ));
            }
        }
        for &index in &group.parameter_indices {
            if index >= count || assigned[index] {
                return Err(invalid(
                    "parameter groups contain an invalid or repeated index",
                ));
            }
            assigned[index] = true;
            settings[index] = (
                group.learning_rate.unwrap_or(default_lr),
                group.weight_decay.unwrap_or(default_decay),
            );
        }
    }
    Ok(settings)
}

fn clip_gradients(parameters: &mut [Parameter], limit: f64, norm_type: f64) -> Result<f64> {
    if !limit.is_finite() || limit < 0.0 || !norm_type.is_finite() || norm_type <= 0.0 {
        return Err(invalid("gradient clipping limit and norm must be valid"));
    }
    let mut sum = 0.0;
    let mut maximum = 0.0_f64;
    for parameter in parameters.iter() {
        if let Some(gradient) = parameter.value().grad() {
            for value in gradient.as_f64_vec() {
                if !value.is_finite() {
                    return Err(invalid("cannot clip a non-finite gradient"));
                }
                if norm_type.is_infinite() {
                    maximum = maximum.max(value.abs());
                } else {
                    sum += value.abs().powf(norm_type);
                }
            }
        }
    }
    let norm = if norm_type.is_infinite() {
        maximum
    } else {
        sum.powf(1.0 / norm_type)
    };
    if norm > limit && norm > 0.0 {
        let scale = limit / (norm + 1e-6);
        for parameter in parameters {
            parameter.scale_grad_(scale)?;
        }
    }
    Ok(norm)
}

/// Clips the global gradient norm and returns the norm before clipping.
pub fn clip_grad_norm_(parameters: &mut [Parameter], max_norm: f64) -> Result<f64> {
    clip_gradients(parameters, max_norm, 2.0)
}

/// Clips each gradient element by value.
pub fn clip_grad_value_(parameters: &mut [Parameter], max_value: f64) -> Result<()> {
    if !max_value.is_finite() || max_value < 0.0 {
        return Err(invalid(
            "gradient clipping value must be finite and non-negative",
        ));
    }
    for parameter in parameters {
        parameter.clamp_grad_(-max_value, max_value)?;
    }
    Ok(())
}

/// Serializable-by-clone snapshot of SGD configuration and momentum buffers.
#[derive(Debug, Clone, PartialEq)]
pub struct SgdStateDict {
    /// Base learning rate.
    pub learning_rate: f64,
    /// Momentum coefficient.
    pub momentum: f64,
    /// Coupled weight decay coefficient.
    pub weight_decay: f64,
    /// Per-parameter momentum buffers.
    pub velocities: Vec<Vec<f64>>,
    /// Per-parameter settings.
    pub parameter_groups: Vec<ParameterGroup>,
}

/// Stochastic gradient descent.
#[derive(Debug, Clone)]
pub struct SGD {
    learning_rate: f64,
    momentum: f64,
    weight_decay: f64,
    velocities: Vec<Vec<f64>>,
    parameter_groups: Vec<ParameterGroup>,
}

impl SGD {
    /// Creates SGD.
    pub fn new(learning_rate: f64) -> Result<Self> {
        if !learning_rate.is_finite() || learning_rate < 0.0 {
            return Err(invalid("SGD learning rate must be finite and non-negative"));
        }
        Ok(Self {
            learning_rate,
            momentum: 0.0,
            weight_decay: 0.0,
            velocities: Vec::new(),
            parameter_groups: Vec::new(),
        })
    }

    /// Enables momentum.
    pub fn with_momentum(mut self, momentum: f64) -> Result<Self> {
        if !momentum.is_finite() || momentum < 0.0 {
            return Err(invalid("momentum must be finite and non-negative"));
        }
        self.momentum = momentum;
        Ok(self)
    }

    /// Enables coupled weight decay.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self> {
        if !weight_decay.is_finite() || weight_decay < 0.0 {
            return Err(invalid("weight decay must be finite and non-negative"));
        }
        self.weight_decay = weight_decay;
        Ok(self)
    }

    /// Adds per-parameter settings. Groups must not overlap.
    pub fn add_parameter_group(&mut self, group: ParameterGroup) {
        self.parameter_groups.push(group);
    }

    /// Exports optimizer configuration and momentum buffers.
    pub fn state_dict(&self) -> SgdStateDict {
        SgdStateDict {
            learning_rate: self.learning_rate,
            momentum: self.momentum,
            weight_decay: self.weight_decay,
            velocities: self.velocities.clone(),
            parameter_groups: self.parameter_groups.clone(),
        }
    }

    /// Restores optimizer configuration and momentum buffers.
    pub fn load_state_dict(&mut self, state: &SgdStateDict) -> Result<()> {
        if !state.learning_rate.is_finite()
            || state.learning_rate < 0.0
            || !state.momentum.is_finite()
            || state.momentum < 0.0
            || !state.weight_decay.is_finite()
            || state.weight_decay < 0.0
        {
            return Err(invalid("invalid SGD state dictionary"));
        }
        self.learning_rate = state.learning_rate;
        self.momentum = state.momentum;
        self.weight_decay = state.weight_decay;
        self.velocities.clone_from(&state.velocities);
        self.parameter_groups.clone_from(&state.parameter_groups);
        Ok(())
    }
}

impl Optimizer for SGD {
    fn step(&mut self, parameters: &mut [Parameter]) -> Result<()> {
        let settings = group_settings(
            &self.parameter_groups,
            parameters.len(),
            self.learning_rate,
            self.weight_decay,
        )?;
        if self.velocities.len() != parameters.len() {
            self.velocities = parameters
                .iter()
                .map(|parameter| vec![0.0; parameter.value().numel()])
                .collect();
        }
        for (index, parameter) in parameters.iter_mut().enumerate() {
            let Some(gradient) = parameter.value().grad() else {
                continue;
            };
            if gradient.shape() != parameter.value().shape() {
                return Err(invalid("SGD parameter and gradient shapes differ"));
            }
            let values = parameter.value().as_f64_vec();
            let grad_values = gradient.as_f64_vec();
            if self.velocities[index].len() != values.len() {
                self.velocities[index] = vec![0.0; values.len()];
            }
            let (lr, decay) = settings[index];
            let mut updated = Vec::with_capacity(values.len());
            for ((&value, grad), velocity) in values
                .iter()
                .zip(grad_values)
                .zip(&mut self.velocities[index])
            {
                *velocity = self.momentum * *velocity + grad + decay * value;
                updated.push(value - lr * *velocity);
            }
            let mut counter = 0;
            parameter.value_mut().map_f64_(|_| {
                let result = updated[counter];
                counter += 1;
                result
            })?;
        }
        Ok(())
    }

    fn learning_rate(&self) -> f64 {
        self.learning_rate
    }
    fn set_learning_rate(&mut self, learning_rate: f64) {
        self.learning_rate = learning_rate;
    }
}

/// Serializable-by-clone snapshot of Adam/AdamW configuration and moment buffers.
#[derive(Debug, Clone, PartialEq)]
pub struct AdamStateDict {
    /// Base learning rate.
    pub learning_rate: f64,
    /// First-moment coefficient.
    pub beta1: f64,
    /// Second-moment coefficient.
    pub beta2: f64,
    /// Numerical stability constant.
    pub epsilon: f64,
    /// Weight decay coefficient.
    pub weight_decay: f64,
    /// Number of optimizer updates.
    pub step: u64,
    /// Per-parameter first-moment buffers.
    pub moments: Vec<Vec<f64>>,
    /// Per-parameter second-moment buffers.
    pub velocities: Vec<Vec<f64>>,
    /// Per-parameter settings.
    pub parameter_groups: Vec<ParameterGroup>,
    /// Whether weight decay is applied decoupled from the gradient.
    pub decoupled_weight_decay: bool,
}

/// Adam optimizer.
#[derive(Debug, Clone)]
pub struct Adam {
    learning_rate: f64,
    beta1: f64,
    beta2: f64,
    epsilon: f64,
    weight_decay: f64,
    step: u64,
    moments: Vec<Vec<f64>>,
    velocities: Vec<Vec<f64>>,
    parameter_groups: Vec<ParameterGroup>,
    decoupled_weight_decay: bool,
}

impl Adam {
    /// Creates Adam.
    pub fn new(learning_rate: f64) -> Result<Self> {
        if !learning_rate.is_finite() || learning_rate < 0.0 {
            return Err(invalid(
                "Adam learning rate must be finite and non-negative",
            ));
        }
        Ok(Self {
            learning_rate,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.0,
            step: 0,
            moments: Vec::new(),
            velocities: Vec::new(),
            parameter_groups: Vec::new(),
            decoupled_weight_decay: false,
        })
    }

    /// Configures beta and epsilon values.
    pub fn with_betas(mut self, beta1: f64, beta2: f64, epsilon: f64) -> Result<Self> {
        if !(0.0..1.0).contains(&beta1)
            || !(0.0..1.0).contains(&beta2)
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            return Err(invalid("Adam beta and epsilon values are invalid"));
        }
        self.beta1 = beta1;
        self.beta2 = beta2;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Enables coupled weight decay.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self> {
        if !weight_decay.is_finite() || weight_decay < 0.0 {
            return Err(invalid("weight decay must be finite and non-negative"));
        }
        self.weight_decay = weight_decay;
        Ok(self)
    }

    /// Adds per-parameter settings. Groups must not overlap.
    pub fn add_parameter_group(&mut self, group: ParameterGroup) {
        self.parameter_groups.push(group);
    }

    /// Exports optimizer configuration and moment buffers.
    pub fn state_dict(&self) -> AdamStateDict {
        AdamStateDict {
            learning_rate: self.learning_rate,
            beta1: self.beta1,
            beta2: self.beta2,
            epsilon: self.epsilon,
            weight_decay: self.weight_decay,
            step: self.step,
            moments: self.moments.clone(),
            velocities: self.velocities.clone(),
            parameter_groups: self.parameter_groups.clone(),
            decoupled_weight_decay: self.decoupled_weight_decay,
        }
    }

    /// Restores optimizer configuration and moment buffers.
    pub fn load_state_dict(&mut self, state: &AdamStateDict) -> Result<()> {
        if !state.learning_rate.is_finite()
            || state.learning_rate < 0.0
            || !(0.0..1.0).contains(&state.beta1)
            || !(0.0..1.0).contains(&state.beta2)
            || !state.epsilon.is_finite()
            || state.epsilon <= 0.0
            || !state.weight_decay.is_finite()
            || state.weight_decay < 0.0
        {
            return Err(invalid("invalid Adam state dictionary"));
        }
        if state.moments.len() != state.velocities.len()
            || state
                .moments
                .iter()
                .zip(&state.velocities)
                .any(|(moment, velocity)| moment.len() != velocity.len())
        {
            return Err(Error::new(
                ErrorKind::Serialization,
                "Adam state buffers are inconsistent",
            ));
        }
        if state.decoupled_weight_decay != self.decoupled_weight_decay {
            return Err(Error::new(
                ErrorKind::Serialization,
                "Adam state type does not match optimizer",
            ));
        }
        self.learning_rate = state.learning_rate;
        self.beta1 = state.beta1;
        self.beta2 = state.beta2;
        self.epsilon = state.epsilon;
        self.weight_decay = state.weight_decay;
        self.step = state.step;
        self.moments.clone_from(&state.moments);
        self.velocities.clone_from(&state.velocities);
        self.parameter_groups.clone_from(&state.parameter_groups);
        Ok(())
    }

    fn step_impl(&mut self, parameters: &mut [Parameter]) -> Result<()> {
        let settings = group_settings(
            &self.parameter_groups,
            parameters.len(),
            self.learning_rate,
            self.weight_decay,
        )?;
        if self.moments.len() != parameters.len() {
            self.moments = parameters
                .iter()
                .map(|p| vec![0.0; p.value().numel()])
                .collect();
            self.velocities = parameters
                .iter()
                .map(|p| vec![0.0; p.value().numel()])
                .collect();
        }
        self.step = self.step.saturating_add(1);
        let correction1 = 1.0 - self.beta1.powf(self.step as f64);
        let correction2 = 1.0 - self.beta2.powf(self.step as f64);
        for (index, parameter) in parameters.iter_mut().enumerate() {
            let Some(gradient) = parameter.value().grad() else {
                continue;
            };
            if gradient.shape() != parameter.value().shape() {
                return Err(invalid("Adam parameter and gradient shapes differ"));
            }
            let values = parameter.value().as_f64_vec();
            let grad_values = gradient.as_f64_vec();
            if self.moments[index].len() != values.len() {
                self.moments[index] = vec![0.0; values.len()];
                self.velocities[index] = vec![0.0; values.len()];
            }
            let (lr, decay) = settings[index];
            let mut updated = Vec::with_capacity(values.len());
            for (((&value, grad), moment), velocity) in values
                .iter()
                .zip(grad_values)
                .zip(&mut self.moments[index])
                .zip(&mut self.velocities[index])
            {
                let grad = if self.decoupled_weight_decay {
                    grad
                } else {
                    grad + decay * value
                };
                *moment = self.beta1 * *moment + (1.0 - self.beta1) * grad;
                *velocity = self.beta2 * *velocity + (1.0 - self.beta2) * grad * grad;
                let adaptive = lr * (*moment / correction1)
                    / ((*velocity / correction2).sqrt() + self.epsilon);
                updated.push(if self.decoupled_weight_decay {
                    value * (1.0 - lr * decay) - adaptive
                } else {
                    value - adaptive
                });
            }
            let mut counter = 0;
            parameter.value_mut().map_f64_(|_| {
                let result = updated[counter];
                counter += 1;
                result
            })?;
        }
        Ok(())
    }
}

impl Optimizer for Adam {
    fn step(&mut self, parameters: &mut [Parameter]) -> Result<()> {
        self.step_impl(parameters)
    }
    fn learning_rate(&self) -> f64 {
        self.learning_rate
    }
    fn set_learning_rate(&mut self, learning_rate: f64) {
        self.learning_rate = learning_rate;
    }
}

/// AdamW with decoupled weight decay.
#[derive(Debug, Clone)]
pub struct AdamW(Adam);

impl AdamW {
    /// Creates AdamW.
    pub fn new(learning_rate: f64) -> Result<Self> {
        let mut adam = Adam::new(learning_rate)?;
        adam.decoupled_weight_decay = true;
        Ok(Self(adam))
    }
    /// Configures beta and epsilon values.
    pub fn with_betas(mut self, beta1: f64, beta2: f64, epsilon: f64) -> Result<Self> {
        self.0 = self.0.with_betas(beta1, beta2, epsilon)?;
        Ok(self)
    }
    /// Enables decoupled weight decay.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self> {
        self.0 = self.0.with_weight_decay(weight_decay)?;
        Ok(self)
    }
    /// Adds per-parameter settings. Groups must not overlap.
    pub fn add_parameter_group(&mut self, group: ParameterGroup) {
        self.0.add_parameter_group(group);
    }
    /// Exports optimizer configuration and moment buffers.
    pub fn state_dict(&self) -> AdamStateDict {
        self.0.state_dict()
    }
    /// Restores optimizer configuration and moment buffers.
    pub fn load_state_dict(&mut self, state: &AdamStateDict) -> Result<()> {
        self.0.load_state_dict(state)
    }
}
impl Optimizer for AdamW {
    fn step(&mut self, parameters: &mut [Parameter]) -> Result<()> {
        self.0.step_impl(parameters)
    }
    fn learning_rate(&self) -> f64 {
        self.0.learning_rate
    }
    fn set_learning_rate(&mut self, learning_rate: f64) {
        self.0.learning_rate = learning_rate;
    }
}

/// Step learning-rate scheduler.
#[derive(Debug, Clone)]
pub struct StepLR {
    learning_rate: f64,
    gamma: f64,
    step_size: usize,
    step: usize,
}
impl StepLR {
    /// Creates a step scheduler.
    pub fn new(learning_rate: f64, step_size: usize, gamma: f64) -> Result<Self> {
        validate_scheduler(learning_rate, gamma)?;
        if step_size == 0 {
            return Err(invalid("StepLR step size must be positive"));
        }
        Ok(Self {
            learning_rate,
            gamma,
            step_size,
            step: 0,
        })
    }
    /// Advances the scheduler and updates an optimizer.
    pub fn step_optimizer<O: Optimizer>(&mut self, optimizer: &mut O) {
        self.step += 1;
        if self.step % self.step_size == 0 {
            self.learning_rate *= self.gamma;
            optimizer.set_learning_rate(self.learning_rate);
        }
    }
}

fn validate_scheduler(lr: f64, factor: f64) -> Result<()> {
    if !lr.is_finite() || lr < 0.0 || !factor.is_finite() || factor < 0.0 {
        return Err(invalid("invalid learning-rate scheduler configuration"));
    }
    Ok(())
}

/// Multiplies the learning rate by gamma after each scheduler step.
#[derive(Debug, Clone)]
pub struct ExponentialLR {
    learning_rate: f64,
    gamma: f64,
}
impl ExponentialLR {
    /// Creates an exponential scheduler.
    pub fn new(learning_rate: f64, gamma: f64) -> Result<Self> {
        validate_scheduler(learning_rate, gamma)?;
        Ok(Self {
            learning_rate,
            gamma,
        })
    }
    /// Advances the scheduler and updates an optimizer.
    pub fn step_optimizer<O: Optimizer>(&mut self, optimizer: &mut O) {
        self.learning_rate *= self.gamma;
        optimizer.set_learning_rate(self.learning_rate);
    }
}

/// Decays the learning rate at the specified epoch milestones.
#[derive(Debug, Clone)]
pub struct MultiStepLR {
    learning_rate: f64,
    gamma: f64,
    milestones: Vec<usize>,
    step: usize,
}
impl MultiStepLR {
    /// Creates a multi-step scheduler.
    pub fn new(learning_rate: f64, milestones: impl Into<Vec<usize>>, gamma: f64) -> Result<Self> {
        validate_scheduler(learning_rate, gamma)?;
        let mut milestones = milestones.into();
        if milestones.iter().any(|&milestone| milestone == 0) {
            return Err(invalid("milestones must be positive"));
        }
        milestones.sort_unstable();
        Ok(Self {
            learning_rate,
            gamma,
            milestones,
            step: 0,
        })
    }
    /// Advances the scheduler and updates an optimizer.
    pub fn step_optimizer<O: Optimizer>(&mut self, optimizer: &mut O) {
        self.step += 1;
        let count = self.milestones.iter().filter(|&&m| m == self.step).count();
        for _ in 0..count {
            self.learning_rate *= self.gamma;
        }
        if count > 0 {
            optimizer.set_learning_rate(self.learning_rate);
        }
    }
}

/// Cosine annealing over a fixed number of scheduler steps.
#[derive(Debug, Clone)]
pub struct CosineAnnealingLR {
    base_lr: f64,
    learning_rate: f64,
    min_lr: f64,
    t_max: usize,
    step: usize,
}
impl CosineAnnealingLR {
    /// Creates a cosine scheduler.
    pub fn new(learning_rate: f64, t_max: usize, min_lr: f64) -> Result<Self> {
        if !learning_rate.is_finite()
            || !min_lr.is_finite()
            || min_lr < 0.0
            || min_lr > learning_rate
            || t_max == 0
        {
            return Err(invalid("invalid cosine scheduler configuration"));
        }
        Ok(Self {
            base_lr: learning_rate,
            learning_rate,
            min_lr,
            t_max,
            step: 0,
        })
    }
    /// Advances the scheduler and updates an optimizer.
    pub fn step_optimizer<O: Optimizer>(&mut self, optimizer: &mut O) {
        self.step = (self.step + 1).min(self.t_max);
        self.learning_rate = self.min_lr
            + (self.base_lr - self.min_lr)
                * (1.0 + (std::f64::consts::PI * self.step as f64 / self.t_max as f64).cos())
                / 2.0;
        optimizer.set_learning_rate(self.learning_rate);
    }
}

/// Linearly interpolates from start_factor to end_factor over total_steps.
#[derive(Debug, Clone)]
pub struct LinearLR {
    base_lr: f64,
    learning_rate: f64,
    start_factor: f64,
    end_factor: f64,
    total_steps: usize,
    step: usize,
}
impl LinearLR {
    /// Creates a linear scheduler.
    pub fn new(
        learning_rate: f64,
        start_factor: f64,
        end_factor: f64,
        total_steps: usize,
    ) -> Result<Self> {
        if !learning_rate.is_finite()
            || learning_rate < 0.0
            || !start_factor.is_finite()
            || !end_factor.is_finite()
            || start_factor < 0.0
            || end_factor < 0.0
            || total_steps == 0
        {
            return Err(invalid("invalid linear scheduler configuration"));
        }
        Ok(Self {
            base_lr: learning_rate,
            learning_rate: learning_rate * start_factor,
            start_factor,
            end_factor,
            total_steps,
            step: 0,
        })
    }
    /// Advances the scheduler and updates an optimizer.
    pub fn step_optimizer<O: Optimizer>(&mut self, optimizer: &mut O) {
        self.step = (self.step + 1).min(self.total_steps);
        let fraction = self.step as f64 / self.total_steps as f64;
        let factor = self.start_factor + (self.end_factor - self.start_factor) * fraction;
        self.learning_rate = self.base_lr * factor;
        optimizer.set_learning_rate(self.learning_rate);
    }
}

/// Returns the current implementation status.
#[must_use]
pub fn status() -> rustorch_core::Status {
    rustorch_core::Status::Experimental
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustorch_tensor::Tensor;

    fn parameter_with_gradient(value: f64, gradient: f64) -> Parameter {
        let mut parameter = Parameter::new(Tensor::from_slice_f64(&[value], [1]).unwrap()).unwrap();
        let gradient_tensor = Tensor::from_slice_f64(&[gradient], [1]).unwrap();
        parameter.set_grad(gradient_tensor).unwrap();
        parameter
    }

    #[test]
    fn adamw_decay_is_decoupled_from_adaptive_moments() {
        let mut parameters = vec![parameter_with_gradient(2.0, 0.0)];
        let mut optimizer = AdamW::new(0.1).unwrap().with_weight_decay(0.5).unwrap();
        optimizer.step(&mut parameters).unwrap();
        assert!((parameters[0].value().as_f64_vec()[0] - 1.9).abs() < 1e-10);
    }

    #[test]
    fn parameter_group_overrides_learning_rate() {
        let mut parameters = vec![
            parameter_with_gradient(1.0, 1.0),
            parameter_with_gradient(1.0, 1.0),
        ];
        let mut optimizer = SGD::new(0.1).unwrap();
        optimizer.add_parameter_group(ParameterGroup::new(vec![1], Some(0.01), None).unwrap());
        optimizer.step(&mut parameters).unwrap();
        assert_eq!(parameters[0].value().as_f64_vec()[0], 0.9);
        assert_eq!(parameters[1].value().as_f64_vec()[0], 0.99);
    }

    #[test]
    fn clipping_changes_accumulated_gradients() {
        let mut parameters = vec![
            parameter_with_gradient(0.0, 3.0),
            parameter_with_gradient(0.0, 4.0),
        ];
        let norm = clip_grad_norm_(&mut parameters, 1.0).unwrap();
        assert_eq!(norm, 5.0);
        let clipped: Vec<f64> = parameters
            .iter()
            .map(|p| p.value().grad().unwrap().as_f64_vec()[0])
            .collect();
        assert!((clipped[0] - 0.6).abs() < 1e-6);
        assert!((clipped[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn optimizer_state_restores_moments() {
        let mut parameters = vec![parameter_with_gradient(1.0, 1.0)];
        let mut optimizer = Adam::new(0.1).unwrap();
        optimizer.step(&mut parameters).unwrap();
        let state = optimizer.state_dict();
        let mut restored = Adam::new(0.5).unwrap();
        restored.load_state_dict(&state).unwrap();
        assert_eq!(restored.state_dict(), state);

        let mut original_parameter = parameters[0].clone();
        let mut restored_parameter = parameters[0].clone();
        optimizer
            .step(std::slice::from_mut(&mut original_parameter))
            .unwrap();
        restored
            .step(std::slice::from_mut(&mut restored_parameter))
            .unwrap();
        assert_eq!(
            original_parameter.value().as_f64_vec(),
            restored_parameter.value().as_f64_vec()
        );
    }

    #[test]
    fn exponential_scheduler_updates_learning_rate() {
        let mut optimizer = SGD::new(0.1).unwrap();
        let mut scheduler = ExponentialLR::new(0.1, 0.5).unwrap();
        scheduler.step_optimizer(&mut optimizer);
        assert_eq!(optimizer.learning_rate(), 0.05);
    }

    #[test]
    fn step_and_multi_step_schedulers_decay_at_milestones() {
        let mut optimizer = SGD::new(0.1).unwrap();
        let mut step = StepLR::new(0.1, 2, 0.5).unwrap();
        step.step_optimizer(&mut optimizer);
        assert_eq!(optimizer.learning_rate(), 0.1);
        step.step_optimizer(&mut optimizer);
        assert_eq!(optimizer.learning_rate(), 0.05);

        let mut multi = MultiStepLR::new(0.1, vec![1, 3], 0.1).unwrap();
        multi.step_optimizer(&mut optimizer);
        assert!((optimizer.learning_rate() - 0.01).abs() < 1e-12);
        multi.step_optimizer(&mut optimizer);
        assert!((optimizer.learning_rate() - 0.01).abs() < 1e-12);
        multi.step_optimizer(&mut optimizer);
        assert!((optimizer.learning_rate() - 0.001).abs() < 1e-12);
    }

    #[test]
    fn cosine_scheduler_reaches_minimum_learning_rate() {
        let mut optimizer = SGD::new(0.1).unwrap();
        let mut scheduler = CosineAnnealingLR::new(0.1, 2, 0.01).unwrap();
        scheduler.step_optimizer(&mut optimizer);
        assert!((optimizer.learning_rate() - 0.055).abs() < 1e-12);
        scheduler.step_optimizer(&mut optimizer);
        assert!((optimizer.learning_rate() - 0.01).abs() < 1e-12);
    }
}
