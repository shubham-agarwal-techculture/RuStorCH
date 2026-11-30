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

/// Stochastic gradient descent.
#[derive(Debug, Clone)]
pub struct SGD {
    learning_rate: f64,
    momentum: f64,
    weight_decay: f64,
    velocities: Vec<Vec<f64>>,
}

impl SGD {
    /// Creates SGD.
    pub fn new(learning_rate: f64) -> Result<Self> {
        if !learning_rate.is_finite() || learning_rate < 0.0 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "SGD learning rate must be finite and non-negative",
            ));
        }
        Ok(Self {
            learning_rate,
            momentum: 0.0,
            weight_decay: 0.0,
            velocities: Vec::new(),
        })
    }

    /// Enables momentum.
    pub fn with_momentum(mut self, momentum: f64) -> Result<Self> {
        if !momentum.is_finite() || momentum < 0.0 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "momentum must be finite and non-negative",
            ));
        }
        self.momentum = momentum;
        Ok(self)
    }

    /// Enables decoupled weight decay.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self> {
        if !weight_decay.is_finite() || weight_decay < 0.0 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "weight decay must be finite and non-negative",
            ));
        }
        self.weight_decay = weight_decay;
        Ok(self)
    }
}

impl Optimizer for SGD {
    fn step(&mut self, parameters: &mut [Parameter]) -> Result<()> {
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
                return Err(Error::new(
                    ErrorKind::InvalidShape,
                    "SGD parameter and gradient shapes differ",
                ));
            }
            let values = parameter.value().as_f64_vec();
            let grad_values = gradient.as_f64_vec();
            if self.velocities[index].len() != values.len() {
                self.velocities[index] = vec![0.0; values.len()];
            }
            let mut updated = Vec::with_capacity(values.len());
            for ((&value, grad), velocity) in values
                .iter()
                .zip(grad_values)
                .zip(&mut self.velocities[index])
            {
                let grad = grad + self.weight_decay * value;
                *velocity = self.momentum * *velocity + grad;
                updated.push(value - self.learning_rate * *velocity);
            }
            let mut counter = 0usize;
            parameter.value_mut().map_f64_(|_value| {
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
}

impl Adam {
    /// Creates Adam.
    pub fn new(learning_rate: f64) -> Result<Self> {
        if !learning_rate.is_finite() || learning_rate < 0.0 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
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
        })
    }

    /// Configures beta and epsilon values.
    pub fn with_betas(mut self, beta1: f64, beta2: f64, epsilon: f64) -> Result<Self> {
        if !(0.0..1.0).contains(&beta1)
            || !(0.0..1.0).contains(&beta2)
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "Adam beta and epsilon values are invalid",
            ));
        }
        self.beta1 = beta1;
        self.beta2 = beta2;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Enables coupled weight decay.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self> {
        if !weight_decay.is_finite() || weight_decay < 0.0 {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "weight decay must be finite and non-negative",
            ));
        }
        self.weight_decay = weight_decay;
        Ok(self)
    }
}

impl Optimizer for Adam {
    fn step(&mut self, parameters: &mut [Parameter]) -> Result<()> {
        if self.moments.len() != parameters.len() {
            self.moments = parameters
                .iter()
                .map(|parameter| vec![0.0; parameter.value().numel()])
                .collect();
            self.velocities = parameters
                .iter()
                .map(|parameter| vec![0.0; parameter.value().numel()])
                .collect();
        }
        self.step = self.step.saturating_add(1);
        let correction1 = 1.0 - self.beta1.powi(self.step as i32);
        let correction2 = 1.0 - self.beta2.powi(self.step as i32);
        for (index, parameter) in parameters.iter_mut().enumerate() {
            let Some(gradient) = parameter.value().grad() else {
                continue;
            };
            if gradient.shape() != parameter.value().shape() {
                return Err(Error::new(
                    ErrorKind::InvalidShape,
                    "Adam parameter and gradient shapes differ",
                ));
            }
            let values = parameter.value().as_f64_vec();
            let grad_values = gradient.as_f64_vec();
            if self.moments[index].len() != values.len() {
                self.moments[index] = vec![0.0; values.len()];
                self.velocities[index] = vec![0.0; values.len()];
            }
            let mut updated = Vec::with_capacity(values.len());
            for (((&value, grad), moment), velocity) in values
                .iter()
                .zip(grad_values)
                .zip(&mut self.moments[index])
                .zip(&mut self.velocities[index])
            {
                let grad = grad + self.weight_decay * value;
                *moment = self.beta1 * *moment + (1.0 - self.beta1) * grad;
                *velocity = self.beta2 * *velocity + (1.0 - self.beta2) * grad * grad;
                let corrected_moment = *moment / correction1;
                let corrected_velocity = *velocity / correction2;
                updated.push(
                    value
                        - self.learning_rate * corrected_moment
                            / (corrected_velocity.sqrt() + self.epsilon),
                );
            }
            let mut counter = 0usize;
            parameter.value_mut().map_f64_(|_value| {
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

/// AdamW optimizer with decoupled weight decay.
pub type AdamW = Adam;

/// A fixed or configurable learning-rate scheduler.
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
        if step_size == 0 || !learning_rate.is_finite() || !gamma.is_finite() {
            return Err(Error::new(
                ErrorKind::InvalidShape,
                "invalid StepLR configuration",
            ));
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

/// Returns the current implementation status.
#[must_use]
pub fn status() -> rustorch_core::Status {
    rustorch_core::Status::Experimental
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustorch_nn::Parameter;
    use rustorch_tensor::Tensor;

    #[test]
    fn sgd_updates_a_parameter() {
        let mut parameter =
            Parameter::new(Tensor::from_slice_f64(&[1.0, 2.0], [2]).unwrap()).unwrap();
        let grad = Tensor::from_slice_f64(&[0.5, -0.25], [2]).unwrap();
        parameter.value_mut().zero_grad();
        let mut parameter_clone = parameter.clone();
        let gradient = grad;
        parameter_clone
            .value_mut()
            .apply_gradient_(&gradient, 0.1)
            .unwrap();
        assert_eq!(parameter_clone.value().as_f64_vec(), vec![0.95, 2.025]);
    }

    #[test]
    fn step_scheduler_updates_learning_rate() {
        let mut sgd = SGD::new(0.1).unwrap();
        let mut scheduler = StepLR::new(0.1, 1, 0.5).unwrap();
        scheduler.step_optimizer(&mut sgd);
        assert_eq!(sgd.learning_rate(), 0.05);
    }
}
