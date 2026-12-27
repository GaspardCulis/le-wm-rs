use burn::{
    config::Config,
    optim::AdamConfig,
    train::{
        ItemLazy,
        metric::{Adaptor, LossInput},
    },
};

use crate::{
    loss::LeWMLossOutput,
    model::{LeWorldModelConfig, LeWorldModelOutput},
};

pub mod metrics;

#[derive(Config, Debug)]
pub struct TrainingConfig {
    pub model: LeWorldModelConfig,
    pub optimizer: AdamConfig,
    #[config(default = 10)]
    pub num_epochs: usize,
    #[config(default = 64)]
    pub batch_size: usize,
    #[config(default = 4)]
    pub num_workers: usize,
    #[config(default = 42)]
    pub seed: u64,
    #[config(default = 1.0e-4)]
    pub learning_rate: f64,
}

impl ItemLazy for LeWorldModelOutput {
    fn sync(self) -> Result<Self, burn::tensor::ExecutionError> {
        Ok(Self {
            output: self.output.without_autodiff(),
            losses: self.losses.sync()?,
        })
    }
}

impl ItemLazy for LeWMLossOutput {
    fn sync(self) -> Result<Self, burn::tensor::ExecutionError> {
        self.objective.device().flush()?;

        Ok(Self {
            objective: self.objective.without_autodiff(),
            sigreg: self.sigreg.without_autodiff(),
            prediction: self.prediction.without_autodiff(),
        })
    }
}

impl Adaptor<LossInput> for LeWorldModelOutput {
    fn adapt(&self) -> LossInput {
        LossInput::new(self.losses.objective.clone())
    }
}

impl Adaptor<metrics::SIGRegLossInput> for LeWorldModelOutput {
    fn adapt(&self) -> metrics::SIGRegLossInput {
        metrics::SIGRegLossInput {
            tensor: self.losses.sigreg.clone(),
        }
    }
}

impl Adaptor<metrics::PredictionLossInput> for LeWorldModelOutput {
    fn adapt(&self) -> metrics::PredictionLossInput {
        metrics::PredictionLossInput {
            tensor: self.losses.prediction.clone(),
        }
    }
}
