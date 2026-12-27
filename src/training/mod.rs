use burn::{
    config::Config,
    optim::AdamConfig,
    train::{
        ItemLazy,
        metric::{Adaptor, LossInput},
    },
};

use crate::{loss::LeWMLossOutput, model::LeWorldModelConfig};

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

impl ItemLazy for LeWMLossOutput {
    fn sync(self) -> Result<Self, burn::tensor::ExecutionError> {
        self.loss.device().flush()?;

        Ok(Self {
            loss: self.loss.without_autodiff(),
            sigreg_loss: self.sigreg_loss.without_autodiff(),
            prediction_loss: self.prediction_loss.without_autodiff(),
        })
    }
}

impl Adaptor<LossInput> for LeWMLossOutput {
    fn adapt(&self) -> LossInput {
        LossInput::new(self.loss.clone())
    }
}

impl Adaptor<metrics::SIGRegLossInput> for LeWMLossOutput {
    fn adapt(&self) -> metrics::SIGRegLossInput {
        metrics::SIGRegLossInput {
            tensor: self.sigreg_loss.clone(),
        }
    }
}

impl Adaptor<metrics::PredictionLossInput> for LeWMLossOutput {
    fn adapt(&self) -> metrics::PredictionLossInput {
        metrics::PredictionLossInput {
            tensor: self.prediction_loss.clone(),
        }
    }
}
