use burn::train::{
    ItemLazy,
    metric::{Adaptor, LossInput},
};

use crate::loss::LeWMLossOutput;

pub mod metrics;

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
