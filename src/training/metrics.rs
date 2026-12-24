use std::sync::Arc;

use burn::{
    Tensor,
    tensor::TensorReadError,
    train::metric::{
        Metric, MetricMetadata, MetricName, Numeric, NumericEntry, SerializedEntry,
        state::{FormatOptions, NumericMetricState},
    },
};

#[derive(Clone)]
pub struct SIGRegLossMetric {
    name: Arc<String>,
    state: NumericMetricState,
}

pub struct SIGRegLossInput {
    /// `[1]`
    pub tensor: Tensor<1>,
}

impl Default for SIGRegLossMetric {
    fn default() -> Self {
        Self {
            name: Arc::new("SIGReg loss".to_string()),
            state: NumericMetricState::new(),
        }
    }
}

impl Metric for SIGRegLossMetric {
    type Input = SIGRegLossInput;

    fn name(&self) -> MetricName {
        self.name.clone()
    }

    fn update(
        &mut self,
        item: &Self::Input,
        _metadata: &MetricMetadata,
    ) -> Result<SerializedEntry, TensorReadError> {
        let loss = item.tensor.clone().try_into_scalar::<f64>()?;

        self.state.update(loss, 1);
        Ok(self
            .state
            .compute_update(FormatOptions::new(self.name()).precision(3)))
    }

    fn compute(&mut self) -> Result<SerializedEntry, TensorReadError> {
        Ok(self
            .state
            .compute_final(FormatOptions::new(self.name()).precision(3)))
    }

    fn clear(&mut self) {
        self.state.reset();
    }
}

impl Numeric for SIGRegLossMetric {
    fn value(&self) -> Option<NumericEntry> {
        Some(self.state.current_value())
    }

    fn running_value(&self) -> Option<NumericEntry> {
        Some(self.state.running_value())
    }

    fn final_value(&self) -> NumericEntry {
        self.state.final_value()
    }
}

#[derive(Clone)]
pub struct PredictionLossMetric {
    name: Arc<String>,
    state: NumericMetricState,
}

pub struct PredictionLossInput {
    /// `[1]`
    pub tensor: Tensor<1>,
}

impl Default for PredictionLossMetric {
    fn default() -> Self {
        Self {
            name: Arc::new("Prediction loss".to_string()),
            state: NumericMetricState::new(),
        }
    }
}

impl Metric for PredictionLossMetric {
    type Input = PredictionLossMetric;

    fn name(&self) -> MetricName {
        self.name.clone()
    }

    fn update(
        &mut self,
        item: &Self::Input,
        _metadata: &MetricMetadata,
    ) -> Result<SerializedEntry, TensorReadError> {
        let loss = item.tensor.clone().try_into_scalar::<f64>()?;

        self.state.update(loss, 1);
        Ok(self
            .state
            .compute_update(FormatOptions::new(self.name()).precision(3)))
    }

    fn compute(&mut self) -> Result<SerializedEntry, TensorReadError> {
        Ok(self
            .state
            .compute_final(FormatOptions::new(self.name()).precision(3)))
    }

    fn clear(&mut self) {
        self.state.reset();
    }
}

impl Numeric for PredictionLossMetric {
    fn value(&self) -> Option<NumericEntry> {
        Some(self.state.current_value())
    }

    fn running_value(&self) -> Option<NumericEntry> {
        Some(self.state.running_value())
    }

    fn final_value(&self) -> NumericEntry {
        self.state.final_value()
    }
}
