use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::{Linear, LinearConfig},
    tensor::{Device, debug_assert_shape},
    train::{InferenceStep, RegressionOutput, TrainOutput, TrainStep},
};

use crate::{eval::LeWMProbingInput, model::LeWorldModel};

#[derive(Config, Debug)]
pub struct LinearProbeConfig {
    state_dim: usize,
    #[config(default = 192)]
    pub embedding_dim: usize,
}

#[derive(Module, Debug)]
pub struct LinearProbe {
    #[module(skip)]
    model: LeWorldModel,
    linear: Linear,
}

impl LinearProbeConfig {
    pub fn init(&self, model: LeWorldModel, device: &Device) -> LinearProbe {
        LinearProbe {
            model: model.freeze(),
            linear: LinearConfig::new(self.embedding_dim, self.state_dim).init(device),
        }
    }
}

impl LinearProbe {
    /// # Shapes
    ///
    /// - pixels: `[batch_size, num_timesteps, img_channels, img_width, img_height]`
    ///
    /// # Returns
    ///
    /// Decoded predicted next state of shape `[batch_size, num_timesteps, state_dim]`.
    pub fn forward(&self, pixels: Tensor<5>) -> Tensor<3> {
        let state_embedding = self.model.encode(pixels); // [batch_size, num_timesteps, embedding_dim]

        self.linear.forward(state_embedding)
    }

    pub fn forward_train(&self, input: LeWMProbingInput) -> RegressionOutput {
        let [batch_size, num_timesteps, state_dim] = input.state.dims();

        let decoded_state = self.forward(input.pixels);

        debug_assert_shape!(decoded_state, [batch_size, num_timesteps, state_dim]);

        let mse = (decoded_state.clone() - input.state.clone())
            .square()
            .mean();

        RegressionOutput::new(
            mse,
            decoded_state.reshape([batch_size * num_timesteps, state_dim]),
            input.state.reshape([batch_size * num_timesteps, state_dim]),
        )
    }
}

impl TrainStep for LinearProbe {
    type Input = LeWMProbingInput;

    type Output = RegressionOutput;

    fn step(&self, item: Self::Input) -> burn::train::TrainOutput<Self::Output> {
        let output = self.forward_train(item);

        TrainOutput::new(self, output.loss.backward(), output)
    }
}

impl InferenceStep for LinearProbe {
    type Input = LeWMProbingInput;
    type Output = RegressionOutput;

    fn step(&self, item: Self::Input) -> Self::Output {
        self.forward_train(item)
    }
}
