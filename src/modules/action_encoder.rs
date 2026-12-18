use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::{Linear, LinearConfig, activation::SiLU},
    tensor::{Device, debug_assert_shape},
};

#[derive(Config, Debug)]
pub struct ActionEncoderConfig {
    pub action_size: usize,
    /// When multiplied by `action_embedding_size`, gives the size of the hidden layers.
    #[config(default = 4)]
    pub mlp_scale: usize,
    #[config(default = 16)]
    pub action_embedding_size: usize,
    #[config(default = 5)]
    pub frameskip: usize,
}

/// Variation of the official implementation `Embedder`, with the input Conv1D and first Linear layer merged into one linear layer, which is functionally equivalent as long as `smoothed_dim >= input_dim`.
#[derive(Module, Debug)]
pub struct ActionEncoder {
    /// Replaced the Conv1D from the official implementation for a Linear layer, which is equivalent.
    linear_in: Linear,
    linear_out: Linear,
    silu: SiLU,

    action_size: usize,
    frameskip: usize,
}

impl ActionEncoderConfig {
    pub fn init(&self, device: &Device) -> ActionEncoder {
        let hidden_size = self.action_embedding_size * self.mlp_scale;

        ActionEncoder {
            linear_in: LinearConfig::new(self.action_size * self.frameskip, hidden_size)
                .init(device),
            linear_out: LinearConfig::new(hidden_size, self.action_embedding_size).init(device),
            silu: SiLU::new(),

            action_size: self.action_size,
            frameskip: self.frameskip,
        }
    }
}

impl ActionEncoder {
    /// # Arguments
    ///
    /// - actions: Action batch where for each timestep, all `frameskip` consecutive actions taken since the last training frame are included sequentially.
    ///
    /// # Shapes
    ///
    /// - actions: `[batch_size, num_timesteps, action_size * frameskip]`
    ///
    /// # Returns
    ///
    /// Encoded action embeddings of shape `[batch_size, num_timesteps, action_embedding_size]`
    pub fn forward(&self, actions: Tensor<3>) -> Tensor<3> {
        debug_assert_shape!(actions, [_, _, self.action_size * self.frameskip]);

        let x = self.linear_in.forward(actions);
        let x = self.silu.forward(x);

        self.linear_out.forward(x)
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        Tensor,
        tensor::{Distribution, assert_shape},
    };

    use super::ActionEncoderConfig;

    #[test]
    fn forward_simple() {
        let device = Default::default();

        let action_encoder = ActionEncoderConfig::new(4)
            .with_frameskip(5)
            .with_action_embedding_size(16)
            .init(&device);

        let x = Tensor::random([1, 3, 4 * 5], Distribution::Default, &device);
        let y = action_encoder.forward(x);

        assert_shape!(y, [1, 3, 16]);
    }
}
