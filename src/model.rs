use burn::{
    Tensor,
    config::Config,
    module::Module,
    tensor::{Device, s},
};

use crate::{
    loss::{LeWMLoss, LeWMLossConfig, LeWMLossOutput},
    modules::{
        ARPredictor, ARPredictorConfig, ActionEncoder, ActionEncoderConfig, ResnetStateEncoder,
        ResnetStateEncoderConfig,
    },
};

#[derive(Config, Debug)]
pub struct LeWorldModelConfig {
    /// Has no effect if `action_encoder` is set.
    action_size: usize,

    #[config(default = "ResnetStateEncoderConfig::new()")]
    state_encoder: ResnetStateEncoderConfig,
    #[config(default = "ActionEncoderConfig::new(action_size)")]
    action_encoder: ActionEncoderConfig,
    #[config(default = "ARPredictorConfig::new()")]
    predictor: ARPredictorConfig,

    #[config(default = "LeWMLossConfig::new()")]
    loss: LeWMLossConfig,
}

#[derive(Module, Debug)]
pub struct LeWorldModel {
    state_encoder: ResnetStateEncoder,
    action_encoder: ActionEncoder,
    predictor: ARPredictor,

    loss: LeWMLoss,
}

/// Where `num_timesteps <= predictor.context_size`.
#[derive(Clone, Debug)]
pub struct LeWorldModelInput {
    /// `[batch_size, num_timesteps, img_channels, img_width, img_height]`
    pub pixels: Tensor<5>,
    /// `[batch_size, num_timesteps, action_size * frameskip]`
    pub actions: Tensor<3>,
}

#[derive(Debug, Clone)]
pub struct LeWorldModelOutput {
    /// Next embedding predictions of shape `[batch_size, num_timesteps, embedding_size]`.
    pub output: Tensor<3>,
    pub losses: LeWMLossOutput,
}

impl LeWorldModelConfig {
    pub fn init(&self, device: &Device) -> LeWorldModel {
        assert_eq!(
            self.state_encoder.embedding_size,
            self.loss.sigreg.embedding_size
        );
        assert_eq!(
            self.state_encoder.embedding_size,
            self.predictor.blocks_config.embedding_size
        );
        assert_eq!(
            self.action_encoder.action_embedding_size,
            self.predictor.blocks_config.action_embedding_size
        );

        LeWorldModel {
            state_encoder: self.state_encoder.init(device),
            action_encoder: self.action_encoder.init(device),
            predictor: self.predictor.init(device),
            loss: self.loss.init(device),
        }
    }

    pub fn with_context_size(self, context_size: usize) -> Self {
        Self {
            predictor: self.predictor.with_context_size(context_size),
            ..self
        }
    }

    pub fn with_embedding_size(self, embedding_size: usize) -> Self {
        Self {
            state_encoder: self.state_encoder.with_embedding_size(embedding_size),
            predictor: self.predictor.with_embedding_size(embedding_size),
            loss: self.loss.with_embedding_size(embedding_size),
            ..self
        }
    }

    pub fn with_frameskip(self, frameskip: usize) -> Self {
        Self {
            action_encoder: self.action_encoder.with_frameskip(frameskip),
            ..self
        }
    }
}

impl LeWorldModel {
    /// # Shapes
    ///
    /// - pixels: `[batch_size, num_timesteps, img_channels, img_width, img_height]`
    /// - actions: `[batch_size, num_timesteps, action_size * frameskip]`
    ///
    /// # Returns
    ///
    /// Predicted next embeddings of shape `[batch_size, num_timesteps, embedding_size]`.
    pub fn forward(&self, pixels: Tensor<5>, actions: Tensor<3>) -> Tensor<3> {
        let state_emb = self.encode(pixels);
        let action_emb = self.action_encoder.forward(actions);

        self.predictor.forward(state_emb, action_emb)
    }

    /// # Shapes
    ///
    /// - pixels: `[batch_size, num_timesteps, img_channels, img_width, img_height]`
    /// - actions: `[batch_size, num_timesteps, action_size * frameskip]`
    ///
    /// Where `num_timesteps = context_size + 1`.
    pub fn forward_train(&self, pixels: Tensor<5>, actions: Tensor<3>) -> LeWorldModelOutput {
        assert_eq!(pixels.dims()[1], actions.dims()[1]);

        // Discard last action that is paired with the state we want to predict.
        let actions = actions.slice_dim(1, s![0..-1]); // [batch_size, context_size, action_size]

        let state_emb = self.encode(pixels); // [batch_size, num_timesteps, embedding_size]

        let input_emb = state_emb.clone().slice_dim(1, s![0..-1]); // [batch_size, context_size, embedding_size]
        let action_emb = self.action_encoder.forward(actions); // [batch_size, context_size, action_embedding_size]

        let predicted_state = self.predictor.forward(input_emb, action_emb);

        let loss = self.loss.forward(predicted_state.clone(), state_emb);

        LeWorldModelOutput {
            output: predicted_state,
            losses: loss,
        }
    }

    /// # Shapes
    ///
    /// - pixels: `[batch_size, num_timesteps, img_channels, img_width, img_height]`
    ///
    /// # Returns
    ///
    /// Encoded state embeddings of shape `[batch_size, num_timesteps, embedding_size]`
    fn encode(&self, pixels: Tensor<5>) -> Tensor<3> {
        let [batch_size, num_timesteps, _, _, _] = pixels.dims();

        // State encoder does not take time into a count
        let state = pixels.flatten(0, 1);
        let state_emb = self.state_encoder.forward(state);

        state_emb.reshape([batch_size as i32, num_timesteps as i32, -1])
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        Tensor,
        tensor::{Distribution, assert_shape},
    };

    use super::LeWorldModelConfig;

    #[test]
    fn forward_random() {
        let device = Default::default();

        let wm = LeWorldModelConfig::new(4)
            .with_frameskip(5)
            .with_context_size(2)
            .with_embedding_size(192)
            .init(&device);

        let pixels = Tensor::<5>::random([1, 2, 3, 16, 16], Distribution::Default, &device);
        let actions = Tensor::<3>::random([1, 2, 4 * 5], Distribution::Default, &device);

        let pred = wm.forward(pixels, actions);

        assert_shape!(pred, [1, 2, 192]);
    }
}
