use burn::{
    Tensor,
    config::Config,
    module::Module,
    tensor::{Device, s},
    train::{InferenceStep, TrainOutput, TrainStep},
};

use crate::{
    data::TwoRoomBatch,
    loss::{LeWMLoss, LeWMLossConfig, LeWMLossOutput, SIGRegConfig},
    modules::{
        ARPredictor, ARPredictorConfig, ActionEncoder, ActionEncoderConfig, ConditionalBlockConfig,
        ResnetStateEncoder, ResnetStateEncoderConfig,
    },
};

#[derive(Config, Debug)]
pub struct LeWorldModelConfig {
    /// Has no effect if `action_encoder` is set.
    action_size: usize,

    state_encoder: Option<ResnetStateEncoderConfig>,
    action_encoder: Option<ActionEncoderConfig>,
    predictor: Option<ARPredictorConfig>,

    loss: Option<LeWMLossConfig>,
}

#[derive(Module, Debug)]
pub struct LeWorldModel {
    state_encoder: ResnetStateEncoder,
    action_encoder: ActionEncoder,
    predictor: ARPredictor,

    loss: LeWMLoss,
}

#[derive(Debug, Clone)]
pub struct LeWorldModelOutput {
    /// Next embedding predictions of shape `[batch_size, num_timesteps, embedding_size]`.
    pub output: Tensor<3>,
    pub losses: LeWMLossOutput,
}

impl LeWorldModelConfig {
    pub fn init(&self, device: &Device) -> LeWorldModel {
        let state_encoder = self
            .state_encoder
            .clone()
            .unwrap_or(ResnetStateEncoderConfig::new());
        let action_encoder = self
            .action_encoder
            .clone()
            .unwrap_or(ActionEncoderConfig::new(self.action_size));
        let predictor = self.predictor.clone().unwrap_or(ARPredictorConfig::new());
        let blocks_config = predictor
            .blocks_config
            .clone()
            .unwrap_or(ConditionalBlockConfig::new());
        let loss = self.loss.clone().unwrap_or(LeWMLossConfig::new());
        let sigreg = loss.sigreg.clone().unwrap_or(SIGRegConfig::new());

        assert_eq!(state_encoder.embedding_size, blocks_config.embedding_size);
        assert_eq!(state_encoder.embedding_size, sigreg.embedding_size);
        assert_eq!(
            action_encoder.action_embedding_size,
            blocks_config.action_embedding_size
        );

        let predictor = predictor.with_blocks_config(Some(blocks_config));

        LeWorldModel {
            state_encoder: state_encoder.init(device),
            action_encoder: action_encoder.init(device),
            predictor: predictor.init(device),
            loss: loss.init(device),
        }
    }

    pub fn with_context_size(self, context_size: usize) -> Self {
        let predictor = self
            .predictor
            .unwrap_or(ARPredictorConfig::new())
            .with_context_size(context_size);

        Self {
            predictor: Some(predictor),
            ..self
        }
    }

    pub fn with_embedding_size(self, embedding_size: usize) -> Self {
        let state_encoder = self
            .state_encoder
            .unwrap_or(ResnetStateEncoderConfig::new())
            .with_embedding_size(embedding_size);
        let predictor = self
            .predictor
            .unwrap_or(ARPredictorConfig::new())
            .with_embedding_size(embedding_size);
        let loss = self
            .loss
            .unwrap_or(LeWMLossConfig::new())
            .with_embedding_size(embedding_size);

        Self {
            state_encoder: Some(state_encoder),
            predictor: Some(predictor),
            loss: Some(loss),
            ..self
        }
    }

    pub fn with_frameskip(self, frameskip: usize) -> Self {
        let action_encoder = self
            .action_encoder
            .unwrap_or(ActionEncoderConfig::new(self.action_size))
            .with_frameskip(frameskip);

        Self {
            action_encoder: Some(action_encoder),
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

impl TrainStep for LeWorldModel {
    type Input = TwoRoomBatch;
    type Output = LeWorldModelOutput;

    fn step(&self, item: Self::Input) -> TrainOutput<Self::Output> {
        let pixels = item.pixels;
        let actions = item.actions;

        let item = self.forward_train(pixels, actions);

        TrainOutput::new(self, item.losses.objective.backward(), item)
    }
}

impl InferenceStep for LeWorldModel {
    type Input = TwoRoomBatch;
    type Output = LeWorldModelOutput;

    fn step(&self, item: Self::Input) -> Self::Output {
        let pixels = item.pixels;
        let actions = item.actions;

        self.forward_train(pixels, actions)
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
