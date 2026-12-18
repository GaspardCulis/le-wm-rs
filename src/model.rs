use burn::{
    Tensor,
    config::Config,
    module::Module,
    tensor::{Device, debug_assert_shape},
};

use crate::modules::{
    ARPredictor, ARPredictorConfig, ActionEncoder, ActionEncoderConfig, ConditionalBlockConfig,
    ResnetStateEncoder, ResnetStateEncoderConfig,
};

#[derive(Config, Debug)]
pub struct LeWorldModelConfig {
    action_size: usize,

    state_encoder: Option<ResnetStateEncoderConfig>,
    action_encoder: Option<ActionEncoderConfig>,
    predictor: Option<ARPredictorConfig>,
}

#[derive(Module, Debug)]
pub struct LeWorldModel {
    state_encoder: ResnetStateEncoder,
    action_encoder: ActionEncoder,
    predictor: ARPredictor,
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

        assert_eq!(state_encoder.embedding_size, blocks_config.embedding_size);
        assert_eq!(
            action_encoder.action_embedding_size,
            blocks_config.action_embedding_size
        );

        let predictor = predictor.with_blocks_config(Some(blocks_config));

        LeWorldModel {
            state_encoder: state_encoder.init(device),
            action_encoder: action_encoder.init(device),
            predictor: predictor.init(device),
        }
    }
}

impl LeWorldModel {
    /// # Shapes
    ///
    /// - state: `[batch_size, num_timesteps, img_channels, img_width, img_height]`
    /// - actions: `[batch_size, num_timesteps, action_size * frameskip]`
    ///
    /// # Returns
    ///
    /// Predicted next embeddings of shape `[batch_size, num_timesteps, embedding_size]`
    pub fn forward(&self, state: Tensor<5>, actions: Tensor<3>) -> Tensor<3> {
        let [batch_size, num_timesteps, _, _, _] = state.dims().map(|d| d as i32);

        let action_emb = self.action_encoder.forward(actions);

        let state = state.flatten(0, 1);
        let state_emb = self.state_encoder.forward(state);
        let state_emb = state_emb.reshape([batch_size, num_timesteps, -1]);

        self.predictor.forward(state_emb, action_emb)
    }
}
