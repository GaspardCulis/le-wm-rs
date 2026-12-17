use burn::{
    Tensor,
    config::Config,
    module::{Module, Param},
    nn::{Dropout, DropoutConfig, LayerNorm, LayerNormConfig},
    tensor::{Device, Distribution},
};

use crate::modules::{ConditionalBlock, ConditionalBlockConfig, Projector, ProjectorConfig};

#[derive(Config, Debug)]
pub struct ARPredictorConfig {
    /// Context size, the maximum amount of timesteps where attention is applied
    #[config(default = 3)]
    pub num_timesteps: usize,
    /// The configured `embedding_size` will be used for configuring `ARPredictor`.
    pub blocks_config: ConditionalBlockConfig,
    /// Number of attention+MLP blocks.
    #[config(default = 6)]
    pub num_blocks: usize,
    /// Dropout applied to the input embedding.
    #[config(default = 0.0)]
    pub emb_dropout: f64,
    /// Defaults to `ProjectorConfig::new()`.
    /// Setting `ProjectorConfig.embedding_size` has no effect.
    pub projector: Option<ProjectorConfig>,
}

/// Auto-Regressive predictor.
#[derive(Module, Debug)]
pub struct ARPredictor {
    blocks: Vec<ConditionalBlock>,
    /// Responsible for encoding embedding temporal order.
    emb_pos: Param<Tensor<3>>,
    emb_dropout: Dropout,
    norm_out: LayerNorm,
    projector: Projector,
    // Save these here to not have to recompute from param dims.
    embedding_size: usize,
    action_embedding_size: usize,
    num_timesteps: usize,
}

impl ARPredictorConfig {
    pub fn init(&self, device: &Device) -> ARPredictor {
        let embedding_size = self.blocks_config.embedding_size;
        let action_embedding_size = self.blocks_config.action_embedding_size;

        ARPredictor {
            blocks: (0..self.num_blocks)
                .map(|_| self.blocks_config.init(device))
                .collect(),
            emb_pos: Param::from_tensor(Tensor::<3>::random(
                [1, self.num_timesteps, embedding_size],
                Distribution::Normal(0.0, 1.0),
                device,
            )),
            emb_dropout: DropoutConfig::new(self.emb_dropout).init(),
            norm_out: LayerNormConfig::new(embedding_size).init(device),
            projector: self
                .projector
                .clone()
                .unwrap_or(ProjectorConfig::new())
                .with_embedding_size(embedding_size)
                .init(device),

            embedding_size,
            action_embedding_size,
            num_timesteps: self.num_timesteps,
        }
    }
}

impl ARPredictor {
    /// # Shapes
    ///
    /// - emb: `[batch_size, num_timesteps, embedding_size]`
    /// - cond: `[batch_size, num_timesteps, action_embedding_size]`
    /// # Returns
    ///
    /// Predicted next embeddings of shape `[batch_size, num_timesteps, embedding_size]`
    pub fn forward(&self, emb: Tensor<3>, cond: Tensor<3>) -> Tensor<3> {
        let [batch_size, num_timesteps, embedding_size] = emb.dims();
        assert_eq!(embedding_size, self.embedding_size);
        assert!(num_timesteps <= self.num_timesteps);

        let [batch_size_cond, num_timesteps_cond, action_embedding_size] = cond.dims();
        assert_eq!(action_embedding_size, self.action_embedding_size);
        assert_eq!(batch_size_cond, batch_size);
        assert_eq!(num_timesteps_cond, num_timesteps);

        let emb = emb + self.emb_pos.val().slice_dim(1, 0..num_timesteps);

        let mut emb = self.emb_dropout.forward(emb);

        for block in self.blocks.iter() {
            emb = block.forward(emb, cond.clone());
        }

        let emb = self.norm_out.forward(emb);

        self.projector.forward(emb)
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        Tensor,
        tensor::{Distribution, assert_shape},
    };

    use crate::modules::ConditionalBlockConfig;

    use super::ARPredictorConfig;

    #[test]
    fn init_is_pos_emb_layernorm() {
        let device = Default::default();

        let predictor = ARPredictorConfig::new(ConditionalBlockConfig::new()).init(&device);

        let emb = Tensor::random(
            [1, predictor.num_timesteps, predictor.embedding_size],
            Distribution::Default,
            &device,
        );
        let cond = Tensor::random(
            [1, predictor.num_timesteps, predictor.action_embedding_size],
            Distribution::Default,
            &device,
        );

        let pos_emb_layernorm = predictor
            .norm_out
            .forward(predictor.emb_pos.val() + emb.clone());
        let pred_emb = predictor.forward(emb, cond);

        assert_shape!(
            pred_emb,
            [1, predictor.num_timesteps, predictor.embedding_size]
        );

        let pos_emb_layernorm = pos_emb_layernorm.try_into_vec_as::<f32>().unwrap();
        let pred_emb = pred_emb.try_into_vec_as::<f32>().unwrap();

        assert_eq!(pos_emb_layernorm, pred_emb);
    }

    #[test]
    #[should_panic]
    fn num_timesteps_limit() {
        let device = Default::default();

        let predictor = ARPredictorConfig::new(ConditionalBlockConfig::new()).init(&device);

        let num_timesteps = predictor.num_timesteps + 1;

        let emb = Tensor::random(
            [1, num_timesteps, predictor.embedding_size],
            Distribution::Default,
            &device,
        );
        let cond = Tensor::random(
            [1, num_timesteps, predictor.action_embedding_size],
            Distribution::Default,
            &device,
        );

        let _ = predictor.forward(emb, cond);
    }
}
