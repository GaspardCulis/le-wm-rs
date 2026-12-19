use burn::{
    Tensor,
    config::Config,
    module::{Module, Param},
    nn::{Dropout, DropoutConfig},
    tensor::{Device, Distribution},
};

use crate::modules::{ConditionalBlock, ConditionalBlockConfig};

#[derive(Config, Debug)]
pub struct ARPredictorConfig {
    /// Attention context window size, the maximum amount of timesteps where attention is applied
    #[config(default = 3)]
    pub context_size: usize,
    /// The configured `embedding_size` will be used for configuring `ARPredictor`.
    /// Defaults to `ConditionalBlockConfig::new()`
    pub blocks_config: Option<ConditionalBlockConfig>,
    /// Number of attention+MLP blocks.
    #[config(default = 6)]
    pub num_blocks: usize,
    /// Dropout applied to the input embedding.
    #[config(default = 0.0)]
    pub emb_dropout: f64,
}

/// Auto-Regressive predictor.
#[derive(Module, Debug)]
pub struct ARPredictor {
    blocks: Vec<ConditionalBlock>,
    /// Responsible for encoding embedding temporal order.
    emb_pos: Param<Tensor<3>>,
    emb_dropout: Dropout,
    // Save these here to not have to recompute from param dims.
    embedding_size: usize,
    action_embedding_size: usize,
    context_size: usize,
}

impl ARPredictorConfig {
    pub fn init(&self, device: &Device) -> ARPredictor {
        let blocks_config = self
            .blocks_config
            .clone()
            .unwrap_or(ConditionalBlockConfig::new());

        let embedding_size = blocks_config.embedding_size;
        let action_embedding_size = blocks_config.action_embedding_size;

        ARPredictor {
            blocks: (0..self.num_blocks)
                .map(|_| blocks_config.init(device))
                .collect(),
            emb_pos: Param::from_tensor(Tensor::<3>::random(
                [1, self.context_size, embedding_size],
                Distribution::Normal(0.0, 1.0),
                device,
            )),
            emb_dropout: DropoutConfig::new(self.emb_dropout).init(),

            embedding_size,
            action_embedding_size,
            context_size: self.context_size,
        }
    }

    pub fn with_embedding_size(self, embedding_size: usize) -> Self {
        let blocks_config = self
            .blocks_config
            .unwrap_or(ConditionalBlockConfig::new())
            .with_embedding_size(embedding_size);

        Self {
            blocks_config: Some(blocks_config),
            ..self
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
        assert!(num_timesteps <= self.context_size);

        let [batch_size_cond, num_timesteps_cond, action_embedding_size] = cond.dims();
        assert_eq!(action_embedding_size, self.action_embedding_size);
        assert_eq!(batch_size_cond, batch_size);
        assert_eq!(num_timesteps_cond, num_timesteps);

        let emb = emb + self.emb_pos.val().slice_dim(1, 0..num_timesteps);

        let mut emb = self.emb_dropout.forward(emb);

        for block in self.blocks.iter() {
            emb = block.forward(emb, cond.clone());
        }

        emb
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        Tensor,
        tensor::{Distribution, assert_shape},
    };

    use super::ARPredictorConfig;

    #[test]
    fn init_is_emb_plus_pos_emb() {
        let device = Default::default();

        let predictor = ARPredictorConfig::new().init(&device);

        let emb = Tensor::random(
            [1, predictor.context_size, predictor.embedding_size],
            Distribution::Default,
            &device,
        );
        let cond = Tensor::random(
            [1, predictor.context_size, predictor.action_embedding_size],
            Distribution::Default,
            &device,
        );

        let emb_plus_pos_emb = predictor.emb_pos.val() + emb.clone();
        let pred_emb = predictor.forward(emb, cond);

        assert_shape!(
            pred_emb,
            [1, predictor.context_size, predictor.embedding_size]
        );

        let emb_plus_pos_emb = emb_plus_pos_emb.try_into_vec_as::<f32>().unwrap();
        let pred_emb = pred_emb.try_into_vec_as::<f32>().unwrap();

        assert_eq!(emb_plus_pos_emb, pred_emb);
    }

    #[test]
    #[should_panic(expected = "assertion failed: num_timesteps <= self.num_timesteps")]
    fn num_timesteps_limit() {
        let device = Default::default();

        let predictor = ARPredictorConfig::new().init(&device);

        let num_timesteps = predictor.context_size + 1;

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
