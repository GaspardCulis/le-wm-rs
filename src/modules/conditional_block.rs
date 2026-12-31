use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::{
        activation::ActivationConfig,
        attention::{
            MhaInput, MultiHeadAttention, MultiHeadAttentionConfig, generate_autoregressive_mask,
        },
        transformer::{PositionWiseFeedForward, PositionWiseFeedForwardConfig},
    },
    tensor::Device,
};

use crate::modules::{AdaLN, AdaLNConfig};

/// `head_size` cannot be defined with Burn and defaults to `d_model / n_heads`.
#[derive(Config, Debug)]
pub struct ConditionalBlockConfig {
    #[config(default = 192)]
    pub embedding_dim: usize,
    #[config(default = 192)]
    pub action_embedding_dim: usize,
    /// Amount of attention heads
    #[config(default = 16)]
    pub num_heads: usize,
    /// Size of an attention head
    #[config(default = 64)]
    pub head_dim: usize,
    /// Size of the MLP hidden layer
    #[config(default = 2048)]
    pub mlp_dim: usize,
    /// Dropout probability
    #[config(default = 0.1)]
    pub dropout: f64,
}

#[derive(Module, Debug)]
pub struct ConditionalBlock {
    attention: MultiHeadAttention,
    mlp: PositionWiseFeedForward,
    adaln_attention: AdaLN,
    adaln_mlp: AdaLN,
}

impl ConditionalBlockConfig {
    pub fn init(&self, device: &Device) -> ConditionalBlock {
        ConditionalBlock {
            attention: MultiHeadAttentionConfig::new(self.embedding_dim, self.num_heads)
                .with_dropout(self.dropout)
                .with_d_k(self.head_dim)
                .init(device),
            mlp: PositionWiseFeedForwardConfig::new(self.embedding_dim, self.mlp_dim)
                .with_dropout(self.dropout)
                .with_activation(ActivationConfig::Gelu)
                .init(device),
            adaln_attention: AdaLNConfig::new(self.embedding_dim, self.action_embedding_dim)
                .init(device),
            adaln_mlp: AdaLNConfig::new(self.embedding_dim, self.action_embedding_dim).init(device),
        }
    }
}

impl ConditionalBlock {
    /// # Shapes
    ///
    /// - emb: `[batch_size, num_timesteps, embedding_dim]`
    /// - cond: `[batch_size, num_timesteps, action_embedding_dim]`
    ///
    /// # Returns
    ///
    /// Predicted next embeddings of shape `[batch_size, num_timesteps, embedding_dim]`
    pub fn forward(&self, emb: Tensor<3>, cond: Tensor<3>) -> Tensor<3> {
        let x = emb;

        let x = self
            .adaln_attention
            .forward_apply(x, cond.clone(), |x| self.forward_attention(x));

        self.adaln_mlp
            .forward_apply(x, cond, |x| self.mlp.forward(x))
    }

    /// Forward attention layer using autoregressive mask.
    ///
    /// # Shapes
    ///
    /// - emb : `[batch_size, num_timesteps, embedding_dim]`
    fn forward_attention(&self, emb: Tensor<3>) -> Tensor<3> {
        let [batch_size, seq_length, _] = emb.dims();
        let mask_attn = generate_autoregressive_mask(batch_size, seq_length, &emb.device());

        let x = MhaInput::self_attn(emb).mask_attn(mask_attn);

        self.attention.forward(x).context
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        Tensor,
        tensor::{Distribution, assert_shape, s},
    };

    use super::ConditionalBlockConfig;

    #[test]
    fn init_is_identity() {
        let device = Default::default();

        let embedding_dim = 32;
        let action_embedding_dim = 24;
        let block = ConditionalBlockConfig::new()
            .with_embedding_dim(embedding_dim)
            .with_action_embedding_dim(action_embedding_dim)
            .init(&device);

        let emb = Tensor::<3>::random(
            [1, 3, embedding_dim],
            Distribution::Uniform(0.0, 1.0),
            &device,
        );
        let cond = Tensor::<3>::random(
            [1, 3, action_embedding_dim],
            Distribution::Uniform(0.0, 1.0),
            &device,
        );

        let pred_emb = block.forward(emb.clone(), cond);

        assert_shape!(pred_emb, [1, 3, embedding_dim]);

        let emb = emb.try_into_vec_as::<f32>().unwrap();
        let pred_emb = pred_emb.try_into_vec_as::<f32>().unwrap();

        assert_eq!(emb, pred_emb);
    }

    #[test]
    fn attention_mask_no_cheat() {
        let device = Default::default();

        let embedding_dim = 32;
        let block = ConditionalBlockConfig::new()
            .with_embedding_dim(embedding_dim)
            .init(&device);

        let emb = Tensor::<3>::random([1, 3, embedding_dim], Distribution::Default, &device);

        let pred_emb_1 = block.forward_attention(emb.clone());

        assert_shape!(pred_emb_1, [1, 3, embedding_dim]);

        // Change last timestep embedding
        let new_last_embedding =
            Tensor::random([1, 1, embedding_dim], Distribution::Default, &device);
        let emb = emb.slice_assign(s![0, -1, ..], new_last_embedding);

        let pred_emb_2 = block.forward_attention(emb);

        let pe_1_t0 = pred_emb_1
            .clone()
            .slice(s![0, 0, ..])
            .try_into_vec_as::<f32>()
            .unwrap();
        let pe_1_t1 = pred_emb_1
            .clone()
            .slice(s![0, 1, ..])
            .try_into_vec_as::<f32>()
            .unwrap();
        let pe_1_t2 = pred_emb_1
            .slice(s![0, 2, ..])
            .try_into_vec_as::<f32>()
            .unwrap();

        let pe_2_t0 = pred_emb_2
            .clone()
            .slice(s![0, 0, ..])
            .try_into_vec_as::<f32>()
            .unwrap();
        let pe_2_t1 = pred_emb_2
            .clone()
            .slice(s![0, 1, ..])
            .try_into_vec_as::<f32>()
            .unwrap();
        let pe_2_t2 = pred_emb_2
            .slice(s![0, 2, ..])
            .try_into_vec_as::<f32>()
            .unwrap();

        assert_eq!(pe_1_t0, pe_2_t0);
        assert_eq!(pe_1_t1, pe_2_t1);
        assert_ne!(pe_1_t2, pe_2_t2);
    }
}
