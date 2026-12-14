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
    embedding_size: usize,
    #[config(default = 192)]
    action_embedding_size: usize,
    /// Amount of attention heads
    #[config(default = 16)]
    num_heads: usize,
    /// Size of the MLP hidden layer
    #[config(default = 2048)]
    mlp_size: usize,
    /// Dropout probability
    #[config(default = 0.1)]
    dropout: f64,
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
            attention: MultiHeadAttentionConfig::new(self.embedding_size, self.num_heads)
                .with_dropout(self.dropout)
                .init(device),
            mlp: PositionWiseFeedForwardConfig::new(self.embedding_size, self.mlp_size)
                .with_dropout(self.dropout)
                .with_activation(ActivationConfig::Gelu)
                .init(device),
            adaln_attention: AdaLNConfig::new(self.embedding_size, self.action_embedding_size)
                .init(device),
            adaln_mlp: AdaLNConfig::new(self.embedding_size, self.action_embedding_size)
                .init(device),
        }
    }
}

impl ConditionalBlock {
    /// # Shapes
    ///
    /// - emb: `[batch_size, num_timesteps, embedding_size]`
    /// - cond: `[batch_size, num_timesteps, action_embedding_size]`
    ///
    /// # Returns
    ///
    /// Predicted next embeddings of shape `[batch_size, num_timesteps, embedding_size]`
    pub fn forward(&self, emb: Tensor<3>, cond: Tensor<3>) -> Tensor<3> {
        let batch_size = emb.dims()[0];
        let seq_length = emb.dims()[1];
        let mask_attn = generate_autoregressive_mask(batch_size, seq_length, &emb.device());

        let x = emb;

        let x = self.adaln_attention.forward_apply(x, cond.clone(), |x| {
            let x = MhaInput::self_attn(x).mask_attn(mask_attn);

            self.attention.forward(x).context
        });

        self.adaln_mlp
            .forward_apply(x, cond, |x| self.mlp.forward(x))
    }
}
