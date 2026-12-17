use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::{BatchNorm, BatchNormConfig, Gelu, Linear, LinearConfig},
    tensor::Device,
};

#[derive(Config, Debug)]
pub struct ProjectorConfig {
    #[config(default = 192)]
    embedding_size: usize,
    /// Determines the hidden layer size from `embedding_size * hidden_scale`.
    #[config(default = 8)]
    hidden_scale: usize,
}

/// Used to project to `StateEncoder` enbeddings by `ARPredictor`, which outputs are constrained by attention blocks final `BatchNorm` layer.
#[derive(Module, Debug)]
pub struct Projector {
    linear_in: Linear,
    batch_norm: BatchNorm,
    gelu: Gelu,
    linear_out: Linear,
}

impl ProjectorConfig {
    pub fn init(&self, device: &Device) -> Projector {
        let hidden_size = self.embedding_size * self.hidden_scale;

        Projector {
            linear_in: LinearConfig::new(self.embedding_size, hidden_size).init(device),
            batch_norm: BatchNormConfig::new(hidden_size).init(device),
            gelu: Gelu::new(),
            linear_out: LinearConfig::new(hidden_size, self.embedding_size).init(device),
        }
    }
}

impl Projector {
    /// # Shapes
    ///
    /// - emb: `[batch_size, num_timesteps, embedding_size]`
    ///
    /// # Returns
    ///
    /// Projected embedding of shape `[batch_size, num_timesteps, embedding_size]`.
    pub fn forward(&self, emb: Tensor<3>) -> Tensor<3> {
        let [batch_size, num_timesteps, embedding_size] = emb.dims();

        let x = self.linear_in.forward(emb);

        let x = x.reshape([batch_size * num_timesteps, embedding_size]);
        let x = self.batch_norm.forward(x);
        let x = x.reshape([batch_size, num_timesteps, embedding_size]);

        let x = self.gelu.forward(x);

        self.linear_out.forward(x)
    }
}
