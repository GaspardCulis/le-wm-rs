mod sigreg;

use burn::{Tensor, config::Config, module::Module, tensor::Device};

pub use sigreg::{SIGReg, SIGRegConfig};

#[derive(Config, Debug)]
pub struct LeWMLossConfig {
    #[config(default = 0.1)]
    pub lambda: f32,
    /// Defaults to `SIGRegConfig::new()`.
    pub sigreg: Option<SIGRegConfig>,
}

#[derive(Module, Debug)]
pub struct LeWMLoss {
    sigreg: SIGReg,
    lambda: f32,
}

#[derive(Module, Debug)]
pub struct LeWMLossOutput {
    /// Combined `MSE + λ*SIGReg` training objective of shape `[1]`.
    pub objective: Tensor<1>,
    /// SIGReg loss of shape `[1]`.
    pub sigreg: Tensor<1>,
    /// Next embedding prediciton MSE loss of shape `[1]`.
    pub prediction: Tensor<1>,
}

impl LeWMLossConfig {
    pub fn init(&self, device: &Device) -> LeWMLoss {
        let sigreg = self.sigreg.clone().unwrap_or(SIGRegConfig::new());

        LeWMLoss {
            sigreg: sigreg.init(device),
            lambda: self.lambda,
        }
    }

    pub fn with_embedding_size(self, embedding_size: usize) -> Self {
        let sigreg = self
            .sigreg
            .unwrap_or(SIGRegConfig::new())
            .with_embedding_size(embedding_size);

        Self {
            sigreg: Some(sigreg),
            ..self
        }
    }
}

impl LeWMLoss {
    /// Compute the predictor loss for predicted `predictor_emb` from `encoder_emb` encoder outputs
    ///
    /// # Shapes
    ///
    /// - predictor_emb: `[batch_size, num_timesteps, embedding_size]`
    /// - encoder_emb: `[batch_size, num_timesteps + 1, embedding_size]`
    pub fn forward(&self, predictor_emb: Tensor<3>, encoder_emb: Tensor<3>) -> LeWMLossOutput {
        let target_emb = encoder_emb.clone().slice_dim(1, 1..); // [batch_size, num_timesteps, embedding_size]
        let mse = (predictor_emb - target_emb).square().mean();
        let sigreg = self.sigreg.forward(encoder_emb);

        let loss = mse.clone() + self.lambda * sigreg.clone();

        LeWMLossOutput {
            objective: loss,
            sigreg,
            prediction: mse,
        }
    }
}
