mod sigreg;

use burn::{Tensor, config::Config, module::Module, tensor::Device};
use sigreg::SIGReg;

use crate::loss::sigreg::SIGRegConfig;

#[derive(Config, Debug)]
pub struct LeWMLossConfig {
    #[config(default = 0.1)]
    lambda: f32,
    sigreg: SIGRegConfig,
}

#[derive(Module, Debug)]
pub struct LeWMLoss {
    sigreg: SIGReg,
    lambda: f32,
}

impl LeWMLossConfig {
    pub fn init(&self, device: &Device) -> LeWMLoss {
        LeWMLoss {
            sigreg: self.sigreg.init(device),
            lambda: self.lambda,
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
    pub fn forward(&self, predictor_emb: Tensor<3>, encoder_emb: Tensor<3>) -> Tensor<1> {
        let target_emb = encoder_emb.clone().slice_dim(1, 1..); // [batch_size, num_timesteps, embedding_size]
        let mse = (predictor_emb - target_emb).square().mean();
        let sigreg = self.sigreg.forward(encoder_emb);

        mse + self.lambda * sigreg
    }
}
