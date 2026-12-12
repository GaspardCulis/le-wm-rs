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
    /// Compute the predictor loss for predicted `next_emb` of timestep `num_timesteps + 1`, inferred from `num_timesteps` encoder outputs `emb`
    ///
    /// # Shapes
    ///
    /// - emb: [batch_size, num_timesteps, embedding_size]
    /// - next_emb: [batch_size, embedding_size]
    pub fn forward(&self, emb: Tensor<3>, pred_emb: Tensor<2>) -> Tensor<1> {
        let target_emb = emb.clone().select_dim::<2>(1, -1); // [batch_size, embedding_size]
        let mse = (pred_emb - target_emb).square().mean();
        let sigreg = self.sigreg.forward(emb);

        mse + self.lambda * sigreg
    }
}
