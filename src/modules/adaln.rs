use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::{Initializer, Linear, LinearConfig, activation::SiLU},
    tensor::Device,
};

#[derive(Config, Debug)]
pub struct AdaLNConfig {
    pub embedding_size: usize,
    pub action_embedding_size: usize,
    /// LayerNorm epsilon parameter
    #[config(default = 1e-6)]
    pub epsilon: f32,
}

/// AdaLN-Zero
#[derive(Module, Debug)]
pub struct AdaLN {
    linear: Linear,
    silu: SiLU,
    embedding_size: usize,
    epsilon: f32,
}

impl AdaLNConfig {
    pub fn init(&self, device: &Device) -> AdaLN {
        AdaLN {
            linear: LinearConfig::new(self.action_embedding_size, self.embedding_size * 3)
                .with_initializer(Initializer::Zeros) // As specified by the paper, consider actions noisy at the start of training
                .init(device),
            silu: SiLU::new(),
            embedding_size: self.embedding_size,
            epsilon: self.epsilon,
        }
    }
}

impl AdaLN {
    /// Apply AdaLN-Zero to a given function.
    ///
    /// # Arguments
    ///
    /// - x: Encoder state embedding.
    /// - cond: Encoded actions embedding.
    /// - f: The fonction to apply AdaLN-Zero to, with input  and output shape `[batch_size, num_timesteps, embedding_size]`.
    ///
    /// # Shapes
    ///
    /// - x: `[batch_size, num_timesteps, embedding_size]`
    /// - cond: `[batch_size, num_timesteps, action_embedding_size]`
    ///
    /// # Returns
    ///
    /// Tensor of shape `[batch_size, num_timesteps, embedding_size]`
    pub fn forward_apply(
        &self,
        x: Tensor<3>,
        cond: Tensor<3>,
        f: impl FnOnce(Tensor<3>) -> Tensor<3>,
    ) -> Tensor<3> {
        let [gate, scale, shift] = {
            let factor_offset = self.linear.forward(self.silu.forward(cond)); // [B, T, d*3]

            factor_offset.chunk(3, -1).try_into().unwrap()
        };

        let norm = self.layer_norm(x.clone());

        x + gate * f(norm * (1.0 + scale) + shift)
    }

    /// Unparameterized LayerNorm
    fn layer_norm(&self, x: Tensor<3>) -> Tensor<3> {
        let mean = x.clone().mean_dim(-1); // [B, T, 1]
        let var = (x.clone() - mean.clone()).square().mean_dim(-1);

        (x - mean) / (var + self.epsilon).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::assert_shape;

    use super::*;

    #[test]
    fn layernorm() {
        let device = Default::default();

        let adaln = AdaLNConfig::new(4, 3).init(&device);

        let x = Tensor::from_floats([[[2.0, 3.0, 5.0, 7.0]]], &device);

        let layer_norm = adaln.layer_norm(x);

        assert_shape!(layer_norm, [1, 1, 4]);

        let layer_norm = layer_norm.try_into_vec_as::<f32>().unwrap();

        assert_eq!((layer_norm[0] * 1000.0).round() / 1000.0, -1.172);
    }

    #[test]
    /// Zero-initialized AdaLN should return x
    fn zero_init() {
        let device = Default::default();

        let adaln = AdaLNConfig::new(4, 3).init(&device);

        let x = Tensor::from_floats([[[2.0, 3.0, 5.0, 7.0]]], &device);
        let cond = Tensor::from_floats([[[11.0, 17.0, 29.0]]], &device);

        let out = adaln.forward_apply(x.clone(), cond, |x| x * 69.0);

        assert_shape!(out, [1, 1, 4]);

        let x = x.try_into_vec_as::<f32>().unwrap();
        let out = out.try_into_vec_as::<f32>().unwrap();

        assert_eq!(out, x);
    }
}
