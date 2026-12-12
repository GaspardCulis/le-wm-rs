use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::{Initializer, Linear, LinearConfig},
    tensor::Device,
};

#[derive(Config, Debug)]
pub struct AdaLNConfig {
    embedding_size: usize,
    action_embedding_size: usize,
    /// LayerNorm epsilon parameter
    #[config(default = 1e-6)]
    epsilon: f32,
}

#[derive(Module, Debug)]
pub struct AdaLN {
    linear: Linear,
    embedding_size: usize,
    epsilon: f32,
}

impl AdaLNConfig {
    pub fn init(&self, device: &Device) -> AdaLN {
        AdaLN {
            linear: LinearConfig::new(self.action_embedding_size, self.embedding_size * 2)
                .with_initializer(Initializer::Zeros) // As specified by the paper, consider actions noisy at the start of training
                .init(device),
            embedding_size: self.embedding_size,
            epsilon: self.epsilon,
        }
    }
}

impl AdaLN {
    /// # Arguments
    ///
    /// - x: Encoder state embedding
    /// - cond: Encoded actions embedding
    ///
    /// # Shapes
    ///
    /// - x: `[batch_size, num_timesteps, embedding_size]`
    /// - cond: `[batch_size, num_timesteps, action_embedding_size]`
    pub fn forward(&self, x: Tensor<3>, cond: Tensor<3>) -> Tensor<3> {
        let [factor, offset] = {
            let factor_offset = self.linear.forward(cond); // [B, T, d*2]

            factor_offset
                .split(self.embedding_size, 2)
                .try_into()
                .unwrap()
        };

        let norm = self.layer_norm(x);

        norm * (1.0 + factor) + offset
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
    /// Zero-initialized AdaLN should return layer_norm(x)
    fn zero_init() {
        let device = Default::default();

        let adaln = AdaLNConfig::new(4, 3).init(&device);

        let x = Tensor::from_floats([[[2.0, 3.0, 5.0, 7.0]]], &device);
        let cond = Tensor::from_floats([[[11.0, 17.0, 29.0]]], &device);

        let out = adaln.forward(x.clone(), cond);
        let layer_norm = adaln.layer_norm(x);

        assert_shape!(out, [1, 1, 4]);
        assert_shape!(layer_norm, [1, 1, 4]);

        let out = out.try_into_vec_as::<f32>().unwrap();
        let layer_norm = layer_norm.try_into_vec_as::<f32>().unwrap();

        assert_eq!((layer_norm[0] * 1000.0).round() / 1000.0, -1.172);
        assert_eq!(out, layer_norm);
    }
}
