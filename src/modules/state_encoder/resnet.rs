use burn::{Tensor, config::Config, module::Module, tensor::Device};
use resnet_burn::ResNet;

#[derive(Config, Debug)]
pub struct ResnetStateEncoderConfig {
    #[config(default = 192)]
    embedding_size: usize,
}

/// ResNet18 `StateEncoder` wrapper.
#[derive(Module, Debug)]
pub struct ResnetStateEncoder {
    resnet: ResNet,
}

impl ResnetStateEncoderConfig {
    pub fn init(&self, device: &Device) -> ResnetStateEncoder {
        ResnetStateEncoder {
            resnet: ResNet::resnet18(self.embedding_size, device),
        }
    }
}

impl super::StateEncoder for ResnetStateEncoder {
    /// # Shapes
    ///
    /// - state: `[batch_size, img_channels, img_width, img_height]`
    ///
    /// # Returns
    ///
    /// Embedding batch of shape `[batch_size, embedding_size]`.
    fn forward<const D: usize>(&self, state: Tensor<D>) -> Tensor<2> {
        let [batch_size, img_channels, img_width, img_height] = state
            .dims()
            .as_ref()
            .try_into()
            .expect("Invalid input dimensions");

        let state = state.reshape([batch_size, img_channels, img_width, img_height]);

        self.resnet.forward(state)
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        Tensor,
        tensor::{Distribution, assert_shape},
    };

    use crate::modules::state_encoder::StateEncoder as _;

    use super::ResnetStateEncoderConfig;

    #[test]
    fn forward_simple() {
        let device = Default::default();

        let encoder = ResnetStateEncoderConfig::new()
            .with_embedding_size(192)
            .init(&device);

        let x = Tensor::<4>::random([2, 3, 64, 64], Distribution::Default, &device);

        let y = encoder.forward(x);

        assert_shape!(y, [2, 192]);
    }
}
