use burn::{Tensor, module::Module};

mod resnet;

pub use resnet::{ResnetStateEncoder, ResnetStateEncoderConfig};

pub trait StateEncoder: Module {
    /// # Shapes
    ///
    /// - state: `[batch_size, ..]`
    ///
    /// # Returns
    ///
    /// Encoded state of shape `[batch_size, embedding_size]`.
    fn forward<const D: usize>(&self, state: Tensor<D>) -> Tensor<2>;
}
