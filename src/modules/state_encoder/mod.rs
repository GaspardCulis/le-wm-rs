use burn::{Tensor, module::Module};

mod resnet;

pub use resnet::{ResnetStateEncoder, ResnetStateEncoderConfig};

pub trait StateEncoder<const D: usize>: Module {
    /// Trait to implement for the state encoder/embedder.
    /// Last layer should be a LayerNorm.
    ///
    /// # Arguments
    ///
    /// - state: batched raw state.
    ///
    /// # Returns
    ///
    /// Encoded state of shape `[batch_size, embedding_size]`.
    fn forward(&self, state: Tensor<D>) -> Tensor<2>;
}
