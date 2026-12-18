use burn::{Tensor, module::Module};

mod resnet;

pub use resnet::{ResnetStateEncoder, ResnetStateEncoderConfig};

/// # Generics
///
/// - D: State dimentionality + 1 (batch)
pub trait StateEncoder<const D: usize>: Module {
    /// # Shapes
    ///
    /// - state: `[batch_size, ..]`
    ///
    /// # Returns
    ///
    /// Encoded state of shape `[batch_size, embedding_size]`.
    fn forward(&self, state: Tensor<D>) -> Tensor<2>;
}
