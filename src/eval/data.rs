use burn::{Tensor, data::dataloader::batcher::Batcher, tensor::TensorData};

use crate::dataset::{LeWMDatasetBatcher, LeWMDatasetItem, Window};

#[derive(Debug, Clone)]
pub struct LeWMProbingInput {
    /// `[batch_size, num_timesteps, img_channels, img_width, img_height]`
    pub pixels: Tensor<5>,
    /// `[batch_size, num_timesteps, state_size]`
    pub state: Tensor<3>,
}

#[derive(Debug, Clone)]
pub struct LeWMProbingBatcher {
    dataset_batcher: LeWMDatasetBatcher,
    state_dim: usize,
}

impl LeWMProbingBatcher {
    pub fn new(state_dim: usize) -> Self {
        Self {
            dataset_batcher: LeWMDatasetBatcher,
            state_dim,
        }
    }
}

impl Batcher<Window<LeWMDatasetItem>, LeWMProbingInput> for LeWMProbingBatcher {
    fn batch(
        &self,
        items: Vec<Window<LeWMDatasetItem>>,
        device: &burn::prelude::Device,
    ) -> LeWMProbingInput {
        let state = items
            .iter()
            .map(|window| {
                let window = window
                    .into_iter()
                    .map(|item| TensorData::from(item.state.as_slice()))
                    .map(|data| {
                        Tensor::<1>::from_data(data, device).reshape([
                            1, // batch
                            1, // window
                            self.state_dim,
                        ])
                    })
                    .map(|tensor| tensor / 224.0)
                    .collect();

                Tensor::cat(window, 1)
            })
            .collect();

        let train_item = self.dataset_batcher.batch(items, device);

        LeWMProbingInput {
            pixels: train_item.pixels,
            state: Tensor::cat(state, 0),
        }
    }
}
