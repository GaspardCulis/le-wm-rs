use burn::{Tensor, data::dataloader::batcher::Batcher, tensor::TensorData};

use crate::data::{IMAGE_CHANNELS, IMAGE_HEIGHT, IMAGE_WIDTH, TwoRoomItem, Window};

#[derive(Debug, Default, Clone)]
pub struct TwoRoomBatcher;

#[derive(Clone, Debug)]
pub struct TwoRoomBatch {
    /// `[batch_size, num_timesteps, img_channels, img_width, img_height]`
    pub pixels: Tensor<5>,
    /// `[batch_size, num_timesteps, action_size * frameskip]`
    pub actions: Tensor<3>,
}

impl Batcher<Window<TwoRoomItem>, TwoRoomBatch> for TwoRoomBatcher {
    fn batch(
        &self,
        items: Vec<Window<TwoRoomItem>>,
        device: &burn::prelude::Device,
    ) -> TwoRoomBatch {
        let pixels = items
            .iter()
            .map(|window| {
                let window = window
                    .into_iter()
                    .map(|item| TensorData::from(item.pixels.as_slice()).convert::<f32>())
                    .map(|data| {
                        Tensor::<1>::from_data(data, device)
                            .reshape([
                                1, // batch
                                1, // window
                                IMAGE_HEIGHT,
                                IMAGE_WIDTH,
                                IMAGE_CHANNELS,
                            ])
                            // Reshape for convolutions right away
                            .permute([0, 1, 4, 3, 2])
                    })
                    // normalize
                    .map(|tensor| tensor / 255)
                    .collect();

                Tensor::cat(window, 1)
            })
            .collect();

        let actions = items
            .iter()
            .map(|window_actions| {
                let window_actions = window_actions
                    .into_iter()
                    .map(|item| {
                        let timestep_actions = item
                            .actions
                            .iter()
                            .map(|action| Tensor::<1>::from_floats(*action, device))
                            .map(|action| action.reshape([1, 1, 2]))
                            .collect();

                        Tensor::cat(timestep_actions, 2)
                    })
                    .collect();

                Tensor::cat(window_actions, 1)
            })
            .collect();

        TwoRoomBatch {
            pixels: Tensor::cat(pixels, 0),
            actions: Tensor::cat(actions, 0),
        }
    }
}
