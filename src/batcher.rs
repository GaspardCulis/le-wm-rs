use burn::{Tensor, data::dataloader::batcher::Batcher, tensor::TensorData};

use crate::data::{IMAGE_CHANNELS, IMAGE_HEIGHT, IMAGE_WIDTH, TwoRoomItem, Window};

#[derive(Debug, Default)]
pub struct TwoRoomBatcher;

#[derive(Clone, Debug)]
pub struct TwoRoomBatch {
    pub pixels: Tensor<5>,
    // TODO
    // pub action: Tensor<3>,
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
                        Tensor::<2>::from_data(data, device)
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

        TwoRoomBatch {
            pixels: Tensor::cat(pixels, 0),
        }
    }
}
