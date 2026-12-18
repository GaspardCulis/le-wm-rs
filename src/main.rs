use burn::{
    Tensor,
    data::{dataloader::batcher::Batcher, dataset::Dataset},
    tensor::Distribution,
};

use crate::{
    data::TwoRoomBatcher,
    model::{LeWorldModel, LeWorldModelConfig},
    modules::{ARPredictorConfig, ActionEncoderConfig, ResnetStateEncoderConfig},
};

mod data;
mod loss;
mod model;
mod modules;

fn main() {
    let device = Default::default();

    let lewm = LeWorldModelConfig::new(2).init(&device);

    let dataset = data::TwoRoomDataset::load("./data/tworoom_deflate.h5", 3);
    let batcher = TwoRoomBatcher;

    let len = dataset.len();
    for i in 0..len {
        println!("\r{i}/{len}");
        let item = dataset.get(i).unwrap();
        let item = batcher.batch(vec![item], &device);

        let actions = Tensor::random([1, 3, 2 * 5], Distribution::Default, &device);
        let pred = lewm.forward(item.pixels, actions);
    }
}
