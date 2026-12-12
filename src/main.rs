use burn::data::dataset::Dataset;

mod adaln;
mod batcher;
mod data;
mod loss;

fn main() {
    let dataset = data::TwoRoomDataset::load("./data/tworoom_deflate.h5", 3);

    let len = dataset.len();
    for i in 0..len {
        print!("\r{i}/{len}");
        dataset.get(i).unwrap();
    }
}
