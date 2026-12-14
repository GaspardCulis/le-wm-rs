use burn::data::dataset::Dataset;

mod data;
mod loss;
mod modules;

fn main() {
    let dataset = data::TwoRoomDataset::load("./data/tworoom_deflate.h5", 3);

    let len = dataset.len();
    for i in 0..len {
        print!("\r{i}/{len}");
        dataset.get(i).unwrap();
    }
}
