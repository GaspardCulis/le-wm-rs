use burn::data::dataset::{Dataset, DatasetError};
use hdf5_pure::File;

pub const IMAGE_CHANNELS: usize = 3;
pub const IMAGE_WIDTH: usize = 224;
pub const IMAGE_HEIGHT: usize = 224;
pub const IMAGE_SIZE_BYTES: usize = IMAGE_CHANNELS * IMAGE_WIDTH * IMAGE_HEIGHT;

pub type Window<T> = Vec<T>;

#[derive(Debug)]
pub struct TwoRoomDataset {
    /// The amount of timesteps in the context window
    window_size: u64,
    /// A precomputed vector of all valid window start indexes
    valid_window_indexes: Vec<u64>,
    file: File,
    handles: Handles,
}

#[derive(Debug)]
struct Handles {
    ep_len: hdf5_pure::Dataset,
    ep_offset: hdf5_pure::Dataset,
    ep_idx: hdf5_pure::Dataset,
    pixels: hdf5_pure::Dataset,
    action: hdf5_pure::Dataset,
}

/// Start with the essentials
#[derive(Debug)]
pub struct TwoRoomItem {
    pub pixels: [u8; IMAGE_SIZE_BYTES],
    pub action: [f32; 2],
}

fn compute_valid_window_indexes(handles: &Handles, window_size: u64) -> Vec<u64> {
    let mut valid_window_indexes = Vec::new();

    let episode_lengths = handles.ep_len.read_i32().unwrap();
    let episode_offsets = handles.ep_offset.read_i64().unwrap();

    for (ep_len, ep_offset) in episode_lengths.into_iter().zip(episode_offsets) {
        let ep_len = ep_len as u64;
        if ep_len >= window_size {
            let valid_window_count = ep_len - window_size + 1;
            for timestep_offset in 0..valid_window_count {
                valid_window_indexes.push(ep_offset as u64 + timestep_offset);
            }
        }
    }

    valid_window_indexes
}

impl TwoRoomDataset {
    pub fn load<P: AsRef<std::path::Path>>(path: P, window_size: u64) -> Self {
        let file = File::open_streaming(path).unwrap();
        let handles = Handles::new(&file);

        let valid_window_indexes = compute_valid_window_indexes(&handles, window_size);

        Self {
            window_size,
            valid_window_indexes,
            file,
            handles,
        }
    }
}

impl Dataset<Vec<TwoRoomItem>> for TwoRoomDataset {
    fn get(&self, index: usize) -> Result<Window<TwoRoomItem>, DatasetError> {
        let mut items = Vec::with_capacity(self.window_size as usize);
        let window_index = self.valid_window_indexes[index];

        let pixels_rows = self
            .handles
            .pixels
            .read_u8_rows(window_index, self.window_size)
            .unwrap();
        let action_rows = self
            .handles
            .action
            .read_f32_rows(window_index, self.window_size)
            .unwrap();

        for i in 0..self.window_size as usize {
            let action_idx = i * 2;
            let action = [action_rows[action_idx], action_rows[action_idx + 1]];

            let pixels_idx = i * IMAGE_SIZE_BYTES;
            let mut pixels = [0; IMAGE_SIZE_BYTES];

            pixels.copy_from_slice(&pixels_rows[pixels_idx..(pixels_idx + IMAGE_SIZE_BYTES)]);

            items.push(TwoRoomItem { pixels, action });
        }

        Ok(items)
    }

    fn len(&self) -> usize {
        self.valid_window_indexes.len()
    }
}

impl Handles {
    fn new(file: &File) -> Self {
        Self {
            ep_len: file.dataset("ep_len").unwrap(),
            ep_offset: file.dataset("ep_offset").unwrap(),
            ep_idx: file.dataset("ep_idx").unwrap(),
            pixels: file.dataset("pixels").unwrap(),
            action: file.dataset("action").unwrap(),
        }
    }
}

#[cfg(test)]
mod tests {
    use burn::data::dataset::Dataset as _;

    use crate::data::TwoRoomDataset;

    const DATASET_PATH: &str = "./data/tworoom_deflate.h5";

    #[test]
    fn len_correct() {
        let dataset = TwoRoomDataset::load(DATASET_PATH, 4);

        assert_eq!(dataset.len(), 890_809);
    }

    #[test]
    fn episode_bounds_consistent() {
        let dataset = TwoRoomDataset::load(DATASET_PATH, 4);

        let episode_lengths = dataset.handles.ep_len.read_i32().unwrap();
        let episode_offsets = dataset.handles.ep_offset.read_i64().unwrap();
        let episode_indexes = dataset.handles.ep_idx.read_i32().unwrap();

        for (ep_len, ep_start_index) in episode_lengths.into_iter().zip(episode_offsets) {
            let ep_end_index = ep_start_index as i32 + ep_len - 1;

            assert_eq!(
                episode_indexes[ep_start_index as usize],
                episode_indexes[ep_end_index as usize]
            );
        }
    }

    #[test]
    fn window_indexes_valid() {
        let dataset = TwoRoomDataset::load(DATASET_PATH, 4);

        let episode_indexes = dataset.handles.ep_idx.read_i32().unwrap();

        for valid_window_index in dataset.valid_window_indexes {
            let valid_window_index = valid_window_index as usize;
            assert_eq!(
                episode_indexes[valid_window_index],
                episode_indexes[valid_window_index + dataset.window_size as usize - 1]
            );
        }
    }
}
