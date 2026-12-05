use burn::data::dataset::{Dataset, DatasetError};
use hdf5_pure::File;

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
    pixels: hdf5_pure::Dataset,
    action: hdf5_pure::Dataset,
}

/// Start with the essentials
#[derive(Debug)]
pub struct TwoRoomItem {
    pixels: [[[u8; 3]; 224]; 224],
    action: [f32; 2],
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
    fn get(&self, index: usize) -> Result<Vec<TwoRoomItem>, DatasetError> {
        let mut items = Vec::with_capacity(self.window_size as usize);
        let window_index = self.valid_window_indexes[index];

        let pixels_rows = self
            .handles
            .pixels
            .read_u8_rows(window_index, self.window_size)
            .unwrap();
        let action_rows = self
            .handles
            .pixels
            .read_f32_rows(window_index, self.window_size)
            .unwrap();

        for i in 0..action_rows.len() / 2 {
            let action_idx = i * 2;
            let action = [action_rows[action_idx], action_rows[action_idx + 1]];

            let pixels_idx = i * 224 * 224 * 3;
            let mut pixels = [[[0u8; 3]; 224]; 224];

            for x in 0..224 {
                for y in 0..224 {
                    for c in 0..3 {
                        pixels[x][y][c] = pixels_rows[pixels_idx + (224 * 3 * x) + (3 * y) + c];
                    }
                }
            }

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
            pixels: file.dataset("pixels").unwrap(),
            action: file.dataset("action").unwrap(),
        }
    }
}
