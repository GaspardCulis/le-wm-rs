use std::{io::Read as _, process::Command};

use burn::data::dataset::{Dataset, DatasetError};
use hdf5_pure::File;

mod batcher;

pub use batcher::LeWMDatasetBatcher;

use crate::normalizer::Normalizer;

pub const IMAGE_CHANNELS: usize = 3;
pub const IMAGE_WIDTH: usize = 224;
pub const IMAGE_HEIGHT: usize = 224;
pub const IMAGE_SIZE_BYTES: usize = IMAGE_CHANNELS * IMAGE_WIDTH * IMAGE_HEIGHT;

pub type Window<T> = Vec<T>;

/// Loader for official datasets found at [huggingface.co/datasets/quentinll](https://huggingface.co/datasets/quentinll).
/// I converted these datasets at [huggingface.co/zozo-dejante/datasets/le-wm](https://huggingface.co/zozo-dejante/datasets/le-wm) using the deflate compression for "pixels", normalized column names and limited to 10 000 episodes.
///
/// Required column ids are :
/// - ep_len
/// - ep_offset
/// - ep_idx
/// - pixel
/// - action
#[derive(Debug)]
pub struct LeWMDataset {
    /// The amount of timesteps in the context window, add 1 for training
    window_size: usize,
    /// Amount of frames to skip
    frameskip: usize,
    /// A precomputed vector of all valid window start indexes
    valid_window_indexes: Vec<u64>,
    file: File,
    handles: Handles,

    action_normalizer: Normalizer,
    state_normalizer: Normalizer,
}

#[derive(Debug, Clone)]
struct Handles {
    ep_len: hdf5_pure::Dataset,
    ep_offset: hdf5_pure::Dataset,
    pixels: hdf5_pure::Dataset,
    action: hdf5_pure::Dataset,
    state: hdf5_pure::Dataset,
}

/// Start with the essentials
#[derive(Debug, Clone)]
pub struct LeWMDatasetItem {
    pub pixels: Vec<u8>,
    /// Of length `frameskip`
    pub actions: Vec<[f32; 2]>,
    pub state: Vec<f32>,
}

fn compute_valid_window_indexes(
    handles: &Handles,
    window_size: usize,
    frameskip: usize,
) -> Vec<u64> {
    let mut valid_window_indexes = Vec::new();

    let episode_lengths = handles.ep_len.read_i32().unwrap();
    let episode_offsets = handles.ep_offset.read_i64().unwrap();

    let required_len = window_size * frameskip;

    for (ep_len, ep_offset) in episode_lengths.into_iter().zip(episode_offsets) {
        let ep_len = ep_len as usize;
        if ep_len >= required_len {
            let valid_window_count = ep_len - required_len + 1;
            for timestep_offset in 0..valid_window_count {
                valid_window_indexes.push(ep_offset as u64 + timestep_offset as u64);
            }
        }
    }

    valid_window_indexes
}

impl LeWMDataset {
    pub fn load_file<P: AsRef<std::path::Path>>(
        path: P,
        window_size: usize,
        frameskip: usize,
    ) -> Result<Self, hdf5_pure::Error> {
        let file = File::open_streaming(path)?;
        let handles = Handles::new(&file)?;

        let valid_window_indexes = compute_valid_window_indexes(&handles, window_size, frameskip);

        let action_dim = handles.action.shape().unwrap()[1];
        let state_dim = handles.action.shape().unwrap()[1];

        let action_normalizer =
            Normalizer::build(handles.action.read_f32().unwrap(), action_dim as usize);
        let state_normalizer =
            Normalizer::build(handles.state.read_f32().unwrap(), state_dim as usize);

        Ok(Self {
            window_size,
            frameskip,
            valid_window_indexes,
            file,
            handles,
            action_normalizer,
            state_normalizer,
        })
    }

    pub fn load_hf(
        repo: &str,
        file: &str,
        window_size: usize,
        frameskip: usize,
    ) -> std::io::Result<Self> {
        tracing::info!("Downloading https://huggingface.co/datasets/{repo}/blob/main/{file}");

        let mut child = Command::new("hf")
            .args(["download", repo, file, "--repo-type", "dataset", "--json"])
            .stdout(std::process::Stdio::piped())
            .spawn()?;

        let mut output = String::new();
        child.stdout.take().unwrap().read_to_string(&mut output)?;

        let status = child.wait()?;

        if status.success() {
            let value: serde_json::Value = serde_json::from_str(&output).unwrap();

            let path = value
                .as_object()
                .unwrap()
                .get("path")
                .unwrap()
                .as_str()
                .unwrap();

            tracing::info!("Downloaded {path}");

            Ok(Self::load_file(path, window_size, frameskip).unwrap())
        } else {
            Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                format!("HuggingFace CLI error: {:?}", child.stderr),
            ))
        }
    }

    /// Splits episode windows into 90%-10% train and test subsets, preventing episode leak between splits.
    pub fn split_train_test(self) -> (Self, Self) {
        let ep_offsets = self.handles.ep_offset.read_i64().unwrap();
        let ep_split_idx = (ep_offsets.len() as f32 * 0.9) as usize;
        let split_idx = ep_offsets[ep_split_idx] as u64;

        let split_idx = self
            .valid_window_indexes
            .iter()
            .position(|&idx| idx == split_idx)
            .unwrap();

        let train = self.valid_window_indexes[..split_idx].to_vec();
        let test = self.valid_window_indexes[split_idx..].to_vec();

        (
            Self {
                valid_window_indexes: train,
                window_size: self.window_size,
                frameskip: self.frameskip,
                file: self.file.clone(),
                handles: self.handles.clone(),
                action_normalizer: self.action_normalizer.clone(),
                state_normalizer: self.state_normalizer.clone(),
            },
            Self {
                valid_window_indexes: test,
                window_size: self.window_size,
                frameskip: self.frameskip,
                file: self.file,
                handles: self.handles,
                action_normalizer: self.action_normalizer.clone(),
                state_normalizer: self.state_normalizer.clone(),
            },
        )
    }
}

impl Dataset<Vec<LeWMDatasetItem>> for LeWMDataset {
    fn get(&self, index: usize) -> Result<Window<LeWMDatasetItem>, DatasetError> {
        let mut items = Vec::with_capacity(self.window_size as usize);
        let window_index = self.valid_window_indexes[index];

        let num_rows = self.window_size * self.frameskip;

        let pixels_rows = self
            .handles
            .pixels
            .read_u8_rows(window_index, num_rows as u64)
            .unwrap();
        let action_rows = self
            .handles
            .action
            .read_f32_rows(window_index, num_rows as u64)
            .unwrap();
        let state_rows = self
            .handles
            .state
            .read_f32_rows(window_index, num_rows as u64)
            .unwrap();

        let state_dim = self.handles.state.shape().unwrap()[1] as usize;

        for i in (0..num_rows).step_by(self.frameskip) {
            let mut actions = Vec::with_capacity(self.frameskip);
            for f in 0..self.frameskip {
                let action_idx = (i + f) * 2;
                let action = [action_rows[action_idx], action_rows[action_idx + 1]];

                // Normalize
                let action = [
                    self.action_normalizer.apply(0, action[0]),
                    self.action_normalizer.apply(1, action[1]),
                ];

                actions.push(action);
            }

            let pixels_idx = i * IMAGE_SIZE_BYTES;
            let pixels = pixels_rows[pixels_idx..(pixels_idx + IMAGE_SIZE_BYTES)].to_vec();

            let state_idx = i * state_dim;
            let state = state_rows[state_idx..(state_idx + state_dim)]
                .into_iter()
                .enumerate()
                .map(|(col, value)| self.state_normalizer.apply(col, *value))
                .collect();

            items.push(LeWMDatasetItem {
                pixels,
                actions,
                state,
            });
        }

        Ok(items)
    }

    fn len(&self) -> usize {
        self.valid_window_indexes.len()
    }
}

impl Handles {
    fn new(file: &File) -> Result<Self, hdf5_pure::Error> {
        Ok(Self {
            ep_len: file.dataset("ep_len")?,
            ep_offset: file.dataset("ep_offset")?,
            pixels: file.dataset("pixels")?,
            action: file.dataset("action")?,
            state: file.dataset("state")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use burn::data::dataset::Dataset as _;

    use super::LeWMDataset;

    const DATASET_REPO: &str = "zozo-dejante/le-wm";
    const DATASET_FILE: &str = "pusht_expert_train.h5";

    #[test]
    fn len_correct() {
        let dataset = LeWMDataset::load_hf(DATASET_REPO, DATASET_FILE, 4, 1).unwrap();

        assert_eq!(dataset.len(), 1_194_717);
    }

    #[test]
    fn episode_bounds_consistent() {
        let dataset = LeWMDataset::load_hf(DATASET_REPO, DATASET_FILE, 4, 1).unwrap();

        let episode_lengths = dataset.handles.ep_len.read_i32().unwrap();
        let episode_offsets = dataset.handles.ep_offset.read_i64().unwrap();
        let episode_indexes = dataset.file.dataset("ep_idx").unwrap().read_i32().unwrap();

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
        let dataset = LeWMDataset::load_hf(DATASET_REPO, DATASET_FILE, 4, 1).unwrap();

        let episode_indexes = dataset.file.dataset("ep_idx").unwrap().read_i32().unwrap();

        for valid_window_index in dataset.valid_window_indexes {
            let valid_window_index = valid_window_index as usize;
            assert_eq!(
                episode_indexes[valid_window_index],
                episode_indexes[valid_window_index + dataset.window_size as usize - 1]
            );
        }
    }

    #[test]
    fn sample_some_state_dim_correct() {
        let dataset = LeWMDataset::load_hf(DATASET_REPO, DATASET_FILE, 4, 1).unwrap();

        for i in 0..32 {
            let window = dataset.get(i).unwrap();

            for timestep in window {
                assert_eq!(timestep.state.len(), 7);
            }
        }
    }

    #[test]
    fn train_test_no_episode_overlap() {
        let dataset = LeWMDataset::load_hf(DATASET_REPO, DATASET_FILE, 4, 1).unwrap();

        let episode_indexes = dataset.file.dataset("ep_idx").unwrap().read_i32().unwrap();

        let (train, test) = dataset.split_train_test();

        let train_eps: HashSet<i32> = train
            .valid_window_indexes
            .iter()
            .map(|&r| episode_indexes[r as usize])
            .collect();
        let test_eps: HashSet<i32> = test
            .valid_window_indexes
            .iter()
            .map(|&r| episode_indexes[r as usize])
            .collect();

        assert!(!test_eps.is_empty());
        assert!(train_eps.is_disjoint(&test_eps));
    }
}
