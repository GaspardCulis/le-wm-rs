use std::{marker::PhantomData, path::PathBuf};

use burn::data::dataset::Dataset;
use tracing_subscriber::EnvFilter;

/// Dummy generic dataset exposing 0 items (`len() == 0`).
#[derive(Default)]
pub struct DummyDataset<T>(PhantomData<T>);

impl<T: Send + Sync> Dataset<T> for DummyDataset<T> {
    fn get(&self, _index: usize) -> Result<T, burn::data::dataset::DatasetError> {
        unreachable!()
    }

    fn len(&self) -> usize {
        0
    }
}

pub fn init_tracing() {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();
}

pub fn create_artifact_dir(artifact_dir: &str) {
    std::fs::remove_file(PathBuf::from(artifact_dir).join("experiment.log")).ok();
    std::fs::create_dir_all(artifact_dir).ok();
}
