use std::marker::PhantomData;

use burn::data::dataset::Dataset;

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
