use std::path::PathBuf;

use burn::{
    config::Config,
    data::dataloader::DataLoaderBuilder,
    module::Module as _,
    optim::AdamWConfig,
    tensor::Device,
    train::{Learner, SupervisedTraining, metric::LossMetric},
};

use crate::{dataset::LeWMDataset, model::LeWorldModelConfig};

mod data;
mod linear_probe;

pub use data::{LeWMProbingBatcher, LeWMProbingInput};
pub use linear_probe::{LinearProbe, LinearProbeConfig};

#[derive(Config, Debug)]
pub struct ProbeTrainingConfig {
    pub optimizer: AdamWConfig,
    pub state_dim: usize,
    #[config(default = 10)]
    pub num_epochs: usize,
    #[config(default = 64)]
    pub batch_size: usize,
    #[config(default = 4)]
    pub num_workers: usize,
    #[config(default = 42)]
    pub seed: u64,
    #[config(default = 5e-5)]
    pub learning_rate: f64,
}

/// Expects already created `artifacts_dir`.
pub fn train_probe(
    config: ProbeTrainingConfig,
    model_config: LeWorldModelConfig,
    model_path: &PathBuf,
    dataset: LeWMDataset,
    artifacts_dir: &PathBuf,
) {
    let device = Device::default();
    let autodiff_device = device.autodiff();

    let (train, test) = dataset.split_train_test();

    let batcher = LeWMProbingBatcher::new(config.state_dim);

    let dataloader_train = DataLoaderBuilder::new(batcher.clone())
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(train);

    let dataloader_test = DataLoaderBuilder::new(batcher)
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(test);

    let training = SupervisedTraining::new(artifacts_dir, dataloader_train, dataloader_test)
        .metrics((LossMetric::new(),))
        .with_default_checkpointers()
        .num_epochs(config.num_epochs)
        .summary();

    let model = model_config.init(&autodiff_device).load_file(model_path);

    let probe = LinearProbeConfig::new(config.state_dim)
        .with_embedding_dim(model_config.embedding_dim())
        .init(model.clone(), &autodiff_device);
    let result = training.launch(Learner::new(
        probe,
        config.optimizer.init(),
        config.learning_rate,
    ));

    result
        .model
        .into_record()
        .save(artifacts_dir.join("probe"))
        .expect("Trained probe should be saved successfully");
    model
        .into_record()
        .save(artifacts_dir.join("model"))
        .expect("Original model should be saved successfully");
}
