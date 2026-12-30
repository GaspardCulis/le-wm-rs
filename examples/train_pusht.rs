use std::path::PathBuf;

use burn::{
    config::Config as _,
    data::dataloader::DataLoaderBuilder,
    grad_clipping::GradientClippingConfig,
    module::Module as _,
    optim::AdamWConfig,
    tensor::Device,
    train::{Learner, SupervisedTraining, metric::LossMetric},
};
use le_wm_rs::{
    dataset::{LeWMDataset, LeWMDatasetBatcher},
    model::LeWorldModelConfig,
    training::{
        TrainingConfig,
        metrics::{PredictionLossMetric, SIGRegLossMetric},
    },
};

fn create_artifact_dir(artifact_dir: &str) {
    std::fs::remove_file(PathBuf::from(artifact_dir).join("experiment.log")).ok();
    std::fs::create_dir_all(artifact_dir).ok();
}

fn main() {
    let model_config = LeWorldModelConfig::new(2);
    let optimizer_config = AdamWConfig::new()
        .with_grad_clipping(Some(GradientClippingConfig::Value(1.0)))
        .with_weight_decay(1e-3);
    let config = TrainingConfig::new(model_config, optimizer_config)
        .with_num_workers(1)
        .with_batch_size(16);

    let artifact_dir = "artifacts";
    create_artifact_dir(artifact_dir);
    config
        .save(format!("{artifact_dir}/config.json"))
        .expect("Config should be saved successfully");

    let device = Device::default();
    device.seed(config.seed);
    let autodiff_device = device.autodiff();

    let dataset =
        LeWMDataset::load_hf("zozo-dejante/le-wm", "pusht_expert_train.h5", 4, 5).unwrap();

    let (train, test) = dataset.split_train_test();

    let batcher = LeWMDatasetBatcher::default();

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

    let training = SupervisedTraining::new(artifact_dir, dataloader_train, dataloader_test)
        .metrics((
            LossMetric::new(),
            SIGRegLossMetric::default(),
            PredictionLossMetric::default(),
        ))
        .with_default_checkpointers()
        .num_epochs(config.num_epochs)
        .summary();

    let model = config.model.init(&autodiff_device);
    let result = training.launch(Learner::new(
        model,
        config.optimizer.init(),
        config.learning_rate,
    ));

    result
        .model
        .into_record()
        .save(format!("{artifact_dir}/model"))
        .expect("Trained model should be saved successfully");
}
