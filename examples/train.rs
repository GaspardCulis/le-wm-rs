use std::{io::BufReader, path::PathBuf};

use burn::{
    config::Config as _,
    data::dataloader::DataLoaderBuilder,
    module::Module as _,
    tensor::Device,
    train::{Learner, SupervisedTraining, metric::LossMetric},
};
use clap::Parser;
use le_wm_rs::{
    dataset::{LeWMDataset, LeWMDatasetBatcher},
    training::{
        TrainingConfig,
        metrics::{PredictionLossMetric, SIGRegLossMetric},
    },
};

#[derive(Parser)]
struct Args {
    /// `TrainingConfig` config file.
    #[arg(short, long, value_name = "FILE")]
    config: PathBuf,

    /// Artifacts directory, defaults to `./artifacts`.
    #[arg(short = 'a', long, value_name = "DIRECTORY")]
    artifacts_dir: Option<PathBuf>,

    #[arg(short = 'r', long, default_value_t = "zozo-dejante/le-wm".into())]
    dataset_repo: String,

    #[arg(short = 'f', long, default_value_t = "pusht_expert_train.h5".into())]
    dataset_file: String,
}

fn create_artifact_dir(artifact_dir: &PathBuf) {
    std::fs::remove_file(artifact_dir.join("experiment.log")).ok();
    std::fs::create_dir_all(artifact_dir).ok();
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let config: TrainingConfig =
        serde_json::from_reader(BufReader::new(std::fs::File::open(args.config)?))?;

    let artifact_dir = args.artifacts_dir.unwrap_or("artifacts".into());

    create_artifact_dir(&artifact_dir);
    config
        .save(format!("{}/config.json", artifact_dir.display()))
        .expect("Config should be saved successfully");

    let device = Device::default();
    device.seed(config.seed);
    let autodiff_device = device.autodiff();

    let dataset = LeWMDataset::load_hf(
        &args.dataset_repo,
        &args.dataset_file,
        config.model.context_size() + 1,
        config.model.frameskip(),
    )?;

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

    let training = SupervisedTraining::new(&artifact_dir, dataloader_train, dataloader_test)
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
        .save(format!("{}/model", artifact_dir.display()))?;

    Ok(())
}
