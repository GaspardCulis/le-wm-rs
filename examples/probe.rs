use std::{io::BufReader, path::PathBuf};

use burn::config::Config as _;
use clap::Parser;
use le_wm_rs::{
    dataset::LeWMDataset,
    eval::{ProbeTrainingConfig, train_probe},
    training::TrainingConfig,
    utils::create_artifact_dir,
};

#[derive(Parser)]
struct Args {
    /// `ProbleTrainingConfig` config file.
    #[arg(short, long, value_name = "FILE")]
    config: PathBuf,

    /// Trained model artifacts directory.
    #[arg(short, long, value_name = "DIRECTORY")]
    model: PathBuf,

    /// Artifacts directory, defaults to `./artifacts`.
    #[arg(short = 'a', long, value_name = "DIRECTORY")]
    artifacts_dir: Option<PathBuf>,

    #[arg(short = 'r', long, default_value_t = "zozo-dejante/le-wm".into())]
    dataset_repo: String,

    #[arg(short = 'f', long, default_value_t = "pusht_expert_train.h5".into())]
    dataset_file: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let config: ProbeTrainingConfig =
        serde_json::from_reader(BufReader::new(std::fs::File::open(args.config)?))?;

    let model_config_path = args.model.join("config.json");
    let model_path = args.model.join("model.bpk");

    let model_config = serde_json::from_reader::<_, TrainingConfig>(BufReader::new(
        std::fs::File::open(model_config_path)?,
    ))?
    .model;

    let artifact_dir = args.artifacts_dir.unwrap_or("artifacts".into());

    create_artifact_dir(&artifact_dir);
    config
        .save(artifact_dir.join("config.json"))
        .expect("Config should be saved successfully");
    model_config
        .save(artifact_dir.join("model.config.json"))
        .expect("Config should be saved successfully");

    let dataset = LeWMDataset::load_hf(
        &args.dataset_repo,
        &args.dataset_file,
        model_config.context_size() + 1,
        model_config.frameskip(),
    )?;

    train_probe(config, model_config, &model_path, dataset, &artifact_dir);

    Ok(())
}
