//! Writes the small model of one architecture to a file, for a developer
//! who needs a model file that the engine loads and no published weights
//! (specs/0192, FAM-7).

use anet_families::{Experts, SmallModel, architectures, experts_of, write};
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage:
  anet-small-model --list
  anet-small-model <architecture> <file to write> [--dense] [--seed <number>]

The model has random weights, so its answers mean nothing. An architecture that
can be written with layers of experts or without gets them unless --dense is
given.";
const DEFAULT_SEED: u64 = 192;

fn run(arguments: &[String]) -> Result<(), String> {
    if arguments == ["--list"] {
        for architecture in architectures() {
            println!("{architecture}");
        }
        return Ok(());
    }
    let [architecture, file, options @ ..] = arguments else {
        return Err(USAGE.to_string());
    };
    let (mut dense, mut seed) = (false, DEFAULT_SEED);
    let mut options = options.iter();
    while let Some(option) = options.next() {
        match option.as_str() {
            "--dense" => dense = true,
            "--seed" => {
                seed = options
                    .next()
                    .and_then(|seed| seed.parse().ok())
                    .ok_or("--seed takes a number")?;
            }
            other => return Err(format!("unknown option {other}\n\n{USAGE}")),
        }
    }
    let with_experts = match experts_of(architecture).map_err(|error| error.to_string())? {
        Experts::Never => false,
        Experts::Always => true,
        Experts::Either => !dense,
    };
    let model = SmallModel {
        architecture: architecture.clone(),
        with_experts,
        all_experts: true,
        seed,
    };
    write(&model, Path::new(file)).map_err(|error| error.to_string())
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("anet-small-model: {error}");
            ExitCode::FAILURE
        }
    }
}
