//! Converts a `.trees` model into the micro tree file a microcontroller loads (specs/0112,
//! ES3-16). It runs on the build machine; the file is then signed with `anet-sign micro-model`.
//!
//! Usage: anet-micro-trees <model.trees> <output file>

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use anet_trees::TreeModel;

fn convert(model_path: &PathBuf, output_path: &PathBuf) -> Result<usize, String> {
    let bytes = std::fs::read(model_path)
        .map_err(|error| format!("{} could not be read: {error}", model_path.display()))?;
    let model = TreeModel::load(&bytes).map_err(|error| error.to_string())?;
    let file = model.micro_file().map_err(|error| error.to_string())?;
    let mut output = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output_path)
        .map_err(|error| format!("{} could not be created: {error}", output_path.display()))?;
    output
        .write_all(&file)
        .map_err(|error| format!("{} could not be written: {error}", output_path.display()))?;
    Ok(file.len())
}

fn main() -> ExitCode {
    let arguments: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [model_path, output_path] = arguments.as_slice() else {
        eprintln!("usage: anet-micro-trees <model.trees> <output file>");
        return ExitCode::from(2);
    };
    match convert(model_path, output_path) {
        Ok(size) => {
            println!("wrote {} ({size} bytes)", output_path.display());
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("anet-micro-trees: {message}");
            ExitCode::FAILURE
        }
    }
}
