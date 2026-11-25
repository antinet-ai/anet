//! `anet-sign micro-model` (specs/0105, N6-6): the detached Ed25519 signature a microcontroller
//! checks before it installs a model, made on the build machine with the signer's key.

use super::{CliError, io_error, set_once, write_new_file};
use anet_trust::SignerKeyPair;
use std::fs;
use std::path::{Path, PathBuf};

struct MicroModelOptions {
    key_path: PathBuf,
    out: PathBuf,
    public_out: Option<PathBuf>,
}

impl MicroModelOptions {
    fn parse(options: &[String]) -> Result<Self, CliError> {
        let mut key_path = None;
        let mut out = None;
        let mut public_out = None;
        let mut remaining = options.iter();
        while let Some(flag) = remaining.next() {
            let value = remaining
                .next()
                .ok_or_else(|| CliError::Usage(format!("{flag} needs a value")))?;
            let duplicate = || CliError::Usage(format!("{flag} is given twice"));
            match flag.as_str() {
                "--key" => set_once(&mut key_path, PathBuf::from(value), duplicate)?,
                "--out" => set_once(&mut out, PathBuf::from(value), duplicate)?,
                "--public-out" => set_once(&mut public_out, PathBuf::from(value), duplicate)?,
                unknown => return Err(CliError::Usage(format!("unknown option {unknown}"))),
            }
        }
        let missing = |flag: &str| CliError::Usage(format!("{flag} is required"));
        Ok(Self {
            key_path: key_path.ok_or_else(|| missing("--key"))?,
            out: out.ok_or_else(|| missing("--out"))?,
            public_out,
        })
    }
}

/// Writes the model's 64-byte signature to `--out`, and the 32-byte device key to `--public-out`
/// when given. Both are new files; an existing file is never overwritten.
pub(super) fn sign(model_path: &Path, options: &[String]) -> Result<(), CliError> {
    let options = MicroModelOptions::parse(options)?;
    let secret_json = fs::read(&options.key_path).map_err(io_error("read", &options.key_path))?;
    let signer = SignerKeyPair::from_secret_json(&secret_json)?;
    let model = fs::read(model_path).map_err(io_error("read", model_path))?;
    if model.is_empty() {
        return Err(CliError::Usage(format!(
            "{} is empty; there is no model to sign",
            model_path.display()
        )));
    }
    write_new_file(&options.out, &signer.sign_micro_model(&model), 0o644)?;
    if let Some(public_out) = &options.public_out {
        write_new_file(public_out, &signer.micro_device_key(), 0o644)?;
    }
    Ok(())
}
