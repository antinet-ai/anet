//! The AMD NPU runtime as the worker's backend (specs/0107 NAB-4, NAB-5): the runtime reads its
//! model by file name from a folder, so the worker gives it a private folder of links to the sealed
//! copies, the kernels in the `xclbins/<model>/` folder the runtime looks for in its working
//! directory, and removes the folder once the model is loaded.

use crate::backend::{
    AnswerEnd, AnswerEvents, AnswerRequest, LanguageBackend, ModelFiles, Opened, Prompt, Refusal,
    RuntimeError, refusal,
};
use crate::link_folder::LinkFolder;
use crate::npu_lm_bridge::{self, AnswerInput, NpuLanguageModel, Settings};
use crate::npu_lm_files::{self, Placement};
use anet_worker_channel::sealed::SealedMapping;
use anet_worker_protocol::{LanguageKind, RefusalCode};
use std::path::{Path, PathBuf};

const NPU_DEVICE: &str = "NPU";
/// The model's folder inside the link folder; the runtime names its kernels' folder after it.
const MODEL_FOLDER: &str = "model";
/// Where the runtime looks for kernels, relative to its working directory.
const KERNEL_ROOT: &str = "xclbins";
const DISALLOWED_ENV_VARS: &[&str] = &[
    "ANET_NPU_LM_XCLBIN_PATH",
    "ANET_NPU_LM_BACKEND",
    "ANET_NPU_LM_LOG_CONTENT",
    "ANET_NPU_LM_LOG_RAW_OUTPUT",
];

fn check_disallowed_env_with<F>(is_set: F) -> Result<(), String>
where
    F: Fn(&str) -> bool,
{
    for name in DISALLOWED_ENV_VARS {
        if is_set(name) {
            return Err(format!(
                "environment variable {name} is not allowed in the AMD NPU language worker"
            ));
        }
    }
    Ok(())
}

pub fn check_disallowed_env_vars() -> Result<(), String> {
    check_disallowed_env_with(|name| std::env::var_os(name).is_some())
}

/// The model and the sealed copies its files were read from.
pub struct NpuLmBackend {
    model: NpuLanguageModel,
    _mappings: Vec<SealedMapping>,
}

fn failed_folder(error: std::io::Error) -> Refusal {
    refusal(
        RefusalCode::NotSealed,
        format!("the model's link folder could not be made: {error}"),
    )
}

/// The runtime looks for kernels beside its executable before its working directory; a folder
/// there would be read instead of the bundle's verified kernels.
fn refuse_kernels_beside_the_worker() -> Result<(), Refusal> {
    let executable = std::env::current_exe().map_err(|error| {
        refusal(
            RefusalCode::UnsupportedModel,
            format!("the worker cannot find itself: {error}"),
        )
    })?;
    if let Some(folder) = executable.parent().map(|parent| parent.join(KERNEL_ROOT))
        && folder.exists()
    {
        return Err(refusal(
            RefusalCode::UnsupportedModel,
            format!(
                "{} lies beside the worker, and the runtime would read its kernels instead of the bundle's",
                folder.display()
            ),
        ));
    }
    Ok(())
}

/// The link folder with every handed file placed where the runtime reads it.
fn lay_out(
    names: &[String],
    mappings: &[SealedMapping],
    placements: &[Placement],
) -> Result<(LinkFolder, PathBuf), Refusal> {
    let folder = LinkFolder::create(&std::env::temp_dir(), "anet-npu-lm").map_err(failed_folder)?;
    let model = folder
        .folder(Path::new(MODEL_FOLDER))
        .map_err(failed_folder)?;
    let kernels = folder
        .folder(&Path::new(KERNEL_ROOT).join(MODEL_FOLDER))
        .map_err(failed_folder)?;
    for ((name, mapping), placement) in names.iter().zip(mappings).zip(placements) {
        let (target, link_name) = match placement {
            Placement::Model(link_name) => (&model, link_name),
            Placement::Kernel(link_name) => (&kernels, link_name),
        };
        folder
            .link(target, link_name, mapping.descriptor())
            .map_err(|error| {
                refusal(
                    RefusalCode::NotSealed,
                    format!("{name} could not be linked: {error}"),
                )
            })?;
    }
    Ok((folder, model))
}

/// The model loaded with the link folder as the working directory, which is put back after.
fn load_in(
    folder: &LinkFolder,
    model_folder: &Path,
    catalog_entry: &str,
    context_tokens: u32,
) -> Result<NpuLanguageModel, Refusal> {
    let previous = std::env::current_dir().map_err(failed_folder)?;
    std::env::set_current_dir(folder.root()).map_err(failed_folder)?;
    let loaded = NpuLanguageModel::open(model_folder, folder.root(), catalog_entry, context_tokens);
    std::env::set_current_dir(&previous).map_err(failed_folder)?;
    loaded.map_err(|error| match error {
        RuntimeError::Refused(message) => refusal(RefusalCode::UnsupportedModel, message),
        RuntimeError::Failed(message) => refusal(RefusalCode::NotACompiledModel, message),
    })
}

impl LanguageBackend for NpuLmBackend {
    const RUNTIME: &'static str = "anet_npu_lm";
    const LABEL: &'static str = "the AMD NPU language worker";

    fn devices() -> Result<Vec<String>, RuntimeError> {
        npu_lm_bridge::devices()
    }

    fn open(files: ModelFiles<'_>) -> Result<Opened<Self>, Refusal> {
        if files.device != NPU_DEVICE {
            return Err(refusal(
                RefusalCode::NoDevice,
                format!(
                    "{} runs models on the NPU only, not {}",
                    Self::LABEL,
                    files.device
                ),
            ));
        }
        let selected = npu_lm_files::select(files.entry, &files.names)
            .map_err(|reason| refusal(RefusalCode::UnsupportedModel, reason))?;
        let catalog_entry =
            npu_lm_files::catalog_entry(files.mappings[selected.catalog_entry].bytes())
                .map_err(|reason| refusal(RefusalCode::UnsupportedModel, reason))?;
        check_disallowed_env_vars()
            .map_err(|reason| refusal(RefusalCode::UnsupportedModel, reason))?;
        refuse_kernels_beside_the_worker()?;
        let (folder, model_folder) = lay_out(&files.names, &files.mappings, &selected.placements)?;
        let model = load_in(
            &folder,
            &model_folder,
            &catalog_entry.to_string(),
            files.context_tokens,
        )?;
        folder.remove().map_err(|error| {
            refusal(
                RefusalCode::NotSealed,
                format!("the model's link folder could not be removed: {error}"),
            )
        })?;
        Ok(Opened {
            model: Self {
                model,
                _mappings: files.mappings,
            },
            kind: LanguageKind::Text,
            resources: vec![
                npu_lm_files::CONFIGURATION.to_string(),
                npu_lm_files::TOKENIZER.to_string(),
                npu_lm_files::CATALOG_ENTRY.to_string(),
            ],
        })
    }

    fn generate(
        &mut self,
        request: &AnswerRequest<'_>,
        events: AnswerEvents<'_>,
    ) -> Result<(u32, AnswerEnd), RuntimeError> {
        if request.prompt.has_tools {
            return Err(RuntimeError::Refused(format!(
                "{} takes no tools",
                Self::LABEL
            )));
        }
        if request.json_schema.is_some() {
            return Err(RuntimeError::Refused(format!(
                "{} cannot hold an answer to a JSON schema",
                Self::LABEL
            )));
        }
        let template_settings = serde_json::to_string(request.prompt.template_settings)
            .map_err(|error| RuntimeError::Failed(format!("the template settings: {error}")))?;
        let settings = Settings {
            max_tokens: request.settings.max_tokens,
            temperature: request.settings.temperature,
            top_p: request.settings.top_p.unwrap_or(-1.0),
            top_k: request.settings.top_k.unwrap_or(0),
            has_seed: i32::from(request.settings.seed.is_some()),
            seed: request.settings.seed.unwrap_or(0),
        };
        let input = AnswerInput {
            messages_json: request.prompt.messages_json,
            tools_json: request.prompt.tools_json,
            template_settings_json: &template_settings,
            settings: &settings,
        };
        self.model
            .generate(&input, events.on_prompted, events.on_piece)
    }

    fn count(&mut self, _prompt: &Prompt<'_>) -> Result<u32, RuntimeError> {
        Err(RuntimeError::Refused(format!(
            "{} cannot count a prompt's tokens without answering it",
            Self::LABEL
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disallowed_env_vars_are_rejected() {
        assert!(check_disallowed_env_with(|_| false).is_ok());
        for forbidden in DISALLOWED_ENV_VARS {
            let error = check_disallowed_env_with(|name| name == *forbidden).unwrap_err();
            assert!(error.contains(forbidden), "{error}");
        }
    }
}
