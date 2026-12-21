//! The Intel runtime as the worker's backend (specs/0100 ILM-5 to ILM-7, specs/0108 INP-2 to
//! INP-4, INP-8): the tokenizer and pipeline built from the sealed copies' memory on the CPU or
//! GPU, and on the NPU from the blob compiled on the build machine for this machine's driver.

use crate::backend::{
    AnswerEnd, AnswerEvents, AnswerRequest, LanguageBackend, ModelFiles, Opened, Prompt, Refusal,
    RuntimeError, refusal,
};
use crate::bridge::{self, AnswerInput, LanguageModel, ModelBytes, NpuImport, Settings};
use crate::files;
use anet_worker_channel::sealed::SealedMapping;
use anet_worker_protocol::{LanguageKind, RefusalCode};
use std::os::fd::AsRawFd;

const NPU_DEVICE: &str = "NPU";

/// The model and the sealed copies its weights are read from, which live as long as it does.
pub struct IntelBackend {
    model: LanguageModel,
    stop_tokens: Vec<i64>,
    _mappings: Vec<SealedMapping>,
}

fn proc_name(mapping: &SealedMapping) -> String {
    format!("/proc/self/fd/{}", mapping.descriptor().as_raw_fd())
}

fn template_settings_json(prompt: &Prompt<'_>) -> Result<String, RuntimeError> {
    serde_json::to_string(prompt.template_settings)
        .map_err(|error| RuntimeError::Failed(format!("the template settings: {error}")))
}

/// specs/0108 INP-8: the blob was compiled for this machine's NPU driver. Returns the prompt length
/// the blob was compiled for, which bounds every prompt it answers.
fn check_npu_blob(provenance: &[u8]) -> Result<u32, Refusal> {
    let provenance = files::npu_provenance(provenance)
        .map_err(|reason| refusal(RefusalCode::UnsupportedModel, reason))?;
    let site_driver = bridge::npu_driver_version().map_err(|error| {
        refusal(
            RefusalCode::NoDevice,
            format!("the NPU driver version could not be read: {error}"),
        )
    })?;
    files::check_npu_driver(&provenance, site_driver)
        .map_err(|reason| refusal(RefusalCode::UnsupportedModel, reason))?;
    Ok(provenance.max_prompt_len)
}

impl LanguageBackend for IntelBackend {
    const RUNTIME: &'static str = "anet_lm 2026.4.1";
    const LABEL: &'static str = "the Intel language worker";

    fn devices() -> Result<Vec<String>, RuntimeError> {
        bridge::devices()
    }

    fn open(files: ModelFiles<'_>) -> Result<Opened<Self>, Refusal> {
        if files.context_tokens == 0 {
            return Err(refusal(
                RefusalCode::UnsupportedModel,
                "context_tokens must be greater than 0".to_string(),
            ));
        }
        let for_npu = files.device == NPU_DEVICE;
        let selected = files::select(files.entry, &files.names, for_npu)
            .map_err(|reason| refusal(RefusalCode::UnsupportedModel, reason))?;
        let mappings = files.mappings;
        let stop_tokens = match selected.generation_configuration {
            Some(position) => files::stop_tokens(mappings[position].bytes())
                .map_err(|reason| refusal(RefusalCode::UnsupportedModel, reason))?,
            None => Vec::new(),
        };
        // A blob's prompt length is fixed when it is compiled, and the site's context window may be
        // longer, so a prompt is bounded by whichever is shorter.
        let (npu, prompt_token_limit) = match selected.npu {
            Some(npu) => {
                let blob_max_prompt_tokens = check_npu_blob(mappings[npu.provenance].bytes())?;
                let import = NpuImport {
                    blob_path: proc_name(&mappings[npu.blob]),
                    weights_path: proc_name(&mappings[selected.weights]),
                };
                (
                    Some(import),
                    files.context_tokens.min(blob_max_prompt_tokens),
                )
            }
            None => (None, files.context_tokens),
        };
        let bytes = ModelBytes {
            model_xml: mappings[selected.model].bytes(),
            weights: mappings[selected.weights].bytes(),
            tokenizer_xml: mappings[selected.tokenizer_model].bytes(),
            tokenizer_weights: mappings[selected.tokenizer_weights].bytes(),
            detokenizer_xml: mappings[selected.detokenizer_model].bytes(),
            detokenizer_weights: mappings[selected.detokenizer_weights].bytes(),
        };
        let model = LanguageModel::open(
            &bytes,
            files.device,
            files.threads,
            prompt_token_limit,
            npu.as_ref(),
        )
        .map_err(|error| match error {
            RuntimeError::Refused(message) => refusal(RefusalCode::UnsupportedModel, message),
            RuntimeError::Failed(message) => refusal(RefusalCode::NotACompiledModel, message),
        })?;
        let mut resources = vec![
            files::TOKENIZER_MODEL.to_string(),
            files::DETOKENIZER_MODEL.to_string(),
        ];
        if npu.is_some() {
            resources.push(files::NPU_BLOB.to_string());
        }
        Ok(Opened {
            model: Self {
                model,
                stop_tokens,
                _mappings: mappings,
            },
            kind: LanguageKind::Text,
            resources,
        })
    }

    /// Every answer starts from an empty context, so nothing of one caller's conversation reaches
    /// another.
    fn generate(
        &mut self,
        request: &AnswerRequest<'_>,
        events: AnswerEvents<'_>,
    ) -> Result<(u32, AnswerEnd), RuntimeError> {
        let extra_context = template_settings_json(&request.prompt)?;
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
            extra_context_json: &extra_context,
            tools_json: request.prompt.tools_json,
            json_schema: request.json_schema,
            settings: &settings,
            stop_tokens: &self.stop_tokens,
        };
        self.model
            .generate(&input, events.on_prompted, events.on_piece)
    }

    fn count(&mut self, prompt: &Prompt<'_>) -> Result<u32, RuntimeError> {
        let extra_context = template_settings_json(prompt)?;
        self.model
            .count(prompt.messages_json, &extra_context, prompt.tools_json)
    }
}
