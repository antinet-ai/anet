//! What a model's file, the release's catalog and the site's settings say
//! about completing text without a conversation (specs/0172, FIM-20 to
//! FIM-24).

use crate::errors::ServeError;
use crate::release_catalog::ReleaseCatalog;
pub use anet_explain::infill::InfillFormat;
use anet_explain::infill::{CannotFillIn, infill_facts};
use anet_explain::sampler_config::SamplerConfig;
use anet_explain::text_prompt::TextPrompt;
use anet_gguf::GgufHeader;
use anet_trust::{ServeSettings, Sha256Digest};

const CHAT_TEMPLATE_KEY: &str = "tokenizer.chat_template";

/// How a language model of this engine completes text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextCompletionFacts {
    pub infill: Result<InfillFormat, CannotFillIn>,
    /// The model takes no conversation, or the release offers it for
    /// completion alone.
    pub is_completion_only: bool,
}

impl TextCompletionFacts {
    /// The facts of the model stored as `name`, whose weight files have
    /// these digests.
    pub(crate) fn of(
        header: &GgufHeader,
        name: &str,
        file_digests: &[Sha256Digest],
        settings: &ServeSettings,
    ) -> Result<Self, ServeError> {
        let listed = ReleaseCatalog::get()?.entry_of(file_digests);
        let stated = settings
            .infill_formats
            .get(name)
            .or_else(|| listed.and_then(|entry| entry.infill_format.as_ref()));
        let infill = match stated.map(|format| InfillFormat::named(format)) {
            Some(None) => Err(CannotFillIn::UnknownFormat),
            Some(format) => infill_facts(header, format).format,
            None => infill_facts(header, None).format,
        };
        let chat_template =
            header
                .string(CHAT_TEMPLATE_KEY)
                .map_err(|error| ServeError::Estimate {
                    model: name.to_string(),
                    error: error.into(),
                })?;
        Ok(Self {
            infill,
            is_completion_only: chat_template.is_none()
                || listed.is_some_and(|entry| entry.completion_only),
        })
    }
}

/// One text completion on a loaded model, already bounded.
#[derive(Clone, Debug)]
pub struct TextCompletion {
    pub prompt: TextPrompt,
    pub sampler: SamplerConfig,
    /// With 0 the prompt is read and kept (FIM-12).
    pub max_tokens: u32,
    /// As [`crate::engine::CompletionOptions::keep_alive_seconds`].
    pub keep_alive_seconds: Option<i64>,
}

/// FIM-20: a site names only formats this release has.
pub(crate) fn check_infill_formats(settings: &ServeSettings) -> Result<(), ServeError> {
    for (model, format) in &settings.infill_formats {
        if InfillFormat::named(format).is_none() {
            return Err(ServeError::Bound {
                field: "infill_formats",
                reason: format!(
                    "{model} is given {format:?}, which is none of {}",
                    InfillFormat::names().join(", ")
                ),
            });
        }
    }
    Ok(())
}
