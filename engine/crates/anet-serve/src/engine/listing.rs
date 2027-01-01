//! How the stored models are listed (specs/0015, SRV-14). What a load takes is
//! measured, so a listing may be asked for before it is known (specs/0191,
//! MSR-12).

use super::figures::FiguresQueue;
use super::*;
use anet_explain::measure::{MeasureError, for_a_stored_model, only_what_is_known};

/// Works out how a stored model is listed, which may have to measure it
/// first. It holds nothing of the engine, so that a measurement can go on
/// after the listing that asked for it was answered.
#[derive(Clone, Copy)]
pub(super) struct Lister {
    pub(super) weight_reading: WeightReading,
    pub(super) budget_bytes: u64,
    /// Whether the site's chat models are loaded with their drafters.
    pub(super) loads_drafters: bool,
}

/// A stored model as it is about to be listed.
#[derive(Clone)]
pub(super) struct ListedBundle {
    pub(super) name: String,
    pub(super) summary: BundleSummary,
    pub(super) is_loaded: bool,
    pub(super) report: Option<CacheReport>,
    /// The model's own settings: those it was loaded with, where it is.
    pub(super) settings: ServeSettings,
    /// A drafter is loaded with the next load, so its room follows from
    /// these.
    pub(super) when_loaded_again: ServeSettings,
}

impl ListedBundle {
    pub(super) fn takes_the_same(&self, other: &Self) -> bool {
        self.summary.digest == other.summary.digest
            && self.settings == other.settings
            && self.when_loaded_again == other.when_loaded_again
    }
}

/// What a model's figures are worked out from.
struct ToMeasure {
    header: anet_gguf::GgufHeader,
    projector: Option<anet_gguf::GgufHeader>,
    served_as: ServedAs,
}

fn differing(now: ModelLimits, again: ModelLimits) -> Option<ModelLimits> {
    (now != again).then_some(again)
}

/// The limits a model has whatever it measures: none where its context is
/// what the machine has room for.
fn limits_without_measuring(settings: &ServeSettings) -> Option<ModelLimits> {
    (!settings.context_follows_the_machine())
        .then(|| with_context_of(settings, settings.context_tokens).limits())
}

impl Lister {
    /// Everything about a model that is known without measuring it, and what
    /// the rest follows from; nothing where this is all there is.
    fn unmeasured(
        &self,
        entry: &ListedBundle,
    ) -> Result<(ModelInfo, Option<ToMeasure>), ServeError> {
        let ListedBundle {
            name,
            summary,
            is_loaded,
            settings,
            when_loaded_again,
            ..
        } = entry;
        let (summary, is_loaded) = (summary.clone(), *is_loaded);
        if summary.role.is_micro_chat() {
            return Ok((board_model_info(name, summary, is_loaded), None));
        }
        if runs_on_card(&summary.entry) {
            let mut info = card_model_info(name, summary, is_loaded)?;
            info.limits = Some(settings.limits());
            info.limits_when_loaded_again =
                differing(settings.limits(), when_loaded_again.limits());
            return Ok((info, None));
        }
        if let Some(runtime) = crate::lm_worker::LanguageRuntime::of_entry(&summary.entry) {
            let mut info =
                language_model_info(name, summary, is_loaded, runtime, settings.limits())?;
            info.limits_when_loaded_again =
                differing(settings.limits(), when_loaded_again.limits());
            return Ok((info, None));
        }
        let unreadable = unreadable_model(name);
        let header = merged_header(&summary.part_paths).map_err(&unreadable)?;
        let description = anet_gguf::ModelDescription::of_header(&header)
            .map_err(|error| unreadable(error.into()))?;
        let pooled = summary.role.is_pooled();
        let has_own_tool_format = if pooled {
            None
        } else {
            let answer = anet_explain::has_own_tool_format(&header)
                .map_err(|error| unreadable(error.into()))?;
            Some(answer)
        };
        let text_completion = if pooled {
            None
        } else {
            let digests = &summary.part_digests;
            Some(TextCompletionFacts::of(&header, name, digests, settings)?)
        };
        let projector = if pooled {
            None
        } else {
            projector_header_of(&summary).map_err(|error| unreadable(error.into()))?
        };
        let sampling = match text_completion {
            Some(facts) if !facts.is_completion_only => Some(ModelSampling::of(
                Some(&header),
                &summary.part_digests,
                ModelHost::Engine,
            )?),
            _ => None,
        };
        let served_as = match text_completion {
            None => ServedAs::Pooled,
            Some(facts) if facts.is_completion_only => ServedAs::CompletionOnly,
            Some(_) => ServedAs::Chat,
        };
        let media = match &summary.projector_path {
            Some(path) => projector_media(path).map_err(|error| unreadable(error.into()))?,
            None => Vec::new(),
        };
        let limits = limits_without_measuring(settings);
        let limits_when_loaded_again = match (limits, limits_without_measuring(when_loaded_again)) {
            (Some(now), Some(again)) => differing(now, again),
            _ => None,
        };
        let info = ModelInfo {
            name: name.clone(),
            role: summary.role,
            digest: summary.digest,
            file_digests: summary.part_digests,
            version: summary.version,
            signer: summary.signer,
            bytes: summary.bytes,
            estimated_bytes: None,
            loaded: is_loaded,
            media,
            prefix_store_megabytes: 0,
            host: ModelHost::Engine,
            description: Some(description),
            has_own_tool_format,
            text_completion,
            sampling,
            limits,
            limits_when_loaded_again,
            context_follows_the_machine: when_loaded_again.context_follows_the_machine(),
            cache: None,
            drafter: None,
        };
        let to_measure = ToMeasure {
            header,
            projector,
            served_as,
        };
        Ok((info, Some(to_measure)))
    }

    /// The listing's view of one bundle, with what loading it reserves
    /// (MEM-10), which is measured here where it is not known.
    pub(super) fn info(self, entry: &ListedBundle) -> Result<ModelInfo, ServeError> {
        for_a_stored_model(|| self.measured_info(entry))
    }

    fn measured_info(self, entry: &ListedBundle) -> Result<ModelInfo, ServeError> {
        let (mut info, to_measure) = self.unmeasured(entry)?;
        if let Some(to_measure) = to_measure {
            self.add_figures(&mut info, entry, &to_measure)
                .map_err(unreadable_model(&entry.name))?;
            // The load finds what the two take together, which it could not
            // measure once it holds the model's memory.
            if let Err(error) = self.measure_drafter(&info, entry, &to_measure) {
                tracing::debug!(model = %entry.name, %error, "the drafter is not measured ahead");
            }
        }
        Ok(info)
    }

    /// The same from what is known, and whether anything has to be measured
    /// for the rest. A model that could not be measured is listed without
    /// its figures; one the runtime refuses is refused here too.
    fn known(self, entry: &ListedBundle) -> Result<(ModelInfo, bool), ServeError> {
        let (info, to_measure) = self.unmeasured(entry)?;
        let Some(to_measure) = to_measure else {
            return Ok((info, false));
        };
        let mut with_figures = info.clone();
        let added = only_what_is_known(|| self.add_figures(&mut with_figures, entry, &to_measure));
        match added {
            Ok(()) => Ok((with_figures, false)),
            Err(error) => match error.not_measured() {
                Some(reason) => Ok((info, *reason == MeasureError::NotYet)),
                None => Err(unreadable_model(&entry.name)(error)),
            },
        }
    }

    fn measure_drafter(
        self,
        info: &ModelInfo,
        entry: &ListedBundle,
        to_measure: &ToMeasure,
    ) -> Result<(), LoadModelError> {
        let (true, Some(stored), Some(limits)) = (
            self.loads_drafters && entry.summary.drafter_digest.is_some(),
            &info.drafter,
            info.limits_when_loaded_again.or(info.limits),
        ) else {
            return Ok(());
        };
        let path = entry
            .summary
            .entry_path
            .with_file_name(anet_trust::DRAFTER_FILE_NAME);
        let drafter = anet_gguf::read(&path).map_err(anet_explain::errors::MemoryError::from)?;
        let settings = entry.when_loaded_again.clone().with_limits(limits);
        LoadSettings::of(&settings, self.weight_reading).measure_drafter(
            &to_measure.header,
            &stored.room,
            &drafter,
        )
    }

    fn add_figures(
        self,
        info: &mut ModelInfo,
        entry: &ListedBundle,
        ToMeasure {
            header,
            projector,
            served_as,
        }: &ToMeasure,
    ) -> Result<(), anet_explain::errors::MemoryError> {
        let companions = companions_of(projector.as_ref(), header)?;
        let sized = |settings: &ServeSettings| {
            self.sized_settings(settings, header, companions, *served_as)
        };
        let (settings, when_loaded_again) =
            (&sized(&entry.settings)?, &sized(&entry.when_loaded_again)?);
        info.limits = Some(settings.limits());
        info.limits_when_loaded_again = differing(settings.limits(), when_loaded_again.limits());
        let load_settings = LoadSettings::of(settings, self.weight_reading);
        if info.role.is_pooled() {
            info.estimated_bytes = Some(pooled_estimate(&load_settings, header)?);
            return Ok(());
        }
        // A chat model's context has a sequence for every request it
        // computes at once (specs/0063), and its load reserves the store
        // of its finished prompts beside it (specs/0065, HPS-8); an
        // embedding model's or a reranker's context has its own count and
        // no store.
        let mut cache = load_settings.outlook(header, companions, self.budget_bytes)?;
        cache.loaded = entry.report;
        let load_at = |precision| {
            let reservation = load_settings.chat_reservation(header, companions, precision)?;
            let megabytes = prefix_store_megabytes_for(
                settings.prefix_store_megabytes,
                reservation.state_bytes,
                self.budget_bytes,
                reservation.kept(),
            );
            let store_bytes =
                WireEngineSettings::of(settings, megabytes, CacheChoice::FULL).prefix_store_bytes();
            Ok::<_, anet_explain::errors::MemoryError>((reservation.peak(store_bytes), megabytes))
        };
        if cache.needs.eight_bit_bytes.is_some() {
            cache.eight_bit_load_bytes = Some(load_at(CachePrecision::EightBit)?.0);
        }
        let (bytes, megabytes) = load_at(cache.listed_precision())?;
        info.estimated_bytes = Some(bytes);
        info.prefix_store_megabytes = megabytes;
        info.drafter =
            Some(StoredDrafter {
                digest: entry.summary.drafter_digest,
                room: LoadSettings::of(when_loaded_again, self.weight_reading)
                    .room_in_the_next_load(header, companions, self.budget_bytes)?,
            });
        info.cache = Some(cache);
        Ok(())
    }

    /// `settings` with the context and the answer limit a model is served
    /// with where the site left them open (specs/0182, RFW-1 and RFW-4).
    fn sized_settings(
        &self,
        settings: &ServeSettings,
        header: &anet_gguf::GgufHeader,
        companions: Companions,
        served_as: ServedAs,
    ) -> Result<ServeSettings, anet_explain::errors::MemoryError> {
        let context_tokens = LoadSettings::of(settings, self.weight_reading)
            .sized_for(header, companions, served_as, self.budget_bytes)?
            .context_tokens;
        Ok(with_context_of(settings, context_tokens))
    }

    /// Lists every entry in order. A model that is not measured within
    /// `patience` is listed without its figures, and its measurement goes on.
    pub(super) fn infos(
        self,
        queue: &Arc<FiguresQueue>,
        entries: Vec<ListedBundle>,
        patience: Duration,
    ) -> Vec<(ListedBundle, Result<ModelInfo, ServeError>)> {
        let listed: Vec<_> = entries.iter().map(|entry| self.known(entry)).collect();
        let missing: Vec<ListedBundle> = entries
            .iter()
            .zip(&listed)
            .filter(|(_, listed)| matches!(listed, Ok((_, true))))
            .map(|(entry, _)| entry.clone())
            .collect();
        if !missing.is_empty() {
            queue.ask(self, missing.clone());
            queue.wait_for(&missing, patience);
        }
        entries
            .into_iter()
            .zip(listed)
            .map(|(entry, listed)| {
                let listed = match listed {
                    Ok((_, true)) => self.known(&entry),
                    listed => listed,
                };
                (entry, listed.map(|(info, _)| info))
            })
            .collect()
    }
}

fn unreadable_model(name: &str) -> impl Fn(anet_explain::errors::MemoryError) -> ServeError + '_ {
    move |error| ServeError::Estimate {
        model: name.to_string(),
        error,
    }
}
