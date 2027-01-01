//! The values an answer's words are drawn with, and where each comes from
//! (specs/0202): the request, the site's values for the model, the release's
//! catalog entry for the model's file, the file's own keys, and the engine's
//! values last. Each value is chosen by itself (SMP-1, SMP-2).

use crate::engine::{ModelHost, ModelInfo};
use crate::errors::ServeError;
use crate::release_catalog::ReleaseCatalog;
use anet_catalog::CatalogSampling;
use anet_gguf::GgufHeader;
use anet_gguf::sampling::{SamplingKeys, StatedKey, StatedValue};
use anet_trust::{SamplingValue, SamplingValues, ServeSettings, Sha256Digest};

/// The seven values of a model, in the order they are shown.
pub(crate) const VALUES: [SamplingValue; 7] = SamplingValue::OF_A_MODEL;

/// SMP-5 and SMP-28: what a value is when no place states it.
pub(crate) const fn engines_own(value: SamplingValue) -> f64 {
    match value {
        SamplingValue::Temperature => 0.8,
        SamplingValue::TopP => 0.95,
        SamplingValue::TopK => 40.0,
        SamplingValue::MinP => 0.0,
        SamplingValue::RepeatPenalty => 1.0,
        SamplingValue::RepeatLastN => SamplingValue::WHOLE_CONTEXT as f64,
        SamplingValue::PresencePenalty | SamplingValue::FrequencyPenalty => 0.0,
    }
}

/// The place a value comes from (SMP-1), as a model's details name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueSource {
    Site,
    Catalog,
    File,
    Engine,
}

impl ValueSource {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Site => "site",
            Self::Catalog => "catalog",
            Self::File => "file",
            Self::Engine => "engine",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chosen {
    pub value: f64,
    pub source: ValueSource,
}

/// One value of each of the seven, in the order of [`VALUES`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChosenSet(pub [Chosen; 7]);

impl ChosenSet {
    pub fn of(&self, value: SamplingValue) -> Chosen {
        let position = VALUES
            .iter()
            .position(|listed| *listed == value)
            .expect("one of the seven values of a model");
        self.0[position]
    }

    pub fn named(&self) -> impl Iterator<Item = (SamplingValue, Chosen)> + '_ {
        VALUES.into_iter().zip(self.0)
    }
}

/// A key of the file whose value is not used (SMP-7), with the number it
/// held where it held one. Nothing else of the header is kept (SMP-8).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeftOutKey {
    pub key: &'static str,
    pub held: Option<f64>,
}

/// What a model's file and the release say of its sampling values. The
/// site's values are added when they are asked for, since a site may change
/// them while the model stays loaded.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelSampling {
    /// The catalog's set, and its set for answers without thinking.
    catalog: Option<([f64; 7], Option<[f64; 7]>)>,
    /// The file's values that are within their bounds.
    file: [Option<f64>; 7],
    pub left_out: Vec<LeftOutKey>,
    /// The file's keys for steps the engine does not apply (SMP-20).
    pub other_file_keys: Vec<&'static str>,
    /// Whether the model's runtime applies a temperature, `top_p` and
    /// `top_k` and nothing else (SMP-23).
    applies_three_values_only: bool,
}

/// What a request without values gets from a model, under the site's values
/// of the moment.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelsValues {
    pub values: ChosenSet,
    /// The values of an answer made with thinking switched off, where the
    /// catalog has a set for those (SMP-10).
    pub without_thinking: Option<ChosenSet>,
    /// The values the model's runtime does not apply (SMP-23).
    pub not_applied: Vec<SamplingValue>,
}

// Every number kept here is finite: a value within its bounds, or what a
// file's key held where that is one.
impl Eq for ModelSampling {}

impl ModelSampling {
    pub fn of(
        header: Option<&GgufHeader>,
        file_digests: &[Sha256Digest],
        host: ModelHost,
    ) -> Result<Self, ServeError> {
        let entry = ReleaseCatalog::get()?.entry_of(file_digests);
        let catalog = match entry.and_then(|entry| entry.sampling.as_ref()) {
            Some(set) => {
                let second = entry.and_then(|entry| entry.sampling_without_thinking.as_ref());
                Some((
                    catalog_set(set).map_err(outside_the_catalogs_bounds)?,
                    second
                        .map(catalog_set)
                        .transpose()
                        .map_err(outside_the_catalogs_bounds)?,
                ))
            }
            None => None,
        };
        let keys = header.map(SamplingKeys::of_header).unwrap_or_default();
        let (file, left_out) = file_values(&keys);
        Ok(Self {
            catalog,
            file,
            left_out,
            other_file_keys: keys.other_keys,
            applies_three_values_only: matches!(
                host,
                ModelHost::NpuCard | ModelHost::LanguageWorker(_)
            ),
        })
    }

    /// A model no place states a value for, in the engine.
    #[cfg(test)]
    pub(crate) fn stating_nothing() -> Self {
        Self {
            catalog: None,
            file: [None; 7],
            left_out: Vec::new(),
            other_file_keys: Vec::new(),
            applies_three_values_only: false,
        }
    }

    pub fn under(&self, site: Option<&SamplingValues>) -> ModelsValues {
        let site: [Option<f64>; 7] = {
            let mut stated = [None; 7];
            for (value, number) in site.into_iter().flat_map(SamplingValues::stated) {
                if let Some(position) = VALUES.iter().position(|listed| *listed == value) {
                    stated[position] = Some(number);
                }
            }
            stated
        };
        let chosen = |catalog: Option<&[f64; 7]>| {
            ChosenSet(std::array::from_fn(|position| {
                let places = [
                    (site[position], ValueSource::Site),
                    (catalog.map(|set| set[position]), ValueSource::Catalog),
                    (self.file[position], ValueSource::File),
                ];
                places
                    .into_iter()
                    .find_map(|(value, source)| {
                        Some(Chosen {
                            value: value?,
                            source,
                        })
                    })
                    .unwrap_or(Chosen {
                        value: engines_own(VALUES[position]),
                        source: ValueSource::Engine,
                    })
            }))
        };
        let (first, second) = match &self.catalog {
            Some((first, second)) => (Some(first), second.as_ref()),
            None => (None, None),
        };
        let values = chosen(first);
        let without_thinking = second.map(|second| chosen(Some(second)));
        let not_applied = if self.applies_three_values_only {
            let switches_a_step_on = |set: &ChosenSet, value: SamplingValue| {
                let chosen = set.of(value);
                chosen.source != ValueSource::Engine && chosen.value != switched_off(value)
            };
            [
                SamplingValue::MinP,
                SamplingValue::RepeatPenalty,
                SamplingValue::PresencePenalty,
            ]
            .into_iter()
            .filter(|value| {
                switches_a_step_on(&values, *value)
                    || without_thinking
                        .as_ref()
                        .is_some_and(|set| switches_a_step_on(set, *value))
            })
            .collect()
        } else {
            Vec::new()
        };
        ModelsValues {
            values,
            without_thinking,
            not_applied,
        }
    }

    pub fn applies_three_values_only(&self) -> bool {
        self.applies_three_values_only
    }
}

impl ModelsValues {
    /// The set an answer is drawn with (SMP-10).
    pub fn for_an_answer(&self, thinking_is_off: bool) -> &ChosenSet {
        match &self.without_thinking {
            Some(set) if thinking_is_off => set,
            _ => &self.values,
        }
    }
}

/// What the log entry of a load says of the values the model's answers are
/// drawn with (SMP-21): each value and the place it comes from, the file's
/// keys that are left out with the number they held (SMP-8), and what is not
/// applied (SMP-20, SMP-23).
pub(crate) fn logged_sampling(info: &ModelInfo, settings: &ServeSettings) -> Vec<(String, String)> {
    let Some(sampling) = &info.sampling else {
        return Vec::new();
    };
    let chosen = sampling.under(settings.sampling_values.get(&info.name));
    let mut fields = Vec::new();
    let sets = [
        ("sampling", Some(&chosen.values)),
        (
            "sampling_without_thinking",
            chosen.without_thinking.as_ref(),
        ),
    ];
    for (prefix, set) in sets {
        for (value, of) in set.into_iter().flat_map(ChosenSet::named) {
            fields.push((
                format!("{prefix}_{}", value.name()),
                format!("{} ({})", of.value, of.source.name()),
            ));
        }
    }
    let left_out: Vec<String> = sampling
        .left_out
        .iter()
        .map(|left_out| match left_out.held {
            Some(number) => format!("{} ({number})", left_out.key),
            None => format!("{} (no number)", left_out.key),
        })
        .collect();
    let not_applied: Vec<&str> = chosen
        .not_applied
        .iter()
        .map(|value| value.name())
        .collect();
    let lists = [
        ("sampling_file_values_left_out", left_out.join(", ")),
        (
            "sampling_file_keys_not_applied",
            sampling.other_file_keys.join(", "),
        ),
        ("sampling_not_applied_by_runtime", not_applied.join(", ")),
    ];
    fields.extend(
        lists
            .into_iter()
            .filter(|(_, listed)| !listed.is_empty())
            .map(|(name, listed)| (name.to_string(), listed)),
    );
    fields
}

/// The value at which a step changes nothing.
pub(crate) const fn switched_off(value: SamplingValue) -> f64 {
    match value {
        SamplingValue::Temperature | SamplingValue::TopP | SamplingValue::RepeatPenalty => 1.0,
        SamplingValue::TopK
        | SamplingValue::MinP
        | SamplingValue::RepeatLastN
        | SamplingValue::PresencePenalty
        | SamplingValue::FrequencyPenalty => 0.0,
    }
}

/// The seven numbers of a catalog's set, or the first that is outside its
/// bounds (SMP-12).
pub(crate) fn catalog_set(set: &CatalogSampling) -> Result<[f64; 7], SamplingValue> {
    let numbers = VALUES.map(|value| match value {
        SamplingValue::Temperature => set.temperature,
        SamplingValue::TopP => set.top_p,
        SamplingValue::TopK => f64::from(set.top_k),
        SamplingValue::MinP => set.min_p,
        SamplingValue::RepeatPenalty => set.repeat_penalty,
        SamplingValue::RepeatLastN => f64::from(set.repeat_last_n),
        SamplingValue::PresencePenalty | SamplingValue::FrequencyPenalty => set.presence_penalty,
    });
    match VALUES
        .into_iter()
        .zip(numbers)
        .find(|(value, number)| !value.allows(*number))
    {
        Some((value, _)) => Err(value),
        None => Ok(numbers),
    }
}

fn outside_the_catalogs_bounds(value: SamplingValue) -> ServeError {
    ServeError::Engine(format!(
        "the catalog carried in this release states a {} that {}",
        value.name(),
        value.bounds()
    ))
}

/// SMP-6 and SMP-7: the file's values within their bounds, and the keys
/// whose value is left out.
fn file_values(keys: &SamplingKeys) -> ([Option<f64>; 7], Vec<LeftOutKey>) {
    let mut left_out = Vec::new();
    let values = VALUES.map(|value| {
        let stated: Option<StatedKey> = match value {
            SamplingValue::Temperature => keys.temperature,
            SamplingValue::TopP => keys.top_p,
            SamplingValue::TopK => keys.top_k,
            SamplingValue::MinP => keys.min_p,
            SamplingValue::RepeatPenalty => keys.penalty_repeat,
            SamplingValue::RepeatLastN => keys.penalty_last_n,
            // A file has no key for it.
            SamplingValue::PresencePenalty | SamplingValue::FrequencyPenalty => None,
        };
        let stated = stated?;
        match stated.value {
            StatedValue::Number(number) if value.allows(number) => Some(number),
            StatedValue::Number(number) => {
                left_out.push(LeftOutKey {
                    key: stated.key,
                    held: number.is_finite().then_some(number),
                });
                None
            }
            StatedValue::NotANumber => {
                left_out.push(LeftOutKey {
                    key: stated.key,
                    held: None,
                });
                None
            }
        }
    });
    (values, left_out)
}

#[cfg(test)]
#[path = "sampling_tests.rs"]
mod tests;
