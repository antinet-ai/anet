//! The values an answer's words are drawn with, as a site sets them for one
//! model, and the bounds of each value wherever it comes from (specs/0202,
//! SMP-13 to SMP-16).

use super::sessions::ServeSettings;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// One of the values a request, a site, a catalog entry or a model's file
/// can state. A request alone can name the penalty for frequency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingValue {
    Temperature,
    TopP,
    TopK,
    MinP,
    RepeatPenalty,
    RepeatLastN,
    PresencePenalty,
    FrequencyPenalty,
}

impl SamplingValue {
    /// The seven a site, a catalog entry and a request can all state.
    pub const OF_A_MODEL: [Self; 7] = [
        Self::Temperature,
        Self::TopP,
        Self::TopK,
        Self::MinP,
        Self::RepeatPenalty,
        Self::RepeatLastN,
        Self::PresencePenalty,
    ];

    /// The look-back that means the whole context of the answer.
    pub const WHOLE_CONTEXT: i32 = -1;

    /// The name a request, a setting and a model's details give it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Temperature => "temperature",
            Self::TopP => "top_p",
            Self::TopK => "top_k",
            Self::MinP => "min_p",
            Self::RepeatPenalty => "repeat_penalty",
            Self::RepeatLastN => "repeat_last_n",
            Self::PresencePenalty => "presence_penalty",
            Self::FrequencyPenalty => "frequency_penalty",
        }
    }

    /// SMP-13. A value that is no number, or no whole number where one is
    /// counted, is outside every bound.
    pub fn allows(self, value: f64) -> bool {
        let is_whole = value.fract() == 0.0;
        match self {
            Self::Temperature | Self::PresencePenalty => (0.0..=2.0).contains(&value),
            Self::FrequencyPenalty => (-2.0..=2.0).contains(&value),
            Self::TopP => value > 0.0 && value <= 1.0,
            Self::TopK => is_whole && (0.0..=1000.0).contains(&value),
            Self::MinP => (0.0..1.0).contains(&value),
            Self::RepeatPenalty => (1.0..=2.0).contains(&value),
            Self::RepeatLastN => {
                is_whole
                    && (value == f64::from(Self::WHOLE_CONTEXT)
                        || (0.0..=32_768.0).contains(&value))
            }
        }
    }

    /// As [`Self::allows`], for a value a request names: a penalty for
    /// presence may favour words there too, as the API it comes from has it.
    pub fn allows_in_a_request(self, value: f64) -> bool {
        match self {
            Self::PresencePenalty => Self::FrequencyPenalty.allows(value),
            _ => self.allows(value),
        }
    }

    pub const fn bounds_in_a_request(self) -> &'static str {
        match self {
            Self::PresencePenalty => Self::FrequencyPenalty.bounds(),
            _ => self.bounds(),
        }
    }

    pub const fn bounds(self) -> &'static str {
        match self {
            Self::Temperature | Self::PresencePenalty => "must be between 0 and 2",
            Self::FrequencyPenalty => "must be between -2 and 2",
            Self::TopP => "must be above 0 and at most 1",
            Self::TopK => "must be a whole number between 0 and 1000",
            Self::MinP => "must be at least 0 and below 1",
            Self::RepeatPenalty => "must be between 1 and 2",
            Self::RepeatLastN => "must be -1 or a whole number between 0 and 32768",
        }
    }

    const fn site_refusal(self) -> &'static str {
        match self {
            Self::Temperature => "a model's temperature must be between 0 and 2",
            Self::TopP => "a model's top_p must be above 0 and at most 1",
            Self::TopK => "a model's top_k must be between 0 and 1000",
            Self::MinP => "a model's min_p must be at least 0 and below 1",
            Self::RepeatPenalty => "a model's repeat_penalty must be between 1 and 2",
            Self::RepeatLastN => "a model's repeat_last_n must be -1 or between 0 and 32768",
            Self::PresencePenalty => "a model's presence_penalty must be between 0 and 2",
            Self::FrequencyPenalty => "a model's frequency_penalty must be between -2 and 2",
        }
    }
}

/// The values a site sets for one model. A value left out comes from the
/// next place that states it (SMP-1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SamplingValues {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_last_n: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
}

// The numbers are kept as wide as the settings file writes them, so a site
// reads back what it wrote. The settings compare as a whole and are read
// from JSON, which has no number that differs from itself.
impl Eq for SamplingValues {}

impl SamplingValues {
    /// Each value that is stated, by what it is.
    pub fn stated(&self) -> impl Iterator<Item = (SamplingValue, f64)> {
        [
            (SamplingValue::Temperature, self.temperature),
            (SamplingValue::TopP, self.top_p),
            (SamplingValue::TopK, self.top_k.map(f64::from)),
            (SamplingValue::MinP, self.min_p),
            (SamplingValue::RepeatPenalty, self.repeat_penalty),
            (
                SamplingValue::RepeatLastN,
                self.repeat_last_n.map(f64::from),
            ),
            (SamplingValue::PresencePenalty, self.presence_penalty),
        ]
        .into_iter()
        .filter_map(|(which, value)| Some((which, value?)))
    }

    /// Each stated value as its own number is written, which the short
    /// form of a wider number would not be.
    fn written(&self) -> BTreeMap<&'static str, String> {
        fn text(value: Option<impl ToString>) -> Option<String> {
            value.map(|value| value.to_string())
        }
        [
            (SamplingValue::Temperature, text(self.temperature)),
            (SamplingValue::TopP, text(self.top_p)),
            (SamplingValue::TopK, text(self.top_k)),
            (SamplingValue::MinP, text(self.min_p)),
            (SamplingValue::RepeatPenalty, text(self.repeat_penalty)),
            (SamplingValue::RepeatLastN, text(self.repeat_last_n)),
            (SamplingValue::PresencePenalty, text(self.presence_penalty)),
        ]
        .into_iter()
        .filter_map(|(which, value)| Some((which.name(), value?)))
        .collect()
    }

    /// The first value outside its bounds (SMP-15).
    pub fn out_of_bounds(&self) -> Option<SamplingValue> {
        self.stated()
            .find(|(which, value)| !which.allows(*value))
            .map(|(which, _)| which)
    }
}

impl ServeSettings {
    pub(super) fn sampling_values_refusal(&self) -> Option<&'static str> {
        if self.sampling_values.len() > Self::MAX_TEMPLATE_DEFAULT_MODELS {
            return Some("sampling values may be given for at most 64 models");
        }
        self.sampling_values.iter().find_map(|(model, values)| {
            if model.is_empty() || model.len() > Self::MAX_TEMPLATE_MODEL_NAME_BYTES {
                return Some("a model with sampling values is named in 1 to 128 bytes");
            }
            if values.stated().next().is_none() {
                return Some("a model's sampling values state at least one value");
            }
            values.out_of_bounds().map(SamplingValue::site_refusal)
        })
    }
}

/// What the log says of one model whose values a change of settings set or
/// removed (SMP-16).
#[derive(Debug, PartialEq, Eq)]
pub(super) struct SamplingChange {
    pub model: String,
    pub change: &'static str,
    /// Each value that was set, with its number, and each that was taken
    /// away, with `removed`.
    pub values: Vec<(&'static str, String)>,
}

pub(super) const VALUE_REMOVED: &str = "removed";

/// The models whose values differ between `earlier` and `now`.
pub(super) fn changes_to_log(
    earlier: &BTreeMap<String, SamplingValues>,
    now: &BTreeMap<String, SamplingValues>,
) -> Vec<SamplingChange> {
    let models: std::collections::BTreeSet<&String> = earlier.keys().chain(now.keys()).collect();
    models
        .into_iter()
        .filter_map(|model| {
            let before = earlier.get(model).map(SamplingValues::written);
            let after = now.get(model).map(SamplingValues::written);
            if before == after {
                return None;
            }
            let change = match after {
                Some(_) => "sampling_values_set",
                None => "sampling_values_removed",
            };
            let (before, after) = (before.unwrap_or_default(), after.unwrap_or_default());
            let values = SamplingValue::OF_A_MODEL
                .into_iter()
                .map(SamplingValue::name)
                .filter_map(|name| match (before.get(name), after.get(name)) {
                    (earlier, Some(value)) if earlier != Some(value) => Some((name, value.clone())),
                    (Some(_), None) => Some((name, VALUE_REMOVED.to_string())),
                    _ => None,
                })
                .collect();
            Some(SamplingChange {
                model: model.clone(),
                change,
                values,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings_with(model: &str, values: SamplingValues) -> ServeSettings {
        ServeSettings {
            sampling_values: BTreeMap::from([(model.to_string(), values)]),
            ..ServeSettings::default()
        }
    }

    /// SMP-13: each bound, at its edge and one step outside.
    #[test]
    fn every_value_is_allowed_to_its_bound_and_no_further() {
        use SamplingValue::*;
        for (which, allowed, refused) in [
            (Temperature, vec![0.0, 0.8, 2.0], vec![-0.1, 2.1, f64::NAN]),
            (TopP, vec![0.01, 1.0], vec![0.0, 1.01, -1.0]),
            (TopK, vec![0.0, 40.0, 1000.0], vec![-1.0, 1001.0, 2.5]),
            (MinP, vec![0.0, 0.05, 0.99], vec![-0.01, 1.0]),
            (RepeatPenalty, vec![1.0, 1.05, 2.0], vec![0.99, 2.01]),
            (
                RepeatLastN,
                vec![-1.0, 0.0, 64.0, 32_768.0],
                vec![-2.0, 32_769.0, 0.5],
            ),
            (PresencePenalty, vec![0.0, 1.5, 2.0], vec![-0.1, 2.1]),
            (FrequencyPenalty, vec![-2.0, 0.0, 2.0], vec![-2.1, 2.1]),
        ] {
            for value in allowed {
                assert!(which.allows(value), "{} {value}", which.name());
            }
            for value in refused {
                assert!(!which.allows(value), "{} {value}", which.name());
            }
        }
    }

    /// SMP-13: a request alone may name a penalty for presence below 0.
    #[test]
    fn a_request_may_favour_words_that_are_there() {
        for value in [-2.0, 0.0, 2.0] {
            assert!(SamplingValue::PresencePenalty.allows_in_a_request(value));
        }
        assert!(!SamplingValue::PresencePenalty.allows_in_a_request(-2.1));
        assert!(!SamplingValue::RepeatPenalty.allows_in_a_request(0.5));
    }

    /// SMP-14: a file written before the setting existed opens, and the
    /// setting round-trips with only the values it states.
    #[test]
    fn sampling_values_open_and_round_trip() {
        let mut written = serde_json::to_value(ServeSettings::default()).unwrap();
        written.as_object_mut().unwrap().remove("sampling_values");
        let opened: ServeSettings = serde_json::from_value(written).unwrap();
        assert!(opened.sampling_values.is_empty());

        let settings = settings_with(
            "qwen3-4b",
            SamplingValues {
                temperature: Some(0.6),
                repeat_last_n: Some(-1),
                ..SamplingValues::default()
            },
        );
        settings.validate().unwrap();
        let written = serde_json::to_value(&settings).unwrap();
        assert_eq!(
            written["sampling_values"]["qwen3-4b"],
            serde_json::json!({ "temperature": 0.6, "repeat_last_n": -1 }),
        );
        let round_trip: ServeSettings = serde_json::from_value(written).unwrap();
        assert_eq!(round_trip.sampling_values, settings.sampling_values);
    }

    /// SMP-15: a value outside its bounds is refused with its name.
    #[test]
    fn a_value_out_of_bounds_is_refused_with_its_name() {
        let one = |values: SamplingValues| settings_with("m", values).validate();
        for (values, named) in [
            (
                SamplingValues {
                    temperature: Some(2.5),
                    ..SamplingValues::default()
                },
                "temperature",
            ),
            (
                SamplingValues {
                    top_p: Some(0.0),
                    ..SamplingValues::default()
                },
                "top_p",
            ),
            (
                SamplingValues {
                    top_k: Some(1001),
                    ..SamplingValues::default()
                },
                "top_k",
            ),
            (
                SamplingValues {
                    min_p: Some(1.0),
                    ..SamplingValues::default()
                },
                "min_p",
            ),
            (
                SamplingValues {
                    repeat_penalty: Some(0.5),
                    ..SamplingValues::default()
                },
                "repeat_penalty",
            ),
            (
                SamplingValues {
                    repeat_last_n: Some(-2),
                    ..SamplingValues::default()
                },
                "repeat_last_n",
            ),
            (
                SamplingValues {
                    presence_penalty: Some(2.5),
                    ..SamplingValues::default()
                },
                "presence_penalty",
            ),
        ] {
            let refused = one(values).unwrap_err().to_string();
            assert!(refused.contains(named), "{refused}");
        }
        let refused = one(SamplingValues::default()).unwrap_err().to_string();
        assert!(refused.contains("at least one value"), "{refused}");
        let refused = settings_with("", SamplingValues::default())
            .validate()
            .unwrap_err()
            .to_string();
        assert!(refused.contains("1 to 128 bytes"), "{refused}");
    }

    /// SMP-16.
    #[test]
    fn a_change_names_the_model_and_each_value_set_or_removed() {
        let earlier = BTreeMap::from([
            (
                "kept".to_string(),
                SamplingValues {
                    temperature: Some(0.3),
                    ..SamplingValues::default()
                },
            ),
            (
                "changed".to_string(),
                SamplingValues {
                    temperature: Some(0.3),
                    min_p: Some(0.15),
                    ..SamplingValues::default()
                },
            ),
            (
                "gone".to_string(),
                SamplingValues {
                    top_k: Some(20),
                    ..SamplingValues::default()
                },
            ),
        ]);
        let mut now = earlier.clone();
        now.remove("gone");
        now.insert(
            "changed".to_string(),
            SamplingValues {
                temperature: Some(0.2),
                repeat_penalty: Some(1.05),
                ..SamplingValues::default()
            },
        );
        let changes = changes_to_log(&earlier, &now);
        assert_eq!(
            changes,
            vec![
                SamplingChange {
                    model: "changed".to_string(),
                    change: "sampling_values_set",
                    values: vec![
                        ("temperature", "0.2".to_string()),
                        ("min_p", VALUE_REMOVED.to_string()),
                        ("repeat_penalty", "1.05".to_string()),
                    ],
                },
                SamplingChange {
                    model: "gone".to_string(),
                    change: "sampling_values_removed",
                    values: vec![("top_k", VALUE_REMOVED.to_string())],
                },
            ]
        );
        assert!(changes_to_log(&now, &now).is_empty());
    }
}
