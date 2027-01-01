//! What a model's details say of the values its answers are drawn with
//! (specs/0202, SMP-19, SMP-20, SMP-23, and SMP-8 for what a file's key
//! held): each value with the place it comes from, and what is not applied.

use crate::sampling::{Chosen, ChosenSet, ModelSampling, ModelsValues};
use anet_trust::{SamplingValue, SamplingValues};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct SamplingFields {
    /// What a request that names no value gets.
    pub values: SetFields,
    /// What it gets for an answer made with thinking switched off, where
    /// the release's catalog has other values for that.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub without_thinking: Option<SetFields>,
    /// The file's sampling keys whose value is not used, because it is
    /// outside its bounds or no number.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub file_values_left_out: Vec<LeftOutField>,
    /// The file's keys for steps anet does not apply.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub file_keys_not_applied: Vec<&'static str>,
    /// The values the model's runtime does not apply: it takes a
    /// temperature, `top_p` and `top_k` alone.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub not_applied_by_its_runtime: Vec<&'static str>,
}

#[derive(Debug, Serialize)]
pub struct SetFields {
    pub temperature: ValueField,
    pub top_p: ValueField,
    pub top_k: ValueField,
    pub min_p: ValueField,
    pub repeat_penalty: ValueField,
    /// -1 is the whole context.
    pub repeat_last_n: ValueField,
    pub presence_penalty: ValueField,
}

#[derive(Debug, Serialize)]
pub struct ValueField {
    pub value: serde_json::Number,
    /// `site`, `catalog`, `file` or `engine`.
    pub from: &'static str,
}

#[derive(Debug, Serialize)]
pub struct LeftOutField {
    pub key: &'static str,
    /// The number the key held; absent where it held none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub held: Option<serde_json::Number>,
}

impl SamplingFields {
    pub(super) fn of(sampling: &ModelSampling, site: Option<&SamplingValues>) -> Self {
        let ModelsValues {
            values,
            without_thinking,
            not_applied,
        } = sampling.under(site);
        Self {
            values: SetFields::of(&values),
            without_thinking: without_thinking.as_ref().map(SetFields::of),
            file_values_left_out: sampling
                .left_out
                .iter()
                .map(|left_out| LeftOutField {
                    key: left_out.key,
                    held: left_out.held.and_then(serde_json::Number::from_f64),
                })
                .collect(),
            file_keys_not_applied: sampling.other_file_keys.clone(),
            not_applied_by_its_runtime: not_applied.into_iter().map(SamplingValue::name).collect(),
        }
    }

    /// The values as lines of a name and a number, as apps of the local API
    /// read a model's parameters.
    pub(super) fn parameter_lines(&self) -> String {
        let SetFields {
            temperature,
            top_p,
            top_k,
            min_p,
            repeat_penalty,
            repeat_last_n,
            presence_penalty,
        } = &self.values;
        [
            (SamplingValue::Temperature, temperature),
            (SamplingValue::TopP, top_p),
            (SamplingValue::TopK, top_k),
            (SamplingValue::MinP, min_p),
            (SamplingValue::RepeatPenalty, repeat_penalty),
            (SamplingValue::RepeatLastN, repeat_last_n),
            (SamplingValue::PresencePenalty, presence_penalty),
        ]
        .map(|(value, field)| format!("{} {}", value.name(), field.value))
        .join("\n")
    }
}

impl SetFields {
    fn of(set: &ChosenSet) -> Self {
        let field = |value| ValueField::of(value, set.of(value));
        Self {
            temperature: field(SamplingValue::Temperature),
            top_p: field(SamplingValue::TopP),
            top_k: field(SamplingValue::TopK),
            min_p: field(SamplingValue::MinP),
            repeat_penalty: field(SamplingValue::RepeatPenalty),
            repeat_last_n: field(SamplingValue::RepeatLastN),
            presence_penalty: field(SamplingValue::PresencePenalty),
        }
    }
}

impl ValueField {
    fn of(value: SamplingValue, chosen: Chosen) -> Self {
        let counted = matches!(value, SamplingValue::TopK | SamplingValue::RepeatLastN);
        Self {
            value: if counted {
                serde_json::Number::from(chosen.value as i64)
            } else {
                // Every chosen value is within its bounds, so it is a number.
                serde_json::Number::from_f64(chosen.value).unwrap_or_else(|| 0.into())
            },
            from: chosen.source.name(),
        }
    }
}
