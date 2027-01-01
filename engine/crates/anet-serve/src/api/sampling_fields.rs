//! The sampling values a request names, and the steps its answer is drawn
//! with once the model's own values are known (specs/0202, SMP-1 to SMP-4,
//! SMP-17, SMP-23).

use super::bounds::bound;
use super::types::ChatCompletionRequest;
use crate::errors::ServeError;
use crate::sampling::{ChosenSet, engines_own, switched_off};
use anet_explain::sampler_config::{RepetitionPenalties, SamplerConfig, TokenDraw};
use anet_gguf::sampling::shortest_wide_number;
use anet_trust::SamplingValue;

/// Every value a request can name: the seven of a model, and the penalty
/// for frequency.
const OF_A_REQUEST: [SamplingValue; 8] = [
    SamplingValue::Temperature,
    SamplingValue::TopP,
    SamplingValue::TopK,
    SamplingValue::MinP,
    SamplingValue::RepeatPenalty,
    SamplingValue::RepeatLastN,
    SamplingValue::PresencePenalty,
    SamplingValue::FrequencyPenalty,
];

/// The values a worker that applies a temperature, `top_p` and `top_k`
/// alone is not given from the model's own (SMP-23).
const BEYOND_THREE_VALUES: [SamplingValue; 3] = [
    SamplingValue::MinP,
    SamplingValue::RepeatPenalty,
    SamplingValue::PresencePenalty,
];

/// What a request names of the values its answer is drawn with, each within
/// its bounds (SMP-3). The order is that of [`OF_A_REQUEST`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NamedSampling([Option<f64>; 8]);

/// The values an answer is drawn with, whoever named them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrawnWith {
    values: [f64; 8],
    /// The penalties the request itself names, which alone stand at
    /// temperature 0 (SMP-4).
    named_penalties: Option<RepetitionPenalties>,
}

impl DrawnWith {
    pub fn value(&self, value: SamplingValue) -> f64 {
        self.values[position_of(value)]
    }
}

fn position_of(value: SamplingValue) -> usize {
    OF_A_REQUEST
        .iter()
        .position(|listed| *listed == value)
        .expect("every sampling value is one a request can name")
}

impl NamedSampling {
    /// SMP-17: a value outside its bounds is refused with the name of its
    /// field.
    pub(super) fn of(request: &ChatCompletionRequest) -> Result<Self, ServeError> {
        let repeat_penalty = match (request.repeat_penalty, request.repetition_penalty) {
            (Some(one), Some(other)) if one != other => {
                return Err(bound(
                    "repetition_penalty",
                    "differs from repeat_penalty; send one of the two",
                ));
            }
            (one, other) => one.or(other),
        };
        let sent = OF_A_REQUEST.map(|value| match value {
            SamplingValue::Temperature => request.temperature.map(shortest_wide_number),
            SamplingValue::TopP => request.top_p.map(shortest_wide_number),
            SamplingValue::TopK => request.top_k.map(f64::from),
            SamplingValue::MinP => request.min_p.map(shortest_wide_number),
            SamplingValue::RepeatPenalty => repeat_penalty.map(shortest_wide_number),
            SamplingValue::RepeatLastN => request.repeat_last_n.map(f64::from),
            SamplingValue::PresencePenalty => request.presence_penalty.map(shortest_wide_number),
            SamplingValue::FrequencyPenalty => request.frequency_penalty.map(shortest_wide_number),
        });
        for (value, number) in OF_A_REQUEST.into_iter().zip(sent) {
            if number.is_some_and(|number| !value.allows_in_a_request(number)) {
                return Err(bound(value.name(), value.bounds_in_a_request()));
            }
        }
        Ok(Self(sent))
    }

    /// Each value from the request where it names one, then from the
    /// model's set, then the engine's own (SMP-1, SMP-2). A model whose
    /// runtime applies three values alone gives no others (SMP-23).
    pub(super) fn completed_from(
        &self,
        models: Option<&ChosenSet>,
        model_applies_three_values_only: bool,
    ) -> DrawnWith {
        let named_penalties = self.named_penalties();
        let mut values: [f64; 8] = std::array::from_fn(|position| {
            let value = OF_A_REQUEST[position];
            if let Some(named) = self.0[position] {
                return named;
            }
            if model_applies_three_values_only && BEYOND_THREE_VALUES.contains(&value) {
                return switched_off(value);
            }
            match models {
                Some(set) if value != SamplingValue::FrequencyPenalty => set.of(value).value,
                _ => engines_own(value),
            }
        });
        // A look-back of 0 that the request did not name would switch off
        // the penalty it did name. The model's own penalties stay off, as
        // that 0 has them (SMP-30).
        let look_back = position_of(SamplingValue::RepeatLastN);
        if named_penalties.is_some() && self.0[look_back].is_none() && values[look_back] == 0.0 {
            values[look_back] = f64::from(SamplingValue::WHOLE_CONTEXT);
            for penalty in [
                SamplingValue::RepeatPenalty,
                SamplingValue::PresencePenalty,
                SamplingValue::FrequencyPenalty,
            ] {
                let position = position_of(penalty);
                values[position] = self.0[position].unwrap_or(switched_off(penalty));
            }
        }
        DrawnWith {
            values,
            named_penalties,
        }
    }

    /// The penalties the request names, where one of them changes a score;
    /// one it does not name is off.
    fn named_penalties(&self) -> Option<RepetitionPenalties> {
        let named = |value| self.0[position_of(value)];
        let or_off = |value| named(value).unwrap_or(switched_off(value));
        penalties_of(
            named(SamplingValue::RepeatLastN).unwrap_or(f64::from(SamplingValue::WHOLE_CONTEXT)),
            or_off(SamplingValue::RepeatPenalty),
            or_off(SamplingValue::PresencePenalty),
            or_off(SamplingValue::FrequencyPenalty),
        )
    }
}

/// `None` where no penalty changes a score.
fn penalties_of(
    look_back: f64,
    repeat: f64,
    presence: f64,
    frequency: f64,
) -> Option<RepetitionPenalties> {
    let changes_a_score = look_back != switched_off(SamplingValue::RepeatLastN)
        && (repeat != switched_off(SamplingValue::RepeatPenalty)
            || presence != 0.0
            || frequency != 0.0);
    changes_a_score.then_some(RepetitionPenalties {
        last_tokens: look_back as i32,
        repeat: repeat as f32,
        frequency: frequency as f32,
        presence: presence as f32,
    })
}

impl DrawnWith {
    /// `sampler` with its steps replaced by these values; its seed, its
    /// grammar and what it holds about thinking stay. At temperature 0 the
    /// likeliest word is taken, after the penalties the request itself
    /// names and no others (SMP-4).
    pub(super) fn steps_of(&self, sampler: SamplerConfig) -> SamplerConfig {
        let number = |value| self.value(value) as f32;
        let temperature = number(SamplingValue::Temperature);
        let without_steps = SamplerConfig {
            penalties: None,
            dry: None,
            top_k: None,
            typical_p: None,
            top_p: None,
            min_p: None,
            xtc: None,
            temperature: None,
            draw: TokenDraw::Likeliest,
            ..sampler
        };
        if temperature == 0.0 {
            return SamplerConfig {
                penalties: self.named_penalties,
                ..without_steps
            };
        }
        let top_k = self.value(SamplingValue::TopK) as i32;
        let min_p = number(SamplingValue::MinP);
        SamplerConfig {
            penalties: penalties_of(
                self.value(SamplingValue::RepeatLastN),
                self.value(SamplingValue::RepeatPenalty),
                self.value(SamplingValue::PresencePenalty),
                self.value(SamplingValue::FrequencyPenalty),
            ),
            top_k: (top_k > 0).then_some(top_k),
            top_p: Some(number(SamplingValue::TopP)),
            min_p: (min_p > 0.0).then_some(min_p),
            temperature: Some(temperature),
            draw: TokenDraw::Random,
            ..without_steps
        }
    }
}

#[cfg(test)]
#[path = "sampling_fields_tests.rs"]
mod tests;
