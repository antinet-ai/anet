//! The values a model's file states for drawing an answer's words
//! (specs/0202, SMP-6): the `general.sampling.*` keys a converter writes
//! from the maker's own settings. The numbers are handed on as the file
//! holds them; whoever uses them bounds them.

use crate::{GgufHeader, MetadataValue};

const TEMPERATURE_KEY: &str = "general.sampling.temp";
const TOP_K_KEY: &str = "general.sampling.top_k";
const TOP_P_KEY: &str = "general.sampling.top_p";
const MIN_P_KEY: &str = "general.sampling.min_p";
const PENALTY_REPEAT_KEY: &str = "general.sampling.penalty_repeat";
const PENALTY_LAST_N_KEY: &str = "general.sampling.penalty_last_n";

/// The keys of steps the runtime knows and a file may state beside the six
/// values.
const OTHER_KEYS: [&str; 6] = [
    "general.sampling.sequence",
    "general.sampling.xtc_probability",
    "general.sampling.xtc_threshold",
    "general.sampling.mirostat",
    "general.sampling.mirostat_tau",
    "general.sampling.mirostat_eta",
];

/// What a file holds under one key that should be a number.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StatedValue {
    Number(f64),
    /// A text, a flag or a list. Nothing of it is kept, since a header's
    /// text comes from outside and is shown to nobody.
    NotANumber,
}

/// One of the six values under its key, for a file that has the key.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StatedKey {
    pub key: &'static str,
    pub value: StatedValue,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SamplingKeys {
    pub temperature: Option<StatedKey>,
    pub top_k: Option<StatedKey>,
    pub top_p: Option<StatedKey>,
    pub min_p: Option<StatedKey>,
    pub penalty_repeat: Option<StatedKey>,
    pub penalty_last_n: Option<StatedKey>,
    /// The other sampling keys the file carries, in the runtime's order.
    pub other_keys: Vec<&'static str>,
}

impl SamplingKeys {
    pub fn of_header(header: &GgufHeader) -> Self {
        let stated = |key: &'static str| {
            header.get(key).map(|value| StatedKey {
                key,
                value: number_of(value),
            })
        };
        Self {
            temperature: stated(TEMPERATURE_KEY),
            top_k: stated(TOP_K_KEY),
            top_p: stated(TOP_P_KEY),
            min_p: stated(MIN_P_KEY),
            penalty_repeat: stated(PENALTY_REPEAT_KEY),
            penalty_last_n: stated(PENALTY_LAST_N_KEY),
            other_keys: OTHER_KEYS
                .into_iter()
                .filter(|key| header.get(key).is_some())
                .collect(),
        }
    }
}

fn number_of(value: &MetadataValue) -> StatedValue {
    let number = match value {
        MetadataValue::U8(number) => f64::from(*number),
        MetadataValue::I8(number) => f64::from(*number),
        MetadataValue::U16(number) => f64::from(*number),
        MetadataValue::I16(number) => f64::from(*number),
        MetadataValue::U32(number) => f64::from(*number),
        MetadataValue::I32(number) => f64::from(*number),
        MetadataValue::F32(number) => shortest_wide_number(*number),
        // A count beyond what a float holds exactly is far outside every
        // bound either way.
        MetadataValue::U64(number) => *number as f64,
        MetadataValue::I64(number) => *number as f64,
        MetadataValue::F64(number) => *number,
        MetadataValue::Bool(_) | MetadataValue::String(_) | MetadataValue::Array(_) => {
            return StatedValue::NotANumber;
        }
    };
    StatedValue::Number(number)
}

/// The wide number a person would write for `number`, so that 0.6 in a file
/// is shown as 0.6 and not with the digits a narrow number adds.
pub fn shortest_wide_number(number: f32) -> f64 {
    number.to_string().parse().unwrap_or(f64::from(number))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support;
    use crate::{MetadataArray, parse};

    const SIX_KEYS: [&str; 6] = [
        TEMPERATURE_KEY,
        TOP_K_KEY,
        TOP_P_KEY,
        MIN_P_KEY,
        PENALTY_REPEAT_KEY,
        PENALTY_LAST_N_KEY,
    ];

    fn header(metadata: &[(&str, MetadataValue)]) -> GgufHeader {
        GgufHeader {
            version: 3,
            alignment: 32,
            metadata: metadata
                .iter()
                .map(|(key, value)| (key.to_string(), value.clone()))
                .collect(),
            tensors: Vec::new(),
            data_offset: 0,
            data_size: 0,
            files: Vec::new(),
        }
    }

    fn six(keys: &SamplingKeys) -> [Option<StatedKey>; 6] {
        [
            keys.temperature,
            keys.top_k,
            keys.top_p,
            keys.min_p,
            keys.penalty_repeat,
            keys.penalty_last_n,
        ]
    }

    /// SMP-6: each key as a float, as an integer and as a text.
    #[test]
    fn each_key_is_read_as_a_float_an_integer_and_a_text() {
        for (position, key) in SIX_KEYS.into_iter().enumerate() {
            for (held, read) in [
                (MetadataValue::F32(0.5), StatedValue::Number(0.5)),
                (MetadataValue::F64(0.25), StatedValue::Number(0.25)),
                (MetadataValue::I32(-5), StatedValue::Number(-5.0)),
                (MetadataValue::U32(40), StatedValue::Number(40.0)),
                (MetadataValue::I64(-1), StatedValue::Number(-1.0)),
                (MetadataValue::U8(7), StatedValue::Number(7.0)),
                (
                    MetadataValue::String("0.7\u{1b}[2J".to_string()),
                    StatedValue::NotANumber,
                ),
                (MetadataValue::Bool(true), StatedValue::NotANumber),
                (
                    MetadataValue::Array(MetadataArray::F32(vec![0.7])),
                    StatedValue::NotANumber,
                ),
            ] {
                let keys = SamplingKeys::of_header(&header(&[(key, held)]));
                let mut expected = [None; 6];
                expected[position] = Some(StatedKey { key, value: read });
                assert_eq!(six(&keys), expected, "{key}");
                assert!(keys.other_keys.is_empty());
            }
        }
    }

    #[test]
    fn a_file_without_the_keys_states_nothing() {
        let stated = header(&[("general.architecture", MetadataValue::U32(1))]);
        assert_eq!(SamplingKeys::of_header(&stated), SamplingKeys::default());
    }

    /// SMP-20: the keys of the steps the engine does not apply are named.
    #[test]
    fn the_other_sampling_keys_are_named() {
        let keys = SamplingKeys::of_header(&header(&[
            ("general.sampling.mirostat", MetadataValue::I32(2)),
            ("general.sampling.mirostat_tau", MetadataValue::F32(5.0)),
            (
                "general.sampling.sequence",
                MetadataValue::String("top_k;temperature".to_string()),
            ),
            (TEMPERATURE_KEY, MetadataValue::F32(0.7)),
        ]));
        assert_eq!(
            keys.other_keys,
            [
                "general.sampling.sequence",
                "general.sampling.mirostat",
                "general.sampling.mirostat_tau",
            ]
        );
        assert!(keys.temperature.is_some());
    }

    /// The same through the reader, from the bytes of a file.
    #[test]
    fn the_keys_are_read_from_a_file() {
        let mut key_values = Vec::new();
        test_support::key_f32(&mut key_values, TEMPERATURE_KEY, 0.6);
        test_support::key_u32(&mut key_values, TOP_K_KEY, 20);
        test_support::key_string(&mut key_values, TOP_P_KEY, "high");
        let keys =
            SamplingKeys::of_header(&parse(&test_support::file(&key_values, 3, &[])).unwrap());
        assert_eq!(
            keys.temperature.map(|stated| stated.value),
            Some(StatedValue::Number(0.6))
        );
        assert_eq!(
            keys.top_k.map(|stated| stated.value),
            Some(StatedValue::Number(20.0))
        );
        assert_eq!(
            keys.top_p.map(|stated| stated.value),
            Some(StatedValue::NotANumber)
        );
        assert_eq!(keys.min_p, None);
    }
}
