//! What one comparison run writes per engine and model (specs/0064, CMP-4,
//! CMP-5, CMP-8 and CMP-9).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const RECORD_FORMAT: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineFacts {
    pub name: String,
    pub version: String,
    pub source_revision: String,
    pub start_command: String,
    pub runtime_under_it: String,
    pub gpu: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelFacts {
    pub name: String,
    pub file_sha256: String,
    pub quantisation: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Better {
    Higher,
    Lower,
}

/// One cell of the comparison: a figure, or the reason there is none. A
/// cell is never empty and never estimated (CMP-8).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cell {
    Measured {
        median: f64,
        lowest: f64,
        highest: f64,
        unit: String,
        better: Better,
    },
    Unavailable {
        reason: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineRecord {
    pub format: u32,
    pub engine: EngineFacts,
    pub model: ModelFacts,
    pub machine: String,
    pub threads: u32,
    pub context_tokens_per_request: u32,
    pub requests_served_at_once: u32,
    pub recorded_passes: usize,
    pub cells: BTreeMap<String, Cell>,
    /// Facts about the run that are not figures to rank, such as the
    /// prompt's length as the engine counted it.
    pub notes: BTreeMap<String, String>,
}

/// The middle value, with the lowest and highest (CMP-5).
pub fn measured(values: &[f64], unit: &str, better: Better) -> Cell {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let (Some(lowest), Some(highest)) = (sorted.first().copied(), sorted.last().copied()) else {
        return Cell::Unavailable {
            reason: "no pass gave a figure".to_string(),
        };
    };
    Cell::Measured {
        median: percentile(&sorted, 50),
        lowest,
        highest,
        unit: unit.to_string(),
        better,
    }
}

/// The value at `percent` of `sorted`, which must not be empty: the
/// nearest rank, and for the median of an even count the mean of the two
/// middle values.
pub fn percentile(sorted: &[f64], percent: usize) -> f64 {
    if percent == 50 && sorted.len().is_multiple_of(2) {
        let upper = sorted.len() / 2;
        return (sorted[upper - 1] + sorted[upper]) / 2.0;
    }
    let rank = (sorted.len() * percent).div_ceil(100).max(1);
    sorted[rank - 1]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_median_is_the_middle_pass_with_the_extremes_beside_it() {
        let cell = measured(&[5.0, 1.0, 9.0, 3.0, 7.0], "s", Better::Lower);
        let Cell::Measured {
            median,
            lowest,
            highest,
            ..
        } = cell
        else {
            panic!("{cell:?}");
        };
        assert_eq!((median, lowest, highest), (5.0, 1.0, 9.0));
    }

    #[test]
    fn an_even_count_takes_the_mean_of_the_two_middle_values() {
        assert_eq!(percentile(&[1.0, 2.0, 4.0, 8.0], 50), 3.0);
    }

    #[test]
    fn the_95th_percentile_is_the_nearest_rank() {
        let sorted: Vec<f64> = (1..=20).map(f64::from).collect();
        assert_eq!(percentile(&sorted, 95), 19.0);
        assert_eq!(percentile(&[4.0], 95), 4.0);
    }

    #[test]
    fn no_values_give_a_cell_that_says_so() {
        assert!(matches!(
            measured(&[], "s", Better::Lower),
            Cell::Unavailable { .. }
        ));
    }
}
