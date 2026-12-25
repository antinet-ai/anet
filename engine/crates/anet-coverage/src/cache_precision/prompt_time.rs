//! The one time every prompt of the measurement is written at (specs/0173,
//! Measurement C). Some chat templates write the day into the prompt, and a
//! measurement runs for days.

use crate::CoverageError;
use anet_explain::template_clock::RenderingTime;
use serde::{Deserialize, Serialize};

/// Noon in UTC on [`DAY`].
const SECONDS: i64 = 1_798_113_600;
const DAY: &str = "2026-12-24";

/// The time the engine is given for every prompt, and the day a chat template
/// reads from it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct PromptTime {
    seconds: i64,
    /// In the time zone of the machine.
    day: String,
}

impl PromptTime {
    /// That of every trial and test, where the machine's time zone gives
    /// the day the spec names.
    pub(super) fn of_the_measurement() -> Result<Self, CoverageError> {
        let time = chrono::DateTime::from_timestamp(SECONDS, 0)
            .ok_or_else(|| CoverageError::Usage(format!("{SECONDS} is not a time")))?
            .with_timezone(&chrono::Local);
        Self::on_the_day(time.format("%Y-%m-%d").to_string())
    }

    pub(super) fn rendering_time(&self) -> RenderingTime {
        RenderingTime::from_seconds(self.seconds)
    }

    pub(super) fn on_the_day(day: String) -> Result<Self, CoverageError> {
        if day != DAY {
            return Err(CoverageError::Usage(format!(
                "the prompts of the measurement are of {DAY}, and in this machine's time zone they would be of {day}"
            )));
        }
        Ok(Self {
            seconds: SECONDS,
            day,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_time_is_noon_in_utc_on_the_day_the_spec_names() {
        let time = chrono::DateTime::from_timestamp(SECONDS, 0).unwrap();
        assert_eq!(time.to_rfc3339(), format!("{DAY}T12:00:00+00:00"));
        let given = PromptTime::on_the_day(DAY.to_string()).unwrap();
        assert_eq!(given.rendering_time().seconds(), SECONDS);
    }

    #[test]
    fn a_time_zone_with_another_day_is_refused() {
        let refusal = PromptTime::on_the_day("2026-12-25".to_string()).unwrap_err();
        assert!(refusal.to_string().contains("time zone"), "{refusal}");
    }
}
