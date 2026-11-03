//! One window of a sensor's samples: the model's context and the sample
//! that follows it (SEN-5).

use crate::errors::WindowError;
use chrono::{DateTime, Utc};

/// The samples the model sees; the checkpoint's context length.
pub const CONTEXT_LENGTH: usize = 512;
/// The last context samples the reconstruction modes score.
pub const SCORED_LENGTH: usize = 64;
/// The checkpoint's patch length; the scored samples are masked one patch at
/// a time.
pub const PATCH_LENGTH: usize = 8;
/// The context plus the next sample, which the forecast mode scores.
pub const WINDOW_LENGTH: usize = CONTEXT_LENGTH + 1;

#[derive(Debug, Clone, PartialEq)]
pub struct SensorWindow {
    sensor: String,
    next_sample_time: DateTime<Utc>,
    samples: Vec<f32>,
}

impl SensorWindow {
    /// `samples` are oldest first: 512 context samples and then the sample
    /// taken at `next_sample_time`.
    pub fn new(
        sensor: impl Into<String>,
        next_sample_time: DateTime<Utc>,
        samples: Vec<f32>,
    ) -> Result<Self, WindowError> {
        if samples.len() != WINDOW_LENGTH {
            return Err(WindowError::WrongLength(samples.len()));
        }
        if let Some((position, value)) = samples
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(WindowError::NotFinite {
                position,
                value: *value,
            });
        }
        Ok(Self {
            sensor: sensor.into(),
            next_sample_time,
            samples,
        })
    }

    pub fn sensor(&self) -> &str {
        &self.sensor
    }

    pub fn next_sample_time(&self) -> DateTime<Utc> {
        self.next_sample_time
    }

    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    pub fn context(&self) -> &[f32] {
        &self.samples[..CONTEXT_LENGTH]
    }

    pub fn scored_context(&self) -> &[f32] {
        &self.samples[CONTEXT_LENGTH - SCORED_LENGTH..CONTEXT_LENGTH]
    }

    pub fn next_sample(&self) -> f32 {
        self.samples[CONTEXT_LENGTH]
    }

    /// The decision record's reference (SEN-7): the sensor and the time of
    /// the next sample in RFC 3339.
    pub fn reference(&self) -> String {
        format!("{}@{}", self.sensor, self.next_sample_time.to_rfc3339())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    fn time() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 11, 4, 10, 0, 0).unwrap()
    }

    /// SEN-5
    #[test]
    fn only_full_finite_windows_are_accepted() {
        assert_eq!(
            SensorWindow::new("TIC-101", time(), vec![1.0; 512]),
            Err(WindowError::WrongLength(512))
        );
        assert_eq!(
            SensorWindow::new("TIC-101", time(), vec![1.0; 514]),
            Err(WindowError::WrongLength(514))
        );
        let mut with_nan = vec![1.0; WINDOW_LENGTH];
        with_nan[7] = f32::NAN;
        let refused = SensorWindow::new("TIC-101", time(), with_nan).unwrap_err();
        assert!(
            matches!(refused, WindowError::NotFinite { position: 7, value } if value.is_nan()),
            "{refused:?}"
        );
        let mut with_infinity = vec![1.0; WINDOW_LENGTH];
        with_infinity[512] = f32::INFINITY;
        assert_eq!(
            SensorWindow::new("TIC-101", time(), with_infinity),
            Err(WindowError::NotFinite {
                position: 512,
                value: f32::INFINITY
            })
        );

        let mut samples: Vec<f32> = (0..WINDOW_LENGTH).map(|index| index as f32).collect();
        samples[512] = 99.0;
        let window = SensorWindow::new("TIC-101", time(), samples).unwrap();
        assert_eq!(window.context().len(), CONTEXT_LENGTH);
        assert_eq!(window.scored_context().len(), SCORED_LENGTH);
        assert_eq!(window.scored_context()[0], 448.0);
        assert_eq!(window.next_sample(), 99.0);
        assert_eq!(window.reference(), "TIC-101@2026-11-04T10:00:00+00:00");
    }
}
