//! The sensor's noise floor (SEN-6): the site's scale times the population
//! variance of the first differences of a reference series, as the vendor's
//! anomaly pipeline sets its least significant score.

use crate::errors::FloorError;
use crate::window::PATCH_LENGTH;

const MINIMUM_REFERENCE_SAMPLES: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoiseFloor {
    scale: f64,
    difference_variance: f64,
}

impl NoiseFloor {
    pub fn from_reference(samples: &[f32], scale: f64) -> Result<Self, FloorError> {
        if !(scale.is_finite() && scale > 0.0) {
            return Err(FloorError::ScaleNotPositive(scale));
        }
        if samples.len() < MINIMUM_REFERENCE_SAMPLES {
            return Err(FloorError::TooShort(samples.len()));
        }
        if let Some((position, value)) = samples
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(FloorError::NotFinite {
                position,
                value: *value,
            });
        }
        let differences: Vec<f64> = samples
            .windows(2)
            .map(|pair| f64::from(pair[1]) - f64::from(pair[0]))
            .collect();
        let difference_variance = population_variance(&differences);
        if difference_variance == 0.0 {
            return Err(FloorError::ConstantReference);
        }
        Ok(Self {
            scale,
            difference_variance,
        })
    }

    pub fn scale(&self) -> f64 {
        self.scale
    }

    pub fn difference_variance(&self) -> f64 {
        self.difference_variance
    }

    /// The noise floor itself: scale times the difference variance.
    pub fn value(&self) -> f64 {
        self.scale * self.difference_variance
    }

    /// The forecast mode's floor: the noise floor times the square root of
    /// two, as a one-step difference carries two samples' noise.
    pub fn forecast_floor(&self) -> f64 {
        self.value() * std::f64::consts::SQRT_2
    }

    /// A reconstruction mode's floor: the noise floor times one plus the
    /// patch length, as the vendor's `adjust_boundary`.
    pub fn reconstruction_floor(&self) -> f64 {
        self.value() * (1.0 + PATCH_LENGTH as f64)
    }
}

/// Two-pass population variance, as numpy's `std` with its default degrees
/// of freedom squares to.
fn population_variance(values: &[f64]) -> f64 {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    values
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / count
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SEN-6
    #[test]
    fn floors_come_from_sound_references_only() {
        assert_eq!(
            NoiseFloor::from_reference(&[1.0, 2.0], 0.5),
            Err(FloorError::TooShort(2))
        );
        assert_eq!(
            NoiseFloor::from_reference(&[3.0, 3.0, 3.0, 3.0], 0.5),
            Err(FloorError::ConstantReference)
        );
        assert_eq!(
            NoiseFloor::from_reference(&[1.0, 2.0, 3.0, 4.0], 0.5),
            Err(FloorError::ConstantReference)
        );
        assert_eq!(
            NoiseFloor::from_reference(&[1.0, f32::INFINITY, 3.0], 0.5),
            Err(FloorError::NotFinite {
                position: 1,
                value: f32::INFINITY
            })
        );
        assert_eq!(
            NoiseFloor::from_reference(&[1.0, 2.0, 4.0], 0.0),
            Err(FloorError::ScaleNotPositive(0.0))
        );
        assert_eq!(
            NoiseFloor::from_reference(&[1.0, 2.0, 4.0], -1.0),
            Err(FloorError::ScaleNotPositive(-1.0))
        );
        assert!(matches!(
            NoiseFloor::from_reference(&[1.0, 2.0, 4.0], f64::NAN),
            Err(FloorError::ScaleNotPositive(scale)) if scale.is_nan()
        ));

        // Differences 1, 2, 4, 1: mean 2, squared deviations 1, 0, 4, 1,
        // population variance 1.5.
        let floor = NoiseFloor::from_reference(&[0.0, 1.0, 3.0, 7.0, 8.0], 0.5).unwrap();
        assert_eq!(floor.scale(), 0.5);
        assert!((floor.difference_variance() - 1.5).abs() < 1e-12);
        assert!((floor.value() - 0.75).abs() < 1e-12);
        assert!((floor.forecast_floor() - 0.75 * std::f64::consts::SQRT_2).abs() < 1e-12);
        assert!((floor.reconstruction_floor() - 0.75 * 9.0).abs() < 1e-12);
    }
}
