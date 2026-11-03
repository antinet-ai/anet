//! The site's mapping from the combined ratio to an urgency (SEN-8).

use crate::errors::BandsError;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Urgency {
    None,
    Low,
    Medium,
    High,
}

impl Urgency {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

impl fmt::Display for Urgency {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The lowest combined ratio of the medium and the high band; an abnormal
/// pattern below the medium band is of low urgency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UrgencyBands {
    medium: f64,
    high: f64,
}

impl UrgencyBands {
    pub fn new(medium: f64, high: f64) -> Result<Self, BandsError> {
        let rising = medium.is_finite() && high.is_finite() && 1.0 < medium && medium < high;
        if !rising {
            return Err(BandsError::NotRising { medium, high });
        }
        Ok(Self { medium, high })
    }

    pub fn medium(&self) -> f64 {
        self.medium
    }

    pub fn high(&self) -> f64 {
        self.high
    }

    /// `None` at or below a ratio of one, where the pattern is not abnormal.
    pub fn urgency_for(&self, combined_ratio: f64) -> Urgency {
        if combined_ratio <= 1.0 {
            Urgency::None
        } else if combined_ratio < self.medium {
            Urgency::Low
        } else if combined_ratio < self.high {
            Urgency::Medium
        } else {
            Urgency::High
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SEN-8
    #[test]
    fn bands_must_rise_above_one() {
        for (medium, high) in [
            (1.5, 1.5),
            (3.0, 2.0),
            (0.5, 2.0),
            (1.0, 2.0),
            (f64::NAN, 2.0),
        ] {
            assert!(
                matches!(
                    UrgencyBands::new(medium, high),
                    Err(BandsError::NotRising { medium: m, high: h })
                        if (m == medium || (m.is_nan() && medium.is_nan())) && h == high
                ),
                "({medium}, {high}) was accepted"
            );
        }
    }

    /// SEN-8
    #[test]
    fn ratios_map_to_one_urgency_each() {
        let bands = UrgencyBands::new(2.0, 5.0).unwrap();
        assert_eq!(bands.urgency_for(0.5), Urgency::None);
        assert_eq!(bands.urgency_for(1.0), Urgency::None);
        assert_eq!(bands.urgency_for(1.5), Urgency::Low);
        assert_eq!(bands.urgency_for(2.0), Urgency::Medium);
        assert_eq!(bands.urgency_for(4.9), Urgency::Medium);
        assert_eq!(bands.urgency_for(5.0), Urgency::High);
        assert_eq!(bands.urgency_for(50.0), Urgency::High);
        assert_eq!(Urgency::Medium.to_string(), "medium");
    }
}
