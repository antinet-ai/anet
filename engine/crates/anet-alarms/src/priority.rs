//! The site's mapping from OPC UA severity (1 to 1000) to ISA-18.2
//! priority (ALM-6). OPC UA Part 9 gives no normative mapping, so the site
//! states where each band starts.

use crate::errors::PriorityError;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Priority {
    Low,
    Medium,
    High,
    Highest,
}

/// The lowest severity of each band, rising; `highest` is optional because
/// many sites run three priorities.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PriorityBands {
    low: u16,
    medium: u16,
    high: u16,
    highest: Option<u16>,
}

impl PriorityBands {
    pub fn new(
        low: u16,
        medium: u16,
        high: u16,
        highest: Option<u16>,
    ) -> Result<Self, PriorityError> {
        let mut bands = vec![low, medium, high];
        bands.extend(highest);
        let rising = bands.windows(2).all(|pair| pair[0] < pair[1]);
        if low == 0 || !rising || bands.iter().any(|band| *band > 1000) {
            return Err(PriorityError::BandsNotRising(bands));
        }
        Ok(Self {
            low,
            medium,
            high,
            highest,
        })
    }

    pub fn priority_for(&self, severity: u16) -> Result<Priority, PriorityError> {
        if severity < self.low {
            return Err(PriorityError::BelowLowestBand {
                severity,
                lowest: self.low,
            });
        }
        if self.highest.is_some_and(|highest| severity >= highest) {
            return Ok(Priority::Highest);
        }
        if severity >= self.high {
            return Ok(Priority::High);
        }
        if severity >= self.medium {
            return Ok(Priority::Medium);
        }
        Ok(Priority::Low)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ALM-6
    #[test]
    fn severities_map_to_one_priority_each() {
        let three = PriorityBands::new(401, 601, 801, None).unwrap();
        assert_eq!(three.priority_for(401).unwrap(), Priority::Low);
        assert_eq!(three.priority_for(600).unwrap(), Priority::Low);
        assert_eq!(three.priority_for(601).unwrap(), Priority::Medium);
        assert_eq!(three.priority_for(800).unwrap(), Priority::Medium);
        assert_eq!(three.priority_for(801).unwrap(), Priority::High);
        assert_eq!(three.priority_for(1000).unwrap(), Priority::High);
        assert_eq!(
            three.priority_for(400),
            Err(PriorityError::BelowLowestBand {
                severity: 400,
                lowest: 401
            })
        );

        let four = PriorityBands::new(401, 601, 801, Some(951)).unwrap();
        assert_eq!(four.priority_for(950).unwrap(), Priority::High);
        assert_eq!(four.priority_for(951).unwrap(), Priority::Highest);
    }

    /// ALM-6: bands that do not rise are refused.
    #[test]
    fn bands_must_rise() {
        assert!(matches!(
            PriorityBands::new(401, 401, 801, None),
            Err(PriorityError::BandsNotRising(_))
        ));
        assert!(matches!(
            PriorityBands::new(401, 801, 601, None),
            Err(PriorityError::BandsNotRising(_))
        ));
        assert!(matches!(
            PriorityBands::new(401, 601, 801, Some(700)),
            Err(PriorityError::BandsNotRising(_))
        ));
        assert!(matches!(
            PriorityBands::new(0, 601, 801, None),
            Err(PriorityError::BandsNotRising(_))
        ));
        assert!(matches!(
            PriorityBands::new(401, 601, 1001, None),
            Err(PriorityError::BandsNotRising(_))
        ));
    }
}
