//! The limits the figures are held to, fixed in specs/0173 before anything
//! was measured.

use super::divergence::{Compared, DepthFigure, DivergenceFigure};
use crate::CoverageError;
use crate::speed::site_error;
use serde::{Deserialize, Serialize};
use std::fmt;

/// The stretch of depth the shallow figure is taken over, and the one that
/// is held against it.
const SHALLOW_UNTIL: u32 = 2_048;
const DEEP_FROM: u32 = 8_192;
pub(super) const DEEP_UNTIL: u32 = 32_768;
const DEFAULT_DIVERGENCE: f64 = 0.004;
const CHOICE_DIVERGENCE: f64 = 0.02;
const DEFAULT_SAME_FIRST_TOKEN: f64 = 0.97;
const CHOICE_SAME_FIRST_TOKEN: f64 = 0.93;
/// Below this the divergence of deep text is not held against its growth.
const DEEP_DIVERGENCE_THAT_COUNTS: f64 = 0.002;
const DEEP_GROWTH: f64 = 2.0;

/// One figure of the eight-bit cache with what it may be for the default
/// (KVC-14) and for the setting to stay (KVC-15).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct LimitCheck {
    pub(super) name: String,
    pub(super) figure: f64,
    pub(super) default_limit: f64,
    pub(super) default_holds: bool,
    /// `None` where the spec only asks for the figure to be recorded.
    pub(super) choice_limit: Option<f64>,
    pub(super) choice_holds: bool,
}

impl fmt::Display for LimitCheck {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let holds = |holds: bool| if holds { "holds" } else { "FAILS" };
        write!(
            formatter,
            "{}: {:.5}, default limit {} {}",
            self.name,
            self.figure,
            self.default_limit,
            holds(self.default_holds)
        )?;
        match self.choice_limit {
            Some(limit) => write!(
                formatter,
                ", choice limit {limit} {}",
                holds(self.choice_holds)
            ),
            None => Ok(()),
        }
    }
}

/// Whether every text was read as deep as the limits ask. The last stretch
/// of a shorter text is named after its whole length.
pub(super) fn reach_full_depth(figures: &[DivergenceFigure]) -> bool {
    figures
        .iter()
        .all(|figure| figure.overall.to_tokens >= DEEP_UNTIL)
}

pub(super) fn of_divergence(
    figures: &[DivergenceFigure],
) -> Result<Vec<LimitCheck>, CoverageError> {
    let of = |compared: Compared| {
        figures
            .iter()
            .find(|figure| figure.compared == compared)
            .ok_or_else(|| site_error("limits", format!("{compared:?} was not measured")))
    };
    let floor = of(Compared::FullInSmallSteps)?;
    let eight_bit = of(Compared::EightBit)?;
    let above =
        |figure: &DepthFigure, floor: &DepthFigure| figure.mean_divergence - floor.mean_divergence;
    let divergence = above(&eight_bit.overall, &floor.overall);
    let same_first = eight_bit.overall.same_first_token;
    let mut checks = vec![
        LimitCheck {
            name: "mean divergence above the noise floor".to_string(),
            figure: divergence,
            default_limit: DEFAULT_DIVERGENCE,
            default_holds: divergence <= DEFAULT_DIVERGENCE,
            choice_limit: Some(CHOICE_DIVERGENCE),
            choice_holds: divergence <= CHOICE_DIVERGENCE,
        },
        LimitCheck {
            name: "same most likely token".to_string(),
            figure: same_first,
            default_limit: DEFAULT_SAME_FIRST_TOKEN,
            default_holds: same_first >= DEFAULT_SAME_FIRST_TOKEN,
            choice_limit: Some(CHOICE_SAME_FIRST_TOKEN),
            choice_holds: same_first >= CHOICE_SAME_FIRST_TOKEN,
        },
    ];
    let stretch = |figure: &DivergenceFigure, from: u32, until: u32| {
        figure
            .depths
            .iter()
            .find(|depth| depth.from_tokens == from && depth.to_tokens == until)
            .copied()
    };
    let both = |from, until| {
        let of_eight_bit = stretch(eight_bit, from, until)?;
        let of_floor = stretch(floor, from, until)?;
        Some(above(&of_eight_bit, &of_floor))
    };
    if let (Some(shallow), Some(deep)) = (both(0, SHALLOW_UNTIL), both(DEEP_FROM, DEEP_UNTIL)) {
        let limit = (DEEP_GROWTH * shallow).max(DEEP_DIVERGENCE_THAT_COUNTS);
        checks.push(LimitCheck {
            name: "divergence above the floor from 8K to 32K tokens".to_string(),
            figure: deep,
            default_limit: limit,
            default_holds: deep <= limit,
            choice_limit: None,
            choice_holds: true,
        });
    }
    Ok(checks)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn figure(compared: Compared, by_depth: [f64; 3], same_first_token: f64) -> DivergenceFigure {
        let depth = |from_tokens, to_tokens, mean_divergence| DepthFigure {
            from_tokens,
            to_tokens,
            positions: 1,
            mean_divergence,
            same_first_token,
        };
        DivergenceFigure {
            compared,
            micro_batch_tokens: None,
            overall: depth(0, 32_768, by_depth.iter().sum::<f64>() / 3.0),
            depths: vec![
                depth(0, 2_048, by_depth[0]),
                depth(2_048, 8_192, by_depth[1]),
                depth(8_192, 32_768, by_depth[2]),
            ],
            texts: Vec::new(),
        }
    }

    fn outcome(eight_bit: [f64; 3], same_first: f64) -> Vec<(bool, bool)> {
        of_divergence(&[
            figure(Compared::FullInSmallSteps, [0.001; 3], 0.99),
            figure(Compared::EightBit, eight_bit, same_first),
        ])
        .unwrap()
        .iter()
        .map(|check| (check.default_holds, check.choice_holds))
        .collect()
    }

    #[test]
    fn the_limits_are_those_of_the_spec() {
        assert_eq!(outcome([0.003; 3], 0.98), [(true, true); 3]);
        assert_eq!(
            outcome([0.006; 3], 0.96),
            [(false, true), (false, true), (true, true)]
        );
        assert_eq!(
            outcome([0.03; 3], 0.92),
            [(false, false), (false, false), (true, true)]
        );
        // Deep text diverges three times as much, once it counts at all.
        assert_eq!(outcome([0.002, 0.002, 0.004], 0.98)[2], (false, true));
        assert_eq!(outcome([0.0012, 0.0012, 0.0028], 0.98)[2], (true, true));
        assert!(of_divergence(&[]).is_err());
    }
}
