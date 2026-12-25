//! How often drafts are accepted, and whether drafting has paid
//! (specs/0174, DRM-13 and DRM-14).

use std::collections::VecDeque;

/// The share taken to be accepted at a position nothing is known of.
const ASSUMED_SHARE: f64 = 0.8;
/// How many tests the share known from elsewhere weighs beside an answer's
/// own.
const WEIGHT_OF_WHAT_WAS_KNOWN: f64 = 4.0;
/// By how much each later draft lessens the weight of an earlier one.
const FADING: f64 = 1.0 - 1.0 / 32.0;

#[derive(Debug, Clone, Copy, Default)]
struct Tests {
    made: f64,
    passed: f64,
}

/// How often the drafted token at each position was accepted once all
/// before it were.
#[derive(Debug, Clone, Default)]
pub(crate) struct Shares {
    by_position: Vec<Tests>,
}

impl Shares {
    pub(crate) fn record(&mut self, proposed: u32, accepted: u32) {
        // The first refusal ends the testing.
        let tested = proposed.min(accepted + 1) as usize;
        if self.by_position.len() < tested {
            self.by_position.resize(tested, Tests::default());
        }
        for (position, tests) in self.by_position[..tested].iter_mut().enumerate() {
            tests.made = tests.made * FADING + 1.0;
            tests.passed = tests.passed * FADING + f64::from(position < accepted as usize);
        }
    }

    fn at(&self, position: usize, known_from_elsewhere: f64) -> f64 {
        let tests = self.by_position.get(position).copied().unwrap_or_default();
        (tests.passed + WEIGHT_OF_WHAT_WAS_KNOWN * known_from_elsewhere)
            / (tests.made + WEIGHT_OF_WHAT_WAS_KNOWN)
    }
}

/// The tokens expected to be accepted from drafts of 0, 1, 2 and up to
/// `most` tokens. An answer goes by its own drafts, by those of its caller
/// where it has few, and at a position without any by the one before it.
pub(crate) fn expected_accepted(answer: &Shares, caller: Option<&Shares>, most: u32) -> Vec<f64> {
    let mut expected = vec![0.0];
    let mut all_accepted = 1.0;
    let mut sum = 0.0;
    let mut caller_share = ASSUMED_SHARE;
    for position in 0..most as usize {
        if let Some(caller) = caller {
            caller_share = caller.at(position, caller_share);
        }
        all_accepted *= answer.at(position, caller_share);
        sum += all_accepted;
        expected.push(sum);
    }
    expected
}

/// What one answer's turn with a draft took, and what plain steps take for
/// the tokens it gave.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TurnCost {
    pub(crate) seconds: f64,
    pub(crate) plain_seconds: f64,
}

/// Whether a source pays, over its last turns.
#[derive(Debug, Clone, Default)]
pub(crate) struct Verdict {
    turns: VecDeque<TurnCost>,
    in_use: Option<bool>,
}

impl Verdict {
    const TURNS_KEPT: usize = 64;
    const FEWEST_TURNS: usize = 16;
    /// The turns after which an older one counts half.
    const HALF_LIFE: f64 = 16.0;
    const STOPPED_ABOVE: f64 = 1.0;
    const USED_AGAIN_AT: f64 = 0.95;

    /// The state its own turns have led to, or `None` with too few.
    pub(crate) fn in_use(&self) -> Option<bool> {
        self.in_use
    }

    /// Adds a turn. `state_so_far` is what held before it, which stays
    /// between the two limits.
    pub(crate) fn record(&mut self, turn: TurnCost, state_so_far: bool) {
        if self.turns.len() == Self::TURNS_KEPT {
            self.turns.pop_front();
        }
        self.turns.push_back(turn);
        if self.turns.len() < Self::FEWEST_TURNS {
            return;
        }
        let state_so_far = self.in_use.unwrap_or(state_so_far);
        let share_of_plain = self.share_of_plain();
        self.in_use = Some(if state_so_far {
            share_of_plain <= Self::STOPPED_ABOVE
        } else {
            share_of_plain <= Self::USED_AGAIN_AT
        });
    }

    /// The time of its last turns as a share of plain steps for the same
    /// tokens, or `None` with too few.
    pub(crate) fn measured_share_of_plain(&self) -> Option<f64> {
        self.in_use.map(|_| self.share_of_plain())
    }

    fn share_of_plain(&self) -> f64 {
        let fading = 0.5f64.powf(1.0 / Self::HALF_LIFE);
        let mut weight = 1.0;
        let mut seconds = 0.0;
        let mut plain_seconds = 0.0;
        for turn in self.turns.iter().rev() {
            seconds += weight * turn.seconds;
            plain_seconds += weight * turn.plain_seconds;
            weight *= fading;
        }
        seconds / plain_seconds
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(share_of_plain: f64) -> TurnCost {
        TurnCost {
            seconds: share_of_plain,
            plain_seconds: 1.0,
        }
    }

    #[test]
    fn each_position_has_a_share_of_its_own() {
        let mut shares = Shares::default();
        for _ in 0..200 {
            shares.record(3, 1);
        }
        let expected = expected_accepted(&shares, None, 3);
        assert!((expected[1] - 1.0).abs() < 0.03, "{expected:?}");
        assert!(expected[3] - expected[1] < 0.2, "{expected:?}");
    }

    #[test]
    fn a_new_answer_goes_by_its_caller_and_then_by_itself() {
        let mut caller = Shares::default();
        for _ in 0..100 {
            caller.record(1, 0);
        }
        let mut answer = Shares::default();
        assert!(expected_accepted(&answer, Some(&caller), 1)[1] < 0.15);
        for _ in 0..40 {
            answer.record(1, 1);
        }
        assert!(expected_accepted(&answer, Some(&caller), 1)[1] > 0.8);
    }

    #[test]
    fn a_verdict_needs_sixteen_turns() {
        let mut verdict = Verdict::default();
        for _ in 0..15 {
            verdict.record(turn(3.0), true);
            assert_eq!(verdict.in_use(), None);
        }
        verdict.record(turn(3.0), true);
        assert_eq!(verdict.in_use(), Some(false));
    }

    #[test]
    fn between_the_limits_the_state_stays() {
        for state in [true, false] {
            let mut verdict = Verdict::default();
            for _ in 0..40 {
                verdict.record(turn(0.97), state);
            }
            assert_eq!(verdict.in_use(), Some(state));
        }
    }

    #[test]
    fn one_refused_draft_stops_nothing_and_a_changed_text_does() {
        let mut verdict = Verdict::default();
        for _ in 0..40 {
            verdict.record(turn(0.7), true);
        }
        verdict.record(turn(2.0), true);
        assert_eq!(verdict.in_use(), Some(true));
        for _ in 0..40 {
            verdict.record(turn(1.4), true);
        }
        assert_eq!(verdict.in_use(), Some(false));
        for _ in 0..40 {
            verdict.record(turn(0.7), true);
        }
        assert_eq!(verdict.in_use(), Some(true));
    }
}
