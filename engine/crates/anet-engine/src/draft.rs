//! Draft tokens without a draft model (specs/0063, SPD-1 and SPD-3): where
//! an answer repeats something its own context already holds, the tokens
//! that followed there are proposed as the next tokens, and the model
//! verifies them all in one step. How many are proposed follows what
//! verification has cost and paid so far.

/// The fewest trailing tokens that must be found earlier in the context
/// before what followed them is proposed.
const SHORTEST_MATCH: usize = 3;
/// Matches longer than this are not told apart.
const LONGEST_MATCH: usize = 16;

/// The tokens that followed the longest earlier occurrence of the end of
/// `context`, at most `most_tokens` of them; among equally long
/// occurrences, the most recent. Empty when the last `SHORTEST_MATCH`
/// tokens occur nowhere earlier.
pub fn propose_draft<T: PartialEq + Copy>(context: &[T], most_tokens: usize) -> Vec<T> {
    if most_tokens == 0 || context.len() <= SHORTEST_MATCH {
        return Vec::new();
    }
    let last = context.len() - 1;
    let mut best_match = 0usize;
    let mut best_end = 0usize;
    // `end` is the index of an earlier token that equals the last one.
    for end in (SHORTEST_MATCH - 1..last).rev() {
        if context[end] != context[last] {
            continue;
        }
        let mut matched = 1;
        while matched < LONGEST_MATCH
            && matched <= end
            && context[end - matched] == context[last - matched]
        {
            matched += 1;
        }
        // Scanning from the most recent backwards, only a strictly longer
        // match replaces the one found so far.
        if matched > best_match {
            best_match = matched;
            best_end = end;
            if matched == LONGEST_MATCH {
                break;
            }
        }
    }
    if best_match < SHORTEST_MATCH {
        return Vec::new();
    }
    let first_following = best_end + 1;
    let following = &context[first_following..last + 1];
    following.iter().take(most_tokens).copied().collect()
}

const STEPS_KEPT: usize = 64;
const STEPS_BEFORE_FITTING: usize = 8;
/// What a step is assumed to cost per extra token, as a share of a
/// one-token step, until the model's own steps have been timed.
const ASSUMED_COST_OF_AN_EXTRA_TOKEN: f64 = 0.6;
/// How fast the acceptance rate follows new verifications.
const ACCEPTANCE_WEIGHT_OF_A_NEW_RESULT: f64 = 0.1;
/// While drafting is off, one verification in this many is still tried,
/// so a change in what the model writes is noticed.
const PROBE_EVERY: u32 = 32;
const PROBE_TOKENS: u32 = 2;
/// The gain a draft length must promise over no draft before it is used.
const LEAST_GAIN: f64 = 1.05;

/// Chooses how many tokens to draft from the measured acceptance of
/// drafts and the measured cost of longer steps (SPD-3).
#[derive(Debug, Clone)]
pub struct DraftTuner {
    /// The share of drafted positions the model agreed with, weighted
    /// towards recent verifications. `None` until the first.
    acceptance: Option<f64>,
    timed_steps: Vec<(f64, f64)>,
    chances_since_a_probe: u32,
}

impl Default for DraftTuner {
    fn default() -> Self {
        Self::new()
    }
}

impl DraftTuner {
    pub fn new() -> Self {
        Self {
            acceptance: None,
            timed_steps: Vec::new(),
            chances_since_a_probe: 0,
        }
    }

    /// Records a step that decoded `tokens` tokens in `seconds`.
    pub fn record_step(&mut self, tokens: u32, seconds: f64) {
        if tokens == 0 || seconds <= 0.0 {
            return;
        }
        if self.timed_steps.len() == STEPS_KEPT {
            self.timed_steps.remove(0);
        }
        self.timed_steps.push((f64::from(tokens), seconds));
    }

    /// Records a verification: of `drafted` tokens the model agreed with
    /// the first `accepted`.
    pub fn record_verification(&mut self, drafted: u32, accepted: u32) {
        if drafted == 0 {
            return;
        }
        // A draft is tested position by position until the first
        // disagreement, so that many positions were judged.
        let judged = (accepted + 1).min(drafted);
        let share = f64::from(accepted) / f64::from(judged);
        self.acceptance = Some(match self.acceptance {
            None => share,
            Some(so_far) => so_far + ACCEPTANCE_WEIGHT_OF_A_NEW_RESULT * (share - so_far),
        });
    }

    /// How many tokens to draft now, at most `most_tokens`. Zero while
    /// drafting does not pay, but for a short probe now and then.
    pub fn draft_length(&mut self, most_tokens: u32) -> u32 {
        if most_tokens == 0 {
            return 0;
        }
        let Some(acceptance) = self.acceptance else {
            return PROBE_TOKENS.min(most_tokens);
        };
        let mut best_length = 0;
        let mut best_speed = LEAST_GAIN / self.step_cost(1);
        for length in 1..=most_tokens {
            let speed = expected_tokens(acceptance, length) / self.step_cost(1 + length);
            if speed > best_speed {
                best_speed = speed;
                best_length = length;
            }
        }
        if best_length > 0 {
            self.chances_since_a_probe = 0;
            return best_length;
        }
        self.chances_since_a_probe += 1;
        if self.chances_since_a_probe >= PROBE_EVERY {
            self.chances_since_a_probe = 0;
            return PROBE_TOKENS.min(most_tokens);
        }
        0
    }

    /// The seconds a step of `tokens` tokens takes, in units of a
    /// one-token step where nothing has been timed yet.
    fn step_cost(&self, tokens: u32) -> f64 {
        let tokens = f64::from(tokens);
        let assumed = 1.0 + ASSUMED_COST_OF_AN_EXTRA_TOKEN * (tokens - 1.0);
        if self.timed_steps.len() < STEPS_BEFORE_FITTING {
            return assumed;
        }
        let count = self.timed_steps.len() as f64;
        let mean_tokens = self.timed_steps.iter().map(|(n, _)| n).sum::<f64>() / count;
        let mean_seconds = self.timed_steps.iter().map(|(_, s)| s).sum::<f64>() / count;
        let spread = self
            .timed_steps
            .iter()
            .map(|(n, _)| (n - mean_tokens).powi(2))
            .sum::<f64>();
        if spread == 0.0 {
            // Every timed step had the same size, so the timings say what
            // such a step costs and nothing about a longer one.
            return mean_seconds * assumed
                / (1.0 + ASSUMED_COST_OF_AN_EXTRA_TOKEN * (mean_tokens - 1.0));
        }
        let slope = self
            .timed_steps
            .iter()
            .map(|(n, s)| (n - mean_tokens) * (s - mean_seconds))
            .sum::<f64>()
            / spread;
        let fitted = mean_seconds + slope * (tokens - mean_tokens);
        if fitted > 0.0 {
            fitted
        } else {
            mean_seconds * tokens / mean_tokens
        }
    }
}

/// The tokens a step yields on average when `length` tokens are drafted
/// and each is accepted with probability `acceptance` given the ones
/// before it were: the one decoded anyway, plus the accepted drafts.
fn expected_tokens(acceptance: f64, length: u32) -> f64 {
    let mut expected = 1.0;
    let mut all_before_accepted = 1.0;
    for _ in 0..length {
        all_before_accepted *= acceptance;
        expected += all_before_accepted;
    }
    expected
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_followed_the_longest_earlier_occurrence_is_proposed() {
        let context: Vec<char> = "the pump P-12 was inspected. Repeat: the pump"
            .chars()
            .collect();
        let draft: String = propose_draft(&context, 6).into_iter().collect();
        assert_eq!(draft, " P-12 ");
    }

    #[test]
    fn the_most_recent_of_equally_long_occurrences_wins() {
        let context = [1, 2, 3, 10, 0, 1, 2, 3, 20, 0, 1, 2, 3];
        assert_eq!(propose_draft(&context, 2), vec![20, 0]);
    }

    #[test]
    fn a_longer_occurrence_wins_over_a_more_recent_shorter_one() {
        let context = [9, 1, 2, 3, 10, 0, 7, 1, 2, 3, 20, 0, 9, 1, 2, 3];
        assert_eq!(propose_draft(&context, 1), vec![10]);
    }

    #[test]
    fn nothing_is_proposed_without_an_earlier_occurrence_of_three_tokens() {
        assert!(propose_draft(&[1, 2, 3, 4, 5, 6], 4).is_empty());
        assert!(propose_draft(&[1, 2, 9, 1, 2], 4).is_empty());
        assert!(propose_draft(&[1, 2, 3], 4).is_empty());
        assert!(propose_draft(&[1, 2, 3, 0, 1, 2, 3], 0).is_empty());
    }

    #[test]
    fn a_draft_stops_at_the_end_of_the_context() {
        let context = [1, 2, 3, 4, 1, 2, 3];
        assert_eq!(propose_draft(&context, 8), vec![4, 1, 2, 3]);
    }

    #[test]
    fn drafting_starts_with_a_probe_and_grows_while_drafts_are_accepted() {
        let mut tuner = DraftTuner::new();
        assert_eq!(tuner.draft_length(8), PROBE_TOKENS);
        for _ in 0..20 {
            tuner.record_verification(4, 4);
        }
        assert_eq!(tuner.draft_length(8), 8);
        assert_eq!(tuner.draft_length(3), 3);
        assert_eq!(tuner.draft_length(0), 0);
    }

    #[test]
    fn drafting_falls_to_zero_where_drafts_are_refused_and_probes_now_and_then() {
        let mut tuner = DraftTuner::new();
        for _ in 0..40 {
            tuner.record_verification(4, 0);
        }
        let lengths: Vec<u32> = (0..PROBE_EVERY).map(|_| tuner.draft_length(8)).collect();
        assert!(
            lengths[..lengths.len() - 1]
                .iter()
                .all(|length| *length == 0)
        );
        assert_eq!(lengths[lengths.len() - 1], PROBE_TOKENS);
    }

    #[test]
    fn a_costly_longer_step_keeps_drafts_short_or_off() {
        let mut cheap = DraftTuner::new();
        let mut costly = DraftTuner::new();
        for _ in 0..20 {
            cheap.record_verification(4, 2);
            costly.record_verification(4, 2);
        }
        for tokens in 1u32..=8 {
            for _ in 0..2 {
                cheap.record_step(tokens, 0.010 + 0.001 * f64::from(tokens));
                costly.record_step(tokens, 0.010 * f64::from(tokens));
            }
        }
        assert!(cheap.draft_length(8) >= 2);
        assert_eq!(costly.draft_length(8), 0);
    }
}
