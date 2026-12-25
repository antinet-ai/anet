//! How long the target's steps and the drafter's passes take (specs/0174,
//! DRM-13), and what one of another size is expected to take.

use std::collections::BTreeMap;

/// The share of a step's time that grows with its tokens, taken to hold
/// until steps of two sizes have been timed. Too high a share would keep a
/// good source from ever being timed; too low a one is put right by the
/// first draft. A CPU showed 0.1 to 0.15 (specs/0174, step 0).
const ASSUMED_SHARE_OF_THE_TOKENS: f64 = 0.3;

/// The last few values measured. The median of three leaves out a single
/// step the machine held up, and still follows a context that grows.
#[derive(Debug, Clone, Default)]
struct Recent {
    values: Vec<f64>,
    /// The steps that had run at the last of these.
    measured_at: u64,
}

impl Recent {
    const KEPT: usize = 3;
    /// After this many steps, with drafts or without, the values are out of
    /// date.
    const OUT_OF_DATE_AFTER: u64 = 1_024;

    fn is_out_of_date(&self, now: u64) -> bool {
        now.saturating_sub(self.measured_at) > Self::OUT_OF_DATE_AFTER
    }

    /// The median where it can be relied on. One value alone may be that of
    /// a step the machine held up, and a size that looks slow is not chosen
    /// again, so nothing would ever put it right.
    fn reliable_median(&self, now: u64) -> Option<f64> {
        if self.values.len() < 2 || self.is_out_of_date(now) {
            return None;
        }
        self.median()
    }

    /// The median where it can be relied on, and otherwise what was measured
    /// but no more than `assumed`.
    fn relied_on_or_at_most(&self, now: u64, assumed: f64) -> f64 {
        self.reliable_median(now)
            .unwrap_or_else(|| self.median().map_or(assumed, |median| median.min(assumed)))
    }

    fn add_at(&mut self, now: u64, value: f64) {
        if self.is_out_of_date(now) {
            self.values.clear();
        }
        self.measured_at = now;
        self.add(value);
    }

    fn add(&mut self, value: f64) {
        if self.values.len() == Self::KEPT {
            self.values.remove(0);
        }
        self.values.push(value);
    }

    /// The middle value, the lower of two.
    fn median(&self) -> Option<f64> {
        let mut sorted = self.values.clone();
        sorted.sort_by(f64::total_cmp);
        sorted.get(sorted.len().saturating_sub(1) / 2).copied()
    }
}

/// `seconds` for `measured` units as they are expected for `wanted` units.
fn scaled(seconds: f64, measured: u32, wanted: u32) -> f64 {
    let ratio = f64::from(wanted) / f64::from(measured);
    seconds * (1.0 - ASSUMED_SHARE_OF_THE_TOKENS + ASSUMED_SHARE_OF_THE_TOKENS * ratio)
}

/// The medians that can be relied on. Where there is none, all of them, each
/// no more than `assumed` for its size.
fn medians(
    by_size: &BTreeMap<u32, Recent>,
    now: u64,
    assumed: impl Fn(u32) -> f64,
) -> BTreeMap<u32, f64> {
    let reliable: BTreeMap<u32, f64> = by_size
        .iter()
        .filter_map(|(size, recent)| Some((*size, recent.reliable_median(now)?)))
        .collect();
    if !reliable.is_empty() {
        return reliable;
    }
    by_size
        .iter()
        .filter_map(|(size, recent)| Some((*size, recent.median()?.min(assumed(*size)))))
        .collect()
}

fn assumed_multiple(tokens_each: f64) -> f64 {
    1.0 + ASSUMED_SHARE_OF_THE_TOKENS * (tokens_each - 1.0)
}

fn nearest<V>(map: &BTreeMap<u32, V>, wanted: u32) -> Option<(u32, &V)> {
    map.iter()
        .min_by_key(|(key, _)| key.abs_diff(wanted))
        .map(|(key, value)| (*key, value))
}

/// The time of the target's steps of answers alone. A step with drafts is
/// kept as a multiple of the plain step of as many answers, so one plain
/// step brings them all up to date when the context has grown.
#[derive(Debug, Clone, Default)]
pub(crate) struct StepTimes {
    plain: BTreeMap<u32, Recent>,
    /// By the answers of the step, then by its tokens.
    multiples: BTreeMap<u32, BTreeMap<u32, Recent>>,
    steps_run: u64,
}

impl StepTimes {
    pub(crate) fn is_empty(&self) -> bool {
        self.plain.is_empty()
    }

    /// Counts a step of answers, whatever it computed.
    pub(crate) fn note_step(&mut self) {
        self.steps_run += 1;
    }

    pub(crate) fn has_plain(&self, answers: u32) -> bool {
        self.plain.contains_key(&answers)
    }

    /// Records a step of `answers` answers that computed `tokens` tokens.
    pub(crate) fn record(&mut self, answers: u32, tokens: u32, seconds: f64) {
        if answers == 0 || tokens < answers || seconds <= 0.0 {
            return;
        }
        if tokens == answers {
            self.plain.entry(answers).or_default().add(seconds);
            return;
        }
        if let Some(plain) = self.plain(answers) {
            self.multiples
                .entry(answers)
                .or_default()
                .entry(tokens)
                .or_default()
                .add_at(self.steps_run, seconds / plain);
        }
    }

    /// The seconds of a step without drafts, or `None` before any was
    /// timed.
    pub(crate) fn plain(&self, answers: u32) -> Option<f64> {
        let (measured, recent) = nearest(&self.plain, answers)?;
        Some(scaled(recent.median()?, measured, answers))
    }

    /// The seconds of a step of `answers` answers and `tokens` tokens.
    pub(crate) fn step(&self, answers: u32, tokens: u32) -> Option<f64> {
        let plain = self.plain(answers)?;
        if tokens <= answers {
            return Some(plain);
        }
        let tokens_each = f64::from(tokens) / f64::from(answers);
        Some(plain * self.multiple(answers, tokens_each))
    }

    /// The seconds such a step usually takes, where that size was timed often
    /// enough.
    pub(crate) fn usual(&self, answers: u32, tokens: u32) -> Option<f64> {
        let plain = self.plain(answers)?;
        if tokens <= answers {
            return Some(plain);
        }
        let recent = self.multiples.get(&answers)?.get(&tokens)?;
        Some(plain * recent.reliable_median(self.steps_run)?)
    }

    fn multiple(&self, answers: u32, tokens_each: f64) -> f64 {
        let mut below = (1.0, 1.0);
        let Some((measured_answers, by_tokens)) = nearest(&self.multiples, answers) else {
            return assumed_multiple(tokens_each);
        };
        let tokens_each_of = |tokens: u32| f64::from(tokens) / f64::from(measured_answers);
        let multiples = medians(by_tokens, self.steps_run, |tokens| {
            assumed_multiple(tokens_each_of(tokens))
        });
        for (tokens, multiple) in multiples {
            let point = (tokens_each_of(tokens), multiple);
            if point.0 >= tokens_each {
                let way = (tokens_each - below.0) / (point.0 - below.0);
                return below.1 + way * (point.1 - below.1);
            }
            below = point;
        }
        // Longer than any step timed: it goes on as from a plain step to
        // the longest one.
        let slope = ((below.1 - 1.0) / (below.0 - 1.0)).max(0.0);
        below.1 + slope * (tokens_each - below.0)
    }
}

/// What is known of a drafter before its first pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrafterFacts {
    /// Its weight bytes as a share of the target's.
    pub weight_ratio: f64,
    /// Whether one pass drafts all its tokens at once, however many are
    /// wanted.
    pub drafts_whole_blocks: bool,
}

/// The time of the drafter's passes, by the answers it drafts for and the
/// longest draft of the pass.
#[derive(Debug, Clone)]
pub(crate) struct PassTimes {
    facts: DrafterFacts,
    by_answers: BTreeMap<u32, BTreeMap<u32, Recent>>,
    /// The seconds in which a drafter that reads the text itself reads a
    /// token, and in which the target reads one of a prompt.
    reading_a_token: Recent,
    target_reading_a_token: Recent,
    steps_run: u64,
}

impl PassTimes {
    pub(crate) fn new(facts: DrafterFacts) -> Self {
        Self {
            facts,
            by_answers: BTreeMap::new(),
            reading_a_token: Recent::default(),
            target_reading_a_token: Recent::default(),
            steps_run: 0,
        }
    }

    pub(crate) fn record_reading(&mut self, tokens: u32, seconds: f64) {
        if tokens > 0 && seconds > 0.0 {
            self.reading_a_token
                .add_at(self.steps_run, seconds / f64::from(tokens));
        }
    }

    /// Notes how long the target took to read `tokens` tokens of prompts.
    pub(crate) fn record_target_reading(&mut self, tokens: u32, seconds: f64) {
        if tokens > 0 && seconds > 0.0 {
            self.target_reading_a_token
                .add_at(self.steps_run, seconds / f64::from(tokens));
        }
    }

    /// The seconds to read `tokens` tokens. Before any were read the
    /// drafter is taken to be as much faster than the target as its weights
    /// are smaller (DRM-9), and a target not seen reading a prompt to take
    /// a whole `plain_step` for each token. A time that cannot be relied on
    /// counts as no more than that (DRM-58): one that is too long for any
    /// text to be read would never be measured again.
    pub(crate) fn reading(&self, tokens: u32, plain_step: f64) -> f64 {
        let of_the_target = self
            .target_reading_a_token
            .relied_on_or_at_most(self.steps_run, plain_step);
        let assumed = of_the_target * self.facts.weight_ratio;
        let a_token = self
            .reading_a_token
            .relied_on_or_at_most(self.steps_run, assumed);
        a_token * f64::from(tokens)
    }

    pub(crate) fn drafts_whole_blocks(&self) -> bool {
        self.facts.drafts_whole_blocks
    }

    /// Counts a step of answers, with a pass or without.
    pub(crate) fn note_step(&mut self) {
        self.steps_run += 1;
    }

    /// The seconds such a pass usually takes, where that size was timed often
    /// enough.
    pub(crate) fn usual(&self, answers: u32, length: u32) -> Option<f64> {
        self.by_answers
            .get(&answers)?
            .get(&self.length_key(length))?
            .reliable_median(self.steps_run)
    }

    fn length_key(&self, length: u32) -> u32 {
        if self.facts.drafts_whole_blocks {
            1
        } else {
            length
        }
    }

    pub(crate) fn record(&mut self, answers: u32, length: u32, seconds: f64) {
        if answers == 0 || length == 0 || seconds <= 0.0 {
            return;
        }
        let length = self.length_key(length);
        self.by_answers
            .entry(answers)
            .or_default()
            .entry(length)
            .or_default()
            .add_at(self.steps_run, seconds);
    }

    /// The seconds of a pass. `plain_step` is the target's own step of as
    /// many answers, which stands in until a pass has been timed.
    pub(crate) fn pass(&self, answers: u32, length: u32, plain_step: f64) -> f64 {
        let length = self.length_key(length);
        let assumed_per_token = plain_step * self.facts.weight_ratio;
        let measured = nearest(&self.by_answers, answers).and_then(|(measured, by_length)| {
            let seconds = medians(by_length, self.steps_run, |length| {
                assumed_per_token * f64::from(length)
            });
            let (measured_length, seconds) = nearest(&seconds, length)?;
            let per_token = seconds / f64::from(measured_length);
            Some(scaled(per_token, measured, answers) * f64::from(length))
        });
        measured.unwrap_or(assumed_per_token * f64::from(length))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(left: Option<f64>, right: f64) {
        let left = left.expect("a time");
        assert!((left - right).abs() < 1e-9, "{left} is not {right}");
    }

    #[test]
    fn nothing_is_expected_before_a_plain_step() {
        let mut times = StepTimes::default();
        times.record(1, 3, 0.2);
        assert!(times.is_empty());
        assert_eq!(times.step(1, 3), None);
    }

    #[test]
    fn a_size_that_was_timed_is_expected_to_take_what_it_took() {
        let mut times = StepTimes::default();
        for (tokens, seconds) in [(1, 0.135), (2, 0.150), (3, 0.176), (4, 0.171), (5, 0.210)] {
            times.record(1, tokens, seconds);
        }
        close(times.step(1, 3), 0.176);
        close(times.step(1, 4), 0.171);
        close(times.step(1, 9), 0.210 + 4.0 * (0.210 - 0.135) / 4.0);
    }

    #[test]
    fn one_plain_step_brings_the_longer_ones_up_to_date() {
        let mut times = StepTimes::default();
        times.record(1, 1, 0.1);
        times.record(1, 3, 0.15);
        for _ in 0..2 {
            times.record(1, 1, 0.2);
        }
        close(times.step(1, 3), 0.3);
    }

    #[test]
    fn one_held_up_step_changes_nothing() {
        let mut times = StepTimes::default();
        for seconds in [0.1, 3.0, 0.1] {
            times.record(1, 1, seconds);
        }
        close(times.plain(1), 0.1);
    }

    #[test]
    fn one_slow_step_of_a_size_is_not_relied_on() {
        let mut times = StepTimes::default();
        times.record(1, 1, 0.1);
        times.record(1, 5, 0.9);
        close(times.step(1, 5), 0.22);
        assert_eq!(times.usual(1, 5), None);
        times.record(1, 5, 0.9);
        close(times.step(1, 5), 0.9);
    }

    #[test]
    fn a_size_not_timed_for_long_is_timed_anew() {
        let mut times = StepTimes::default();
        times.record(1, 1, 0.1);
        for _ in 0..3 {
            times.record(1, 5, 0.9);
        }
        for _ in 0..=Recent::OUT_OF_DATE_AFTER {
            times.note_step();
            times.record(1, 2, 0.11);
        }
        close(times.step(1, 5), 0.14);
        times.record(1, 5, 0.15);
        times.record(1, 5, 0.15);
        close(times.step(1, 5), 0.15);
    }

    #[test]
    fn more_answers_are_estimated_from_the_nearest_number_timed() {
        let mut times = StepTimes::default();
        times.record(1, 1, 0.1);
        times.record(1, 2, 0.12);
        close(times.plain(2), 0.13);
        close(times.step(2, 4), 0.13 * 1.2);
        times.record(2, 2, 0.11);
        close(times.plain(2), 0.11);
    }

    #[test]
    fn a_pass_is_taken_from_the_weights_until_one_was_timed() {
        let facts = DrafterFacts {
            weight_ratio: 0.2,
            drafts_whole_blocks: false,
        };
        let mut one_by_one = PassTimes::new(facts);
        close(Some(one_by_one.pass(1, 3, 0.1)), 0.06);
        one_by_one.record(1, 2, 0.05);
        close(Some(one_by_one.pass(1, 4, 0.1)), 0.08);
        one_by_one.record(1, 2, 0.05);
        close(Some(one_by_one.pass(1, 4, 0.1)), 0.1);

        let mut in_blocks = PassTimes::new(DrafterFacts {
            drafts_whole_blocks: true,
            ..facts
        });
        for _ in 0..2 {
            in_blocks.record(1, 2, 0.05);
        }
        close(Some(in_blocks.pass(1, 4, 0.1)), 0.05);
    }
}
