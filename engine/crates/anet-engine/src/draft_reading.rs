//! When a drafter that reads the text itself reads that of an answer
//! (specs/0174, DRM-8, DRM-9, DRM-42 and DRM-51).

use super::{DraftSource, DraftTuner};
use crate::draft_tries::{Burst, TriesCost};
use crate::scheduler_types::RequestId;

/// An answer the drafter cannot draft for until it has read more of its
/// text. The newest token is left for the drafting pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadingChance {
    pub request: RequestId,
    pub unread: u32,
    /// What the answer's token limit leaves it.
    pub tokens_left: u32,
}

/// What a drafter read beside a step.
#[derive(Debug, Clone, Copy)]
pub struct DrafterReading<'step> {
    /// The tokens read for each answer.
    pub parts: &'step [(RequestId, u32)],
    pub seconds: f64,
    pub has_failed: bool,
}

/// Why a drafter reads an answer's text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadingGoal {
    /// It is expected to save more than the reading takes.
    Use,
    /// To try whether it helps now.
    Try,
}

/// What drafting is taken to give until it was measured: 1.10 times the
/// plain speed.
const ASSUMED_SHARE_OF_PLAIN: f64 = 1.0 / 1.1;

impl DraftTuner {
    /// How many tokens the drafter is to read for each of `chances` beside a
    /// step of `answers`, together at most `most_tokens`. What is left of a
    /// reading is weighed again in every step (DRM-57), since the answer may
    /// have come close to its end while the reading waited.
    pub fn plan_reading(
        &mut self,
        answers: &[RequestId],
        chances: &[ReadingChance],
        most_tokens: u32,
    ) -> Vec<u32> {
        let nothing = vec![0; chances.len()];
        for answer in answers {
            if chances.iter().all(|chance| chance.request != *answer) {
                self.records.set_reading_goal(*answer, None);
            }
        }
        let (Some(plain), Some(passes)) = (
            self.steps.plain(answers.len() as u32),
            self.passes.as_ref().cloned(),
        ) else {
            return nothing;
        };
        let mut may_still_lose = self.least_that_may_be_lost(answers.iter().copied());
        let mut tokens_left = most_tokens;
        let mut planned = nothing;
        for (chance, planned) in chances.iter().zip(&mut planned) {
            let whole_reading = passes.reading(chance.unread, plain);
            let goal = self.reason_to_read(chance, whole_reading, answers.len() as u32);
            self.records.set_reading_goal(chance.request, goal);
            let part = chance.unread.min(tokens_left);
            let seconds = passes.reading(part, plain);
            if goal.is_none() || part == 0 || seconds > may_still_lose {
                continue;
            }
            may_still_lose -= seconds;
            tokens_left -= part;
            *planned = part;
        }
        planned
    }

    fn reason_to_read(
        &mut self,
        chance: &ReadingChance,
        whole_reading: f64,
        answers: u32,
    ) -> Option<ReadingGoal> {
        let source = DraftSource::Drafter;
        let may_still_lose = self.records.may_still_lose(chance.request);
        if whole_reading > may_still_lose {
            return None;
        }
        let plain = self.steps.plain(answers)?;
        let seconds_to_go = self
            .records
            .expected_rest(chance.request, chance.tokens_left)
            * plain;
        let is_in_use = self.records.uses(chance.request, source);
        if is_in_use {
            let share_of_plain = self
                .records
                .measured_share_of_plain(chance.request, source)
                .unwrap_or(ASSUMED_SHARE_OF_PLAIN);
            if whole_reading <= seconds_to_go * (1.0 - share_of_plain) {
                return Some(ReadingGoal::Use);
            }
        }
        if self.is_kept_off(chance.request, source) {
            let burst = f64::from(Burst::STEPS)
                * self.extra_seconds(answers, &[Burst::MOST_TOKENS], source)?;
            let would_repay = whole_reading <= seconds_to_go * (1.0 - ASSUMED_SHARE_OF_PLAIN);
            let with_the_burst = whole_reading + burst;
            if would_repay
                && with_the_burst <= may_still_lose
                && self.ledger.has_room_for(source, with_the_burst)
            {
                return Some(ReadingGoal::Try);
            }
        }
        if is_in_use {
            self.records.note_passed_over(chance.request, source);
        }
        None
    }

    /// Learns from a reading that held up every one of `answers`.
    pub fn record_reading(&mut self, answers: &[RequestId], reading: &DrafterReading<'_>) {
        let DrafterReading {
            parts,
            seconds,
            has_failed,
        } = *reading;
        let tokens: u32 = parts.iter().map(|(_, tokens)| tokens).sum();
        if tokens == 0 {
            return;
        }
        // A pass that failed may have ended before it read anything.
        if let Some(passes) = self.passes.as_mut().filter(|_| !has_failed) {
            passes.record_reading(tokens, seconds);
        }
        for answer in answers {
            self.records.charge(*answer, seconds, 0.0);
        }
        let seconds_a_token = seconds / f64::from(tokens);
        for (request, tokens) in parts {
            self.records
                .add_prompt_reading(*request, seconds_a_token * f64::from(*tokens));
        }
        let tokens_of_tries: u32 = parts
            .iter()
            .filter(|(request, _)| self.records.reading_goal(*request) == Some(ReadingGoal::Try))
            .map(|(_, tokens)| tokens)
            .sum();
        let mut cost_of_tries = TriesCost::default();
        cost_of_tries.add(
            DraftSource::Drafter,
            seconds_a_token * f64::from(tokens_of_tries),
        );
        self.ledger.record(seconds, cost_of_tries);
    }
}
