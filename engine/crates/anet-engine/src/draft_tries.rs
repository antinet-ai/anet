//! Trying a source again that is not used, at a small part of the answering
//! time, and giving up a drafter that helps nobody (specs/0174, DRM-17).

use std::collections::VecDeque;

use crate::draft_shares::TurnCost;
use crate::draft_tuner::DraftSource;
use crate::scheduler_types::RequestId;

/// What tries cost beyond plain steps, by their source.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct TriesCost([f64; DraftSource::COUNT]);

impl TriesCost {
    pub(crate) fn add(&mut self, source: DraftSource, seconds: f64) {
        self.0[source.index()] += seconds;
    }

    fn of(&self, source: DraftSource) -> f64 {
        self.0[source.index()]
    }
}

/// Answering time and what the tries cost in it, over the last hour of
/// answering.
#[derive(Debug, Clone, Default)]
pub(crate) struct TryLedger {
    has_a_drafter: bool,
    /// The last one is still being filled.
    minutes: VecDeque<Minute>,
}

#[derive(Debug, Clone, Copy, Default)]
struct Minute {
    answering_seconds: f64,
    tries: TriesCost,
}

impl TryLedger {
    const MINUTES_KEPT: usize = 60;
    const LARGEST_SHARE: f64 = 0.02;

    pub(crate) fn note_drafter_is_gone(&mut self) {
        self.has_a_drafter = false;
    }

    pub(crate) fn new(has_a_drafter: bool) -> Self {
        Self {
            has_a_drafter,
            minutes: VecDeque::new(),
        }
    }

    /// Adds a step, and what it took beyond plain steps for the same tokens
    /// where it tried something. A try that pays costs less than nothing.
    pub(crate) fn record(&mut self, seconds: f64, tries: TriesCost) {
        let is_full = self
            .minutes
            .back()
            .is_none_or(|minute| minute.answering_seconds >= 60.0);
        if is_full {
            if self.minutes.len() == Self::MINUTES_KEPT {
                self.minutes.pop_front();
            }
            self.minutes.push_back(Minute::default());
        }
        if let Some(minute) = self.minutes.back_mut() {
            minute.answering_seconds += seconds;
            for source in DraftSource::ALL {
                minute.tries.add(source, tries.of(source));
            }
        }
    }

    fn cost_of(&self, source: DraftSource) -> f64 {
        self.minutes.iter().map(|m| m.tries.of(source)).sum()
    }

    /// Whether tries of `source` that cost `seconds` more stay within the
    /// share of all tries. Beside a drafter copying has half of it: its
    /// tries are the cheaper ones and would take all the room before one of
    /// the drafter fits.
    pub(crate) fn has_room_for(&self, source: DraftSource, seconds: f64) -> bool {
        let answering: f64 = self.minutes.iter().map(|m| m.answering_seconds).sum();
        let room = Self::LARGEST_SHARE * answering;
        let of_all: f64 = DraftSource::ALL
            .map(|source| self.cost_of(source))
            .iter()
            .sum();
        let has_half = source == DraftSource::Context && self.has_a_drafter;
        of_all + seconds <= room && (!has_half || self.cost_of(source) + seconds <= room / 2.0)
    }
}

/// Steps in a row in which a source is tried on the answers that do not use
/// it.
#[derive(Debug, Clone)]
pub(crate) struct Burst {
    pub(crate) source: DraftSource,
    pub(crate) answers: Vec<RequestId>,
    pub(crate) steps_left: u32,
}

impl Burst {
    pub(crate) const STEPS: u32 = 4;
    pub(crate) const MOST_TOKENS: u32 = 2;
}

/// Whether the drafter has helped anybody lately: the last answers it was
/// tried on since a caller judged on it had it in use.
#[derive(Debug, Clone, Default)]
pub(crate) struct DrafterUse {
    answers: VecDeque<TriedAnswer>,
}

#[derive(Debug, Clone, Copy)]
struct TriedAnswer {
    request: RequestId,
    turns: u32,
    cost: TurnCost,
}

impl DrafterUse {
    const ANSWERS: usize = 8;
    const TURNS: u32 = 128;

    pub(crate) fn somebody_uses_it(&mut self) {
        self.answers.clear();
    }

    /// Adds a turn the drafter was tried on while nobody has it in use.
    pub(crate) fn record(&mut self, request: RequestId, cost: TurnCost) {
        match self.answers.iter_mut().find(|a| a.request == request) {
            Some(answer) => {
                answer.turns = answer.turns.saturating_add(1);
                answer.cost.seconds += cost.seconds;
                answer.cost.plain_seconds += cost.plain_seconds;
            }
            None => self.answers.push_back(TriedAnswer {
                request,
                turns: 1,
                cost,
            }),
        }
        while let Some(oldest) = self.answers.front()
            && self.answers.len() > Self::ANSWERS
            && self.turns().saturating_sub(oldest.turns) >= Self::TURNS
        {
            self.answers.pop_front();
        }
    }

    fn turns(&self) -> u32 {
        self.answers
            .iter()
            .fold(0, |turns, answer| turns.saturating_add(answer.turns))
    }

    /// Callers with a few turns each are never judged one by one, so what
    /// the turns took together has to show a loss as well.
    pub(crate) fn helps_nobody(&self) -> bool {
        let seconds: f64 = self.answers.iter().map(|a| a.cost.seconds).sum();
        let plain_seconds: f64 = self.answers.iter().map(|a| a.cost.plain_seconds).sum();
        self.answers.len() >= Self::ANSWERS
            && self.turns() >= Self::TURNS
            && seconds > plain_seconds
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONTEXT: DraftSource = DraftSource::Context;
    const DRAFTER: DraftSource = DraftSource::Drafter;

    fn cost_of(source: DraftSource, seconds: f64) -> TriesCost {
        let mut cost = TriesCost::default();
        cost.add(source, seconds);
        cost
    }

    #[test]
    fn tries_stay_within_their_share_of_the_last_hour() {
        let mut ledger = TryLedger::new(true);
        assert!(!ledger.has_room_for(DRAFTER, 0.1));
        for _ in 0..100 {
            ledger.record(1.0, TriesCost::default());
        }
        assert!(ledger.has_room_for(DRAFTER, 1.9));
        assert!(!ledger.has_room_for(DRAFTER, 2.1));
        ledger.record(1.0, cost_of(DRAFTER, 1.5));
        assert!(!ledger.has_room_for(DRAFTER, 0.6));
        assert!(!ledger.has_room_for(CONTEXT, 0.6));
        ledger.record(1.0, cost_of(DRAFTER, -1.5));
        assert!(ledger.has_room_for(DRAFTER, 1.9));
    }

    #[test]
    fn copying_leaves_half_the_room_to_a_drafter_and_has_all_without_one() {
        for (has_a_drafter, room) in [(true, 1.0), (false, 2.0)] {
            let mut ledger = TryLedger::new(has_a_drafter);
            for _ in 0..100 {
                ledger.record(1.0, TriesCost::default());
            }
            assert!(ledger.has_room_for(CONTEXT, room - 0.1));
            assert!(!ledger.has_room_for(CONTEXT, room + 0.1));
        }
    }

    #[test]
    fn what_was_tried_over_an_hour_of_answering_ago_is_forgotten() {
        let mut ledger = TryLedger::new(true);
        ledger.record(1.0, cost_of(DRAFTER, 70.0));
        for _ in 0..3_600 {
            ledger.record(1.0, TriesCost::default());
        }
        assert!(ledger.has_room_for(DRAFTER, 60.0));
    }

    const LOSS: TurnCost = TurnCost {
        seconds: 1.4,
        plain_seconds: 1.0,
    };
    const GAIN: TurnCost = TurnCost {
        seconds: 0.7,
        plain_seconds: 1.0,
    };

    #[test]
    fn a_drafter_nobody_uses_is_given_up_after_eight_answers_and_enough_turns() {
        let mut drafter_use = DrafterUse::default();
        for turn in 0..127 {
            drafter_use.record(RequestId(turn % 9), LOSS);
        }
        assert!(!drafter_use.helps_nobody());
        drafter_use.record(RequestId(0), LOSS);
        assert!(drafter_use.helps_nobody());
        drafter_use.somebody_uses_it();
        assert!(!drafter_use.helps_nobody());

        for _ in 0..500 {
            drafter_use.record(RequestId(1), LOSS);
        }
        assert!(!drafter_use.helps_nobody(), "one answer is not enough");
    }

    #[test]
    fn only_the_last_answers_say_whether_a_drafter_loses() {
        let mut drafter_use = DrafterUse::default();
        for turn in 0..2_000 {
            drafter_use.record(RequestId(turn / 10), GAIN);
        }
        assert!(!drafter_use.helps_nobody());
        for turn in 2_000..2_200 {
            drafter_use.record(RequestId(turn / 10), LOSS);
        }
        assert!(drafter_use.helps_nobody());
    }
}
