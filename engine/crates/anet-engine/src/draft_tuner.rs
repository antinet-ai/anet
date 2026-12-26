//! Decides, step by step, which answers draft from which source and how
//! many tokens, from what drafts have cost and given so far (specs/0174,
//! DRM-13 to DRM-18 and DRM-48 to DRM-51).

use std::collections::BTreeMap;

use crate::draft_callers::{AnswerEnding, CallerStates, DraftCaller, DraftRecords};
use crate::draft_choice::{Chooser, Offer};
use crate::draft_shares::expected_accepted;
use crate::draft_times::{DrafterFacts, PassTimes, StepTimes};
use crate::draft_tries::{Burst, DrafterUse, TryLedger};
use crate::scheduler_types::RequestId;

#[path = "draft_learning.rs"]
mod learning;

pub use learning::{DraftedStep, DraftedTurn};

#[path = "draft_reading.rs"]
mod reading;

pub(crate) use reading::ReadingGoal;
pub use reading::{DrafterReading, ReadingChance};

/// Where drafted tokens come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftSource {
    /// What followed an earlier occurrence in the answer's own context.
    Context,
    /// The model's drafter.
    Drafter,
}

impl DraftSource {
    pub(crate) const COUNT: usize = 2;
    pub(crate) const ALL: [Self; Self::COUNT] = [Self::Context, Self::Drafter];

    pub(crate) fn index(self) -> usize {
        match self {
            Self::Context => 0,
            Self::Drafter => 1,
        }
    }
}

/// What one answer of a step could be given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftChance {
    pub request: RequestId,
    /// The longest draft each source could give it within the step's plan,
    /// 0 where it has nothing to propose.
    pub from_context: u32,
    pub from_drafter: u32,
}

impl DraftChance {
    fn most(&self, source: DraftSource) -> u32 {
        match source {
            DraftSource::Context => self.from_context,
            DraftSource::Drafter => self.from_drafter,
        }
    }
}

/// The draft one answer is to get.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedDraft {
    /// `None` where nothing is drafted.
    pub source: Option<DraftSource>,
    pub length: u32,
    pub(crate) is_a_try: bool,
}

impl PlannedDraft {
    pub const NONE: Self = Self {
        source: None,
        length: 0,
        is_a_try: false,
    };
}

/// After how many steps with drafts one runs without.
const PLAIN_STEP_AFTER: u32 = 63;
/// The turns a source that is in use may be passed over before it is tried.
const PASSED_OVER_BEFORE_A_TRY: u32 = 32;

#[derive(Debug, Clone, Default)]
pub struct DraftTuner {
    steps: StepTimes,
    passes: Option<PassTimes>,
    records: DraftRecords,
    ledger: TryLedger,
    burst: Option<Burst>,
    drafter_use: DrafterUse,
    /// By the answers of a step, how many with drafts have run since the
    /// last one without.
    steps_since_a_plain_one: BTreeMap<u32, u32>,
}

impl DraftTuner {
    /// `drafter` says what is known of the model's drafter, if it has one.
    pub fn new(drafter: Option<DrafterFacts>) -> Self {
        Self {
            passes: drafter.map(PassTimes::new),
            ledger: TryLedger::new(drafter.is_some()),
            ..Self::default()
        }
    }

    /// Notes whose `answer` is. One that goes on after a suspension keeps
    /// its record.
    pub fn begin_answer(&mut self, answer: RequestId, caller: DraftCaller) {
        self.records.begin(answer, caller);
    }

    pub fn end_answer(&mut self, answer: RequestId, ending: AnswerEnding) {
        self.records.end(answer, ending);
    }

    /// Notes that the model's drafter was freed.
    pub fn note_drafter_is_gone(&mut self) {
        self.ledger.note_drafter_is_gone();
    }

    /// Drops what is known of a principal that was disabled or removed.
    pub fn forget_principal(&mut self, principal: &str) {
        self.records.forget_principal(principal);
    }

    /// The answers whose record is kept.
    pub fn answers_followed(&self) -> usize {
        self.records.answers_followed()
    }

    /// Whether anything is kept of `principal`.
    pub fn knows(&self, principal: &str) -> bool {
        self.records.callers.knows(principal)
    }

    /// How the sources stand with each caller that is followed.
    pub fn states(&self) -> Vec<CallerStates> {
        self.records.callers.states()
    }

    /// Whether the drafter was tried long enough without helping anybody
    /// (DRM-17).
    pub fn drafter_helps_nobody(&self) -> bool {
        self.drafter_use.helps_nobody()
    }

    /// The draft of each answer in a step that computes them all. The
    /// answers come in the order of `chances`.
    pub fn plan(&mut self, chances: &[DraftChance], reads_a_prompt: bool) -> Vec<PlannedDraft> {
        let nothing = vec![PlannedDraft::NONE; chances.len()];
        let answers = chances.len() as u32;
        if answers == 0 || self.steps.is_empty() {
            return nothing;
        }
        if !reads_a_prompt && self.owes_a_plain_step(answers) {
            return nothing;
        }
        let most_extra_seconds =
            self.least_that_may_be_lost(chances.iter().map(|chance| chance.request));
        self.begin_a_burst(chances, most_extra_seconds);
        let mut planned = self.choose(chances, most_extra_seconds, self.burst.as_ref());
        if self.burst.is_some() && planned.iter().all(|draft| draft.source.is_none()) {
            // The try does not fit into this step, which is no reason to
            // keep the others from drafting.
            planned = self.choose(chances, most_extra_seconds, None);
        }
        self.note_what_was_passed_over(chances, &planned, most_extra_seconds);
        planned
    }

    /// The seconds a step of all `answers` may take beyond a plain one.
    fn least_that_may_be_lost(&self, answers: impl Iterator<Item = RequestId>) -> f64 {
        answers
            .map(|answer| self.records.may_still_lose(answer))
            .fold(f64::INFINITY, f64::min)
    }

    fn choose(
        &self,
        chances: &[DraftChance],
        most_extra_seconds: f64,
        burst: Option<&Burst>,
    ) -> Vec<PlannedDraft> {
        let mut seconds_for_drafts = most_extra_seconds;
        let mut offers: Vec<Vec<Offer>> = Vec::with_capacity(chances.len());
        for chance in chances {
            let judging_seconds = self.records.judging_seconds(chance.request);
            if judging_seconds > seconds_for_drafts {
                offers.push(Vec::new());
                continue;
            }
            let of_one = self.offers(chance, burst);
            if !of_one.is_empty() {
                seconds_for_drafts -= judging_seconds;
            }
            offers.push(of_one);
        }
        Chooser {
            steps: &self.steps,
            passes: self.passes.as_ref(),
            most_extra_seconds: seconds_for_drafts,
        }
        .choose(&offers)
    }

    /// The time of a plain step has to be known for each number of answers
    /// and kept current (DRM-15).
    fn owes_a_plain_step(&self, answers: u32) -> bool {
        !self.steps.has_plain(answers)
            || self
                .steps_since_a_plain_one
                .get(&answers)
                .is_some_and(|steps| *steps >= PLAIN_STEP_AFTER)
    }

    fn offers(&self, chance: &DraftChance, burst: Option<&Burst>) -> Vec<Offer> {
        let tried = burst
            .filter(|burst| burst.answers.contains(&chance.request))
            .map(|burst| burst.source)
            .filter(|source| chance.most(*source) > 0);
        if let Some(source) = tried {
            let most = chance.most(source).min(Burst::MOST_TOKENS);
            return self.offer(chance, source, most, true).into_iter().collect();
        }
        DraftSource::ALL
            .into_iter()
            .filter(|source| self.records.uses(chance.request, *source))
            .filter_map(|source| self.offer(chance, source, chance.most(source), false))
            .collect()
    }

    fn offer(
        &self,
        chance: &DraftChance,
        source: DraftSource,
        most: u32,
        is_a_try: bool,
    ) -> Option<Offer> {
        if most == 0 {
            return None;
        }
        let (own, of_its_caller) = self.records.of_answer(chance.request, source)?;
        let of_its_caller = of_its_caller.map(|record| &record.shares);
        Some(Offer {
            source,
            expected_accepted: expected_accepted(&own.shares, of_its_caller, most),
            is_a_try,
        })
    }

    /// Starts to try a source on the answers that do not use it, where the
    /// tries stay within their share of the answering time and no answer
    /// loses more than it may.
    fn begin_a_burst(&mut self, chances: &[DraftChance], most_extra_seconds: f64) {
        if self.burst.is_some() {
            return;
        }
        for source in DraftSource::ALL {
            let tried: Vec<&DraftChance> = chances
                .iter()
                .filter(|chance| {
                    chance.most(source) > 0 && self.is_kept_off(chance.request, source)
                })
                .collect();
            if tried.is_empty() {
                continue;
            }
            let Some(extra) = self.extra_seconds_of_a_try(chances, &tried, source) else {
                continue;
            };
            let extra_of_the_burst = f64::from(Burst::STEPS) * extra;
            if extra <= most_extra_seconds && self.ledger.has_room_for(source, extra_of_the_burst) {
                self.burst = Some(Burst {
                    source,
                    answers: tried.iter().map(|chance| chance.request).collect(),
                    steps_left: Burst::STEPS,
                });
                return;
            }
        }
    }

    fn is_kept_off(&self, answer: RequestId, source: DraftSource) -> bool {
        if !self.records.uses(answer, source) {
            return true;
        }
        self.records
            .of_answer(answer, source)
            .is_some_and(|(own, of_its_caller)| {
                own.turns_passed_over >= PASSED_OVER_BEFORE_A_TRY
                    || of_its_caller
                        .is_some_and(|record| record.turns_passed_over >= PASSED_OVER_BEFORE_A_TRY)
            })
    }

    /// What one step of a burst takes beyond a plain one if every draft is
    /// refused.
    fn extra_seconds_of_a_try(
        &self,
        chances: &[DraftChance],
        tried: &[&DraftChance],
        source: DraftSource,
    ) -> Option<f64> {
        let lengths: Vec<u32> = tried
            .iter()
            .map(|chance| chance.most(source).min(Burst::MOST_TOKENS))
            .collect();
        let drafting = self.extra_seconds(chances.len() as u32, &lengths, source)?;
        let judging: f64 = tried
            .iter()
            .map(|chance| self.records.judging_seconds(chance.request))
            .sum();
        Some(drafting + judging)
    }

    /// What a step of `answers` with drafts of `lengths` from `source` takes
    /// beyond a plain one, without judging them.
    fn extra_seconds(&self, answers: u32, lengths: &[u32], source: DraftSource) -> Option<f64> {
        let drafted: u32 = lengths.iter().sum();
        let plain = self.steps.plain(answers)?;
        let step = self.steps.step(answers, answers + drafted)?;
        let pass = match (source, &self.passes) {
            (DraftSource::Drafter, Some(passes)) => {
                passes.pass(lengths.len() as u32, *lengths.iter().max()?, plain)
            }
            _ => 0.0,
        };
        Some(step - plain + pass)
    }

    /// Counts the turns in which a source in use could have drafted and was
    /// not found worth it. A turn in which no answer may lose anything yet
    /// says nothing of the source.
    fn note_what_was_passed_over(
        &mut self,
        chances: &[DraftChance],
        planned: &[PlannedDraft],
        most_extra_seconds: f64,
    ) {
        if self.burst.is_some() {
            return;
        }
        for (chance, planned) in chances.iter().zip(planned) {
            for source in DraftSource::ALL {
                let could_draft = chance.most(source) > 0
                    && self.records.uses(chance.request, source)
                    && self
                        .extra_seconds_of_a_try(chances, &[chance], source)
                        .is_some_and(|extra| extra <= most_extra_seconds);
                if could_draft && planned.source != Some(source) {
                    self.records.note_passed_over(chance.request, source);
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "draft_tuner_tests.rs"]
mod tests;
