//! What the tuner learns from the steps that ran (specs/0174, DRM-13,
//! DRM-14, DRM-16, DRM-17, DRM-50 and DRM-53 to DRM-56).

use super::{DraftSource, DraftTuner, PlannedDraft};
use crate::draft_callers::DraftRecords;
use crate::draft_shares::TurnCost;
use crate::draft_tries::TriesCost;
use crate::scheduler_types::RequestId;

/// What became of one answer's part in a step.
#[derive(Debug, Clone, Copy)]
pub struct DraftedTurn {
    pub request: RequestId,
    pub planned: PlannedDraft,
    /// The tokens the source proposed.
    pub proposed: u32,
    /// Those of them the target read. The first one left out, because the
    /// answer's rules refuse it, was a miss of the source.
    pub drafted: u32,
    pub accepted: u32,
    /// The time it took to find out which of them the answer's rules let
    /// stand.
    pub judging_seconds: f64,
}

/// A step that ran, with every answer it computed.
#[derive(Debug, Clone, Copy)]
pub struct DraftedStep<'step> {
    pub turns: &'step [DraftedTurn],
    /// The prompt tokens the step read, for each request.
    pub prompt_parts: &'step [(RequestId, u32)],
    /// The target's own time, without any waiting for another model.
    pub target_seconds: f64,
    /// The time of the drafter's pass.
    pub drafting_seconds: f64,
    /// The time the drafter took to read what the target computed.
    pub feeding_seconds: f64,
    /// Whether the step also read a part of a prompt or a medium, or
    /// stopped on the way, so its time says nothing of an answer's step.
    pub read_a_prompt: bool,
}

impl DraftedStep<'_> {
    pub const NOTHING: Self = Self {
        turns: &[],
        prompt_parts: &[],
        target_seconds: 0.0,
        drafting_seconds: 0.0,
        feeding_seconds: 0.0,
        read_a_prompt: false,
    };

    fn drafted(&self) -> u32 {
        self.turns.iter().map(|turn| turn.drafted).sum()
    }

    fn turns_of_the_drafter(&self) -> impl Iterator<Item = &DraftedTurn> {
        self.turns
            .iter()
            .filter(|turn| turn.planned.source == Some(DraftSource::Drafter))
    }

    /// The answers the drafter's pass served and its longest draft.
    fn size_of_the_pass(&self) -> (u32, u32) {
        let served = self.turns_of_the_drafter().count() as u32;
        let lengths = self.turns_of_the_drafter().map(|turn| turn.planned.length);
        (served, lengths.max().unwrap_or(0))
    }

    /// The drafter reads the prompt parts of a step with everything else,
    /// so its time is shared out by the tokens.
    fn feeding_seconds_a_token(&self) -> f64 {
        let of_prompts: u32 = self.prompt_parts.iter().map(|(_, tokens)| tokens).sum();
        let tokens = of_prompts + self.turns.len() as u32 + self.drafted();
        if tokens == 0 {
            return 0.0;
        }
        self.feeding_seconds / f64::from(tokens)
    }
}

/// How the time of one step falls to its answers.
struct SharedCosts {
    /// A plain step of as many answers.
    plain: f64,
    plain_each: f64,
    seconds_a_drafted_token: f64,
    pass_seconds_each: f64,
    feeding_seconds_a_token: f64,
}

impl SharedCosts {
    fn new(step: &DraftedStep<'_>, plain: f64, target: f64, pass: f64) -> Self {
        let each = |seconds: f64, count: u32| {
            if count == 0 {
                0.0
            } else {
                seconds / f64::from(count)
            }
        };
        let served = step.turns_of_the_drafter().count() as u32;
        Self {
            plain,
            plain_each: each(plain, step.turns.len() as u32),
            seconds_a_drafted_token: each(target - plain, step.drafted()),
            pass_seconds_each: each(pass, served),
            feeding_seconds_a_token: step.feeding_seconds_a_token(),
        }
    }

    fn of(&self, turn: &DraftedTurn, source: DraftSource) -> TurnCost {
        let drafter_seconds = match source {
            DraftSource::Drafter => {
                self.pass_seconds_each + self.feeding_seconds_a_token * f64::from(1 + turn.drafted)
            }
            DraftSource::Context => 0.0,
        };
        TurnCost {
            seconds: self.plain_each
                + self.seconds_a_drafted_token * f64::from(turn.drafted)
                + drafter_seconds
                + turn.judging_seconds,
            plain_seconds: self.plain_each * f64::from(1 + turn.accepted),
        }
    }

    /// What `turn` cost where the drafter drafts nothing and its reading
    /// alone takes more than any answer may lose, so that the accounts
    /// would never let it draft.
    fn of_reading_too_dear(&self, turn: &DraftedTurn) -> Option<TurnCost> {
        let is_too_dear =
            self.feeding_seconds_a_token > DraftRecords::LARGEST_NET_COST * self.plain_each;
        (is_too_dear && turn.planned.source != Some(DraftSource::Drafter)).then_some(TurnCost {
            seconds: self.plain_each + self.feeding_seconds_a_token,
            plain_seconds: self.plain_each,
        })
    }
}

impl DraftTuner {
    /// Learns from a step that ran as planned.
    pub fn record(&mut self, step: &DraftedStep<'_>) {
        let feeding_a_token = step.feeding_seconds_a_token();
        // A prompt is read whether its answer drafts or not, so that is
        // held against the drafter and not against the answer.
        for (request, tokens) in step.prompt_parts {
            self.records
                .add_prompt_reading(*request, feeding_a_token * f64::from(*tokens));
        }
        let answers = step.turns.len() as u32;
        if answers == 0 {
            if let Some(passes) = &mut self.passes {
                let tokens = step.prompt_parts.iter().map(|(_, tokens)| tokens).sum();
                passes.record_target_reading(tokens, step.target_seconds);
            }
            return;
        }
        for turn in step.turns {
            self.records.add_tokens(turn.request, 1 + turn.accepted);
        }
        self.record_times(step, answers);
        let Some((plain, target)) = self.plain_and_target_seconds(step, answers) else {
            return;
        };
        let pass = self.pass_seconds(step);
        let costs = SharedCosts::new(step, plain, target, pass);
        let feeding = feeding_a_token * f64::from(answers + step.drafted());
        let judging: f64 = step.turns.iter().map(|turn| turn.judging_seconds).sum();
        let nothing_was_planned = step.turns.iter().all(|turn| turn.planned.source.is_none());
        let seconds = if nothing_was_planned {
            plain + feeding
        } else {
            target + pass + feeding + judging
        };
        for turn in step.turns {
            let plain_seconds = f64::from(1 + turn.accepted) * costs.plain;
            self.records
                .charge(turn.request, seconds - plain_seconds, plain_seconds);
        }
        let cost_of_tries = self.record_turns(step, &costs);
        self.ledger.record(seconds, cost_of_tries);
        self.end_a_step_of_the_burst(step);
    }

    fn record_times(&mut self, step: &DraftedStep<'_>, answers: u32) {
        self.steps.note_step();
        if let Some(passes) = &mut self.passes {
            passes.note_step();
        }
        let drafted = step.drafted();
        if !step.read_a_prompt {
            self.steps
                .record(answers, answers + drafted, step.target_seconds);
            let since = self.steps_since_a_plain_one.entry(answers).or_default();
            *since = if drafted == 0 { 0 } else { *since + 1 };
        }
        if let Some(passes) = &mut self.passes {
            let (served, longest) = step.size_of_the_pass();
            passes.record(served, longest, step.drafting_seconds);
        }
    }

    /// The time the drafter's pass is counted with, the usual one as for the
    /// target's step.
    fn pass_seconds(&self, step: &DraftedStep<'_>) -> f64 {
        let (served, longest) = step.size_of_the_pass();
        self.passes
            .as_ref()
            .and_then(|passes| passes.usual(served, longest))
            .unwrap_or(step.drafting_seconds)
    }

    /// The time of a plain step and the one this step is counted with. A
    /// plain step is counted with its usual time, so one with drafts is too
    /// where that is known: else the steps the machine held up would speak
    /// against drafting alone.
    fn plain_and_target_seconds(&self, step: &DraftedStep<'_>, answers: u32) -> Option<(f64, f64)> {
        let plain = self.steps.plain(answers)?;
        let tokens = answers + step.drafted();
        let target = if step.read_a_prompt {
            self.steps.step(answers, tokens)?
        } else {
            self.steps
                .usual(answers, tokens)
                .unwrap_or(step.target_seconds)
        };
        Some((plain, target))
    }

    /// Returns what the turns that tried a source cost beyond plain steps
    /// for the same tokens.
    fn record_turns(&mut self, step: &DraftedStep<'_>, costs: &SharedCosts) -> TriesCost {
        let mut cost_of_tries = TriesCost::default();
        for turn in step.turns {
            if let Some(cost) = costs.of_reading_too_dear(turn) {
                self.count_drafter_turn(turn.request, cost, false);
            }
            let Some(source) = turn.planned.source else {
                continue;
            };
            let cost = costs.of(turn, source);
            self.records
                .record_turn(turn.request, source, turn.proposed, turn.accepted, cost);
            self.records
                .note_judging_seconds(turn.request, turn.judging_seconds);
            if turn.planned.is_a_try {
                cost_of_tries.add(source, cost.seconds - cost.plain_seconds);
            }
            if source == DraftSource::Drafter {
                self.count_drafter_turn(turn.request, cost, true);
            }
        }
        cost_of_tries
    }

    /// Counts a turn towards freeing the drafter, which nobody may have in
    /// use for that. The first turn of an answer brings what the drafter
    /// took to read its prompt.
    fn count_drafter_turn(&mut self, answer: RequestId, cost: TurnCost, it_drafted: bool) {
        let reading = self.records.take_prompt_reading(answer);
        if self.records.callers.somebody_uses(DraftSource::Drafter) {
            if it_drafted {
                self.drafter_use.somebody_uses_it();
            }
            return;
        }
        let with_reading = TurnCost {
            seconds: cost.seconds + reading,
            ..cost
        };
        self.drafter_use.record(answer, with_reading);
    }

    /// Every step of its answers counts, also one in which the source had
    /// nothing to offer: no other source is tried until the burst is over.
    fn end_a_step_of_the_burst(&mut self, step: &DraftedStep<'_>) {
        let Some(burst) = &mut self.burst else {
            return;
        };
        burst.steps_left = burst.steps_left.saturating_sub(1);
        let goes_on = step
            .turns
            .iter()
            .any(|turn| burst.answers.contains(&turn.request));
        if burst.steps_left == 0 || !goes_on {
            self.burst = None;
        }
    }
}
