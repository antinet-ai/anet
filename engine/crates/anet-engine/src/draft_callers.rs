//! What is known of drafting for each caller and each answer (specs/0174,
//! DRM-13, DRM-14, DRM-16, DRM-43, DRM-44 and DRM-49).

use std::collections::HashMap;

use crate::draft_shares::{Shares, TurnCost, Verdict};
use crate::draft_tuner::DraftSource;
use crate::scheduler_types::RequestId;

/// Whose answers are judged together. A principal's chats and its text
/// completions are two callers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftCaller {
    pub principal: String,
    pub completes_text: bool,
}

/// What the drafts of one source gave, for one caller or one answer.
#[derive(Debug, Clone, Default)]
pub(crate) struct SourceRecord {
    pub(crate) shares: Shares,
    pub(crate) verdict: Verdict,
    /// The turns in a row in which the source could have drafted and was
    /// found not worth its time.
    pub(crate) turns_passed_over: u32,
}

pub(crate) type SourceRecords = [SourceRecord; DraftSource::COUNT];

/// The callers seen last, the latest first.
#[derive(Debug, Clone, Default)]
pub(crate) struct Callers {
    seen: Vec<(DraftCaller, SourceRecords)>,
}

impl Callers {
    pub(crate) const MOST: usize = 64;

    fn note_seen(&mut self, caller: &DraftCaller) {
        let records = match self.seen.iter().position(|(seen, _)| seen == caller) {
            Some(place) => self.seen.remove(place).1,
            None => SourceRecords::default(),
        };
        self.seen.insert(0, (caller.clone(), records));
        self.seen.truncate(Self::MOST);
    }

    pub(crate) fn of(&self, caller: &DraftCaller, source: DraftSource) -> Option<&SourceRecord> {
        self.seen
            .iter()
            .find(|(seen, _)| seen == caller)
            .map(|(_, records)| &records[source.index()])
    }

    fn of_mut(&mut self, caller: &DraftCaller, source: DraftSource) -> Option<&mut SourceRecord> {
        self.seen
            .iter_mut()
            .find(|(seen, _)| seen == caller)
            .map(|(_, records)| &mut records[source.index()])
    }

    pub(crate) fn knows(&self, principal: &str) -> bool {
        self.seen
            .iter()
            .any(|(caller, _)| caller.principal == principal)
    }

    fn judged(&self, source: DraftSource) -> impl Iterator<Item = bool> + '_ {
        self.seen
            .iter()
            .filter_map(move |(_, records)| records[source.index()].verdict.in_use())
    }

    /// The state a caller starts with that was not judged yet.
    fn state_of_most(&self, source: DraftSource) -> bool {
        let in_use = self.judged(source).filter(|in_use| *in_use).count();
        2 * in_use >= self.judged(source).count()
    }

    pub(crate) fn somebody_uses(&self, source: DraftSource) -> bool {
        self.judged(source).any(|in_use| in_use)
    }
}

/// One answer's own record. It goes on across a suspension.
#[derive(Debug, Clone)]
struct AnswerRecord {
    /// `None` once the principal was removed.
    caller: Option<DraftCaller>,
    sources: SourceRecords,
    /// What drafting has taken from the answer beyond plain steps for the
    /// same tokens, and the time those plain steps take.
    net_cost: f64,
    plain_seconds: f64,
    /// What it took to judge its last draft by its rules.
    judging_seconds: f64,
    /// What the drafter took to read its prompt, and was not yet counted
    /// where the drafter is judged as a whole.
    prompt_reading_seconds: f64,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct DraftRecords {
    pub(crate) callers: Callers,
    answers: HashMap<RequestId, AnswerRecord>,
}

impl DraftRecords {
    /// The largest share of an answer's plain time drafting may cost it.
    pub(crate) const LARGEST_NET_COST: f64 = 0.1;

    pub(crate) fn answers_followed(&self) -> usize {
        self.answers.len()
    }

    pub(crate) fn begin(&mut self, answer: RequestId, caller: DraftCaller) {
        if self.answers.contains_key(&answer) {
            return;
        }
        self.callers.note_seen(&caller);
        let record = AnswerRecord {
            caller: Some(caller),
            sources: SourceRecords::default(),
            net_cost: 0.0,
            plain_seconds: 0.0,
            judging_seconds: 0.0,
            prompt_reading_seconds: 0.0,
        };
        self.answers.insert(answer, record);
    }

    pub(crate) fn end(&mut self, answer: RequestId) {
        self.answers.remove(&answer);
    }

    /// Drops what is known of `principal`. Its answers that still run are
    /// judged by themselves and add nothing.
    pub(crate) fn forget_principal(&mut self, principal: &str) {
        self.callers
            .seen
            .retain(|(caller, _)| caller.principal != principal);
        for answer in self.answers.values_mut() {
            if answer
                .caller
                .as_ref()
                .is_some_and(|caller| caller.principal == principal)
            {
                answer.caller = None;
            }
        }
    }

    pub(crate) fn of_answer(
        &self,
        answer: RequestId,
        source: DraftSource,
    ) -> Option<(&SourceRecord, Option<&SourceRecord>)> {
        let record = self.answers.get(&answer)?;
        let of_its_caller = record
            .caller
            .as_ref()
            .and_then(|caller| self.callers.of(caller, source));
        Some((&record.sources[source.index()], of_its_caller))
    }

    /// Whether `source` may draft for `answer`: by the answer's own turns,
    /// with too few of those by its caller's, and else as for most callers.
    pub(crate) fn uses(&self, answer: RequestId, source: DraftSource) -> bool {
        let Some((own, of_its_caller)) = self.of_answer(answer, source) else {
            return false;
        };
        own.verdict
            .in_use()
            .or_else(|| of_its_caller.and_then(|record| record.verdict.in_use()))
            .unwrap_or_else(|| self.callers.state_of_most(source))
    }

    /// The seconds a step may cost `answer` beyond a plain one.
    pub(crate) fn may_still_lose(&self, answer: RequestId) -> f64 {
        self.answers.get(&answer).map_or(0.0, |record| {
            Self::LARGEST_NET_COST * record.plain_seconds - record.net_cost
        })
    }

    pub(crate) fn charge(&mut self, answer: RequestId, net_cost: f64, plain_seconds: f64) {
        if let Some(record) = self.answers.get_mut(&answer) {
            record.net_cost += net_cost;
            record.plain_seconds += plain_seconds;
        }
    }

    pub(crate) fn add_prompt_reading(&mut self, answer: RequestId, seconds: f64) {
        if let Some(record) = self.answers.get_mut(&answer) {
            record.prompt_reading_seconds += seconds;
        }
    }

    /// What `add_prompt_reading` gathered since it was last asked for.
    pub(crate) fn take_prompt_reading(&mut self, answer: RequestId) -> f64 {
        self.answers.get_mut(&answer).map_or(0.0, |record| {
            std::mem::take(&mut record.prompt_reading_seconds)
        })
    }

    pub(crate) fn judging_seconds(&self, answer: RequestId) -> f64 {
        self.answers
            .get(&answer)
            .map_or(0.0, |record| record.judging_seconds)
    }

    pub(crate) fn note_judging_seconds(&mut self, answer: RequestId, seconds: f64) {
        if let Some(record) = self.answers.get_mut(&answer) {
            record.judging_seconds = seconds;
        }
    }

    /// Records a turn of `answer` with a draft of `source`.
    pub(crate) fn record_turn(
        &mut self,
        answer: RequestId,
        source: DraftSource,
        proposed: u32,
        accepted: u32,
        cost: TurnCost,
    ) {
        let state_so_far = self.uses(answer, source);
        self.for_answer_and_caller(answer, source, |record| {
            record.shares.record(proposed, accepted);
            record.verdict.record(cost, state_so_far);
            record.turns_passed_over = 0;
        });
    }

    pub(crate) fn note_passed_over(&mut self, answer: RequestId, source: DraftSource) {
        self.for_answer_and_caller(answer, source, |record| {
            record.turns_passed_over = record.turns_passed_over.saturating_add(1);
        });
    }

    fn for_answer_and_caller(
        &mut self,
        answer: RequestId,
        source: DraftSource,
        mut change: impl FnMut(&mut SourceRecord),
    ) {
        let Some(record) = self.answers.get_mut(&answer) else {
            return;
        };
        change(&mut record.sources[source.index()]);
        if let Some(caller) = &record.caller
            && let Some(of_its_caller) = self.callers.of_mut(caller, source)
        {
            change(of_its_caller);
        }
    }
}
