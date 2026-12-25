//! Which draft lengths give a step the most tokens per second (specs/0174,
//! DRM-18).

use crate::draft_times::{PassTimes, StepTimes};
use crate::draft_tuner::{DraftSource, PlannedDraft};

/// What one answer may be given from one source.
#[derive(Debug, Clone)]
pub(crate) struct Offer {
    pub(crate) source: DraftSource,
    /// The tokens expected to be accepted from a draft of each length, from
    /// 0 up to the longest.
    pub(crate) expected_accepted: Vec<f64>,
    /// Whether the answer takes exactly the longest draft, to try the
    /// source.
    pub(crate) is_a_try: bool,
}

#[derive(Debug, Clone, Copy)]
struct Choice {
    expected_tokens: f64,
    /// The draft of the answer last added.
    draft: PlannedDraft,
}

pub(crate) struct Chooser<'times> {
    pub(crate) steps: &'times StepTimes,
    pub(crate) passes: Option<&'times PassTimes>,
    /// The most seconds the step may take beyond a plain one if every
    /// draft is refused (DRM-16).
    pub(crate) most_extra_seconds: f64,
}

impl Chooser<'_> {
    /// One draft for each answer, chosen together: every token drafted
    /// anywhere lengthens the step for all. `offers` holds the sources each
    /// answer may use.
    pub(crate) fn choose(&self, offers: &[Vec<Offer>]) -> Vec<PlannedDraft> {
        let answers = offers.len() as u32;
        let nothing = vec![PlannedDraft::NONE; offers.len()];
        let Some(plain) = self.steps.plain(answers) else {
            return nothing;
        };
        let has_a_try = offers.iter().flatten().any(|offer| offer.is_a_try);
        let mut best_speed = if has_a_try {
            0.0
        } else {
            f64::from(answers) / plain
        };
        let mut best = nothing;
        for longest_drafted in self.pass_lengths(offers) {
            let pass = match (longest_drafted, self.passes) {
                (0, _) | (_, None) => 0.0,
                (length, Some(passes)) => {
                    passes.pass(answers_the_drafter_serves(offers), length, plain)
                }
            };
            let tables = tables_of(offers, longest_drafted);
            let Some(last_table) = tables.last() else {
                continue;
            };
            for (drafted, choice) in last_table.iter().enumerate() {
                let Some(choice) = choice else {
                    continue;
                };
                let Some(step) = self.steps.step(answers, answers + drafted as u32) else {
                    continue;
                };
                let seconds = step + pass;
                if drafted > 0 && seconds - plain > self.most_extra_seconds {
                    continue;
                }
                let speed = choice.expected_tokens / seconds;
                if speed > best_speed {
                    best_speed = speed;
                    best = drafts_of(&tables, drafted);
                }
            }
        }
        best
    }

    /// The lengths of the longest draft a pass may be asked for, 0 for no
    /// pass at all. A pass that drafts whole blocks takes as long for one
    /// token as for all.
    fn pass_lengths(&self, offers: &[Vec<Offer>]) -> Vec<u32> {
        let of_the_drafter = || {
            offers
                .iter()
                .flatten()
                .filter(|offer| offer.source == DraftSource::Drafter)
        };
        let most = of_the_drafter()
            .map(|offer| offer.expected_accepted.len() as u32 - 1)
            .max()
            .unwrap_or(0);
        let fewest = of_the_drafter()
            .filter(|offer| offer.is_a_try)
            .map(|offer| offer.expected_accepted.len() as u32 - 1)
            .max();
        let whole_blocks = self.passes.is_some_and(PassTimes::drafts_whole_blocks);
        match (fewest, whole_blocks) {
            (None, true) if most > 0 => vec![0, most],
            (None, _) => (0..=most).collect(),
            (Some(_), true) => vec![most],
            (Some(fewest), false) => (fewest..=most).collect(),
        }
    }
}

fn answers_the_drafter_serves(offers: &[Vec<Offer>]) -> u32 {
    offers
        .iter()
        .filter(|of_one| {
            of_one
                .iter()
                .any(|offer| offer.source == DraftSource::Drafter)
        })
        .count() as u32
}

/// For each number of answers taken from the front, the best way to draft
/// each number of tokens for them.
fn tables_of(offers: &[Vec<Offer>], longest_drafted: u32) -> Vec<Vec<Option<Choice>>> {
    let mut tables: Vec<Vec<Option<Choice>>> = Vec::with_capacity(offers.len());
    for of_one in offers {
        let start = [Some(Choice {
            expected_tokens: 0.0,
            draft: PlannedDraft::NONE,
        })];
        let before: &[Option<Choice>] = tables.last().map_or(&start, Vec::as_slice);
        let drafts = drafts_offered(of_one, longest_drafted);
        let most = drafts.iter().map(|(draft, _)| draft.length).max();
        let mut table = vec![None; before.len() + most.unwrap_or(0) as usize];
        for (drafted_before, choice_before) in before.iter().enumerate() {
            let Some(choice_before) = choice_before else {
                continue;
            };
            for (draft, expected_accepted) in &drafts {
                let expected_tokens = choice_before.expected_tokens + 1.0 + expected_accepted;
                let place = &mut table[drafted_before + draft.length as usize];
                if place.is_none_or(|so_far: Choice| expected_tokens > so_far.expected_tokens) {
                    *place = Some(Choice {
                        expected_tokens,
                        draft: *draft,
                    });
                }
            }
        }
        tables.push(table);
    }
    tables
}

/// Every draft one answer may get, with the tokens expected from it.
fn drafts_offered(of_one: &[Offer], longest_drafted: u32) -> Vec<(PlannedDraft, f64)> {
    if let Some(tried) = of_one.iter().find(|offer| offer.is_a_try) {
        let length = tried.expected_accepted.len() - 1;
        let draft = PlannedDraft {
            source: Some(tried.source),
            length: length as u32,
            is_a_try: true,
        };
        return vec![(draft, tried.expected_accepted[length])];
    }
    let mut drafts = vec![(PlannedDraft::NONE, 0.0)];
    for offer in of_one {
        for (length, expected) in offer.expected_accepted.iter().enumerate().skip(1) {
            if offer.source == DraftSource::Drafter && length as u32 > longest_drafted {
                break;
            }
            let draft = PlannedDraft {
                source: Some(offer.source),
                length: length as u32,
                is_a_try: false,
            };
            drafts.push((draft, *expected));
        }
    }
    drafts
}

/// Reads back which draft each answer got where `drafted` tokens were
/// drafted in all.
fn drafts_of(tables: &[Vec<Option<Choice>>], mut drafted: usize) -> Vec<PlannedDraft> {
    let mut drafts = vec![PlannedDraft::NONE; tables.len()];
    for (table, draft) in tables.iter().zip(&mut drafts).rev() {
        if let Some(choice) = &table[drafted] {
            *draft = choice.draft;
            drafted -= choice.draft.length as usize;
        }
    }
    drafts
}

#[cfg(test)]
#[path = "draft_choice_tests.rs"]
mod tests;
