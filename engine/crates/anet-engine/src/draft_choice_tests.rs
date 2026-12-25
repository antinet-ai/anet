//! The lengths chosen are the best there are (specs/0174, DRM-18).

use super::*;
use crate::draft_times::DrafterFacts;

const MOST: u32 = 4;

fn offer(source: DraftSource, shares: &[f64], is_a_try: bool) -> Offer {
    let mut expected_accepted = vec![0.0];
    let mut all_accepted = 1.0;
    let mut sum = 0.0;
    for share in shares {
        all_accepted *= share;
        sum += all_accepted;
        expected_accepted.push(sum);
    }
    Offer {
        source,
        expected_accepted,
        is_a_try,
    }
}

/// xorshift, so every run draws the same numbers.
struct Random(u64);

impl Random {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn shares(&mut self) -> Vec<f64> {
        let length = 1 + (self.unit() * f64::from(MOST)) as usize;
        (0..length).map(|_| self.unit()).collect()
    }
}

fn times(random: &mut Random, answers: u32) -> StepTimes {
    let mut times = StepTimes::default();
    times.record(answers, answers, 0.1);
    let mut seconds = 0.1;
    for tokens in answers + 1..=answers * (1 + MOST) {
        seconds += 0.05 * random.unit() / f64::from(answers);
        times.record(answers, tokens, seconds);
    }
    times
}

/// The best speed over every combination of drafts.
fn best_by_search(
    chooser: &Chooser<'_>,
    offers: &[Vec<Offer>],
    drafts: &mut Vec<PlannedDraft>,
) -> f64 {
    if drafts.len() == offers.len() {
        return speed_of(chooser, offers, drafts);
    }
    let of_one = &offers[drafts.len()];
    let mut best = 0.0f64;
    for (draft, _) in drafts_offered(of_one, u32::MAX) {
        drafts.push(draft);
        best = best.max(best_by_search(chooser, offers, drafts));
        drafts.pop();
    }
    best
}

fn speed_of(chooser: &Chooser<'_>, offers: &[Vec<Offer>], drafts: &[PlannedDraft]) -> f64 {
    let answers = offers.len() as u32;
    let plain = chooser.steps.plain(answers).expect("a plain step");
    let mut expected = 0.0;
    let mut longest_drafted = 0;
    for (of_one, draft) in offers.iter().zip(drafts) {
        expected += 1.0;
        let Some(source) = draft.source else { continue };
        let offer = of_one.iter().find(|offer| offer.source == source);
        expected += offer.expect("an offered source").expected_accepted[draft.length as usize];
        if source == DraftSource::Drafter {
            longest_drafted = longest_drafted.max(draft.length);
        }
    }
    let drafted: u32 = drafts.iter().map(|draft| draft.length).sum();
    let step = chooser.steps.step(answers, answers + drafted);
    let pass = match (longest_drafted, chooser.passes) {
        (0, _) | (_, None) => 0.0,
        (length, Some(passes)) => passes.pass(answers_the_drafter_serves(offers), length, plain),
    };
    let seconds = step.expect("a step") + pass;
    if drafted > 0 && seconds - plain > chooser.most_extra_seconds {
        return 0.0;
    }
    expected / seconds
}

#[test]
fn no_combination_of_lengths_and_sources_is_faster() {
    let mut random = Random(0x0174_0174_0174_0174);
    let mut with_drafts = 0;
    for round in 0..300 {
        let answers = 1 + round % 3;
        let steps = times(&mut random, answers);
        let mut passes = PassTimes::new(DrafterFacts {
            weight_ratio: 0.2,
            drafts_whole_blocks: round % 2 == 0,
        });
        for length in 1..=MOST {
            passes.record(answers, length, 0.01 * f64::from(length));
        }
        let mut offers = Vec::new();
        for _ in 0..answers {
            let mut of_one = Vec::new();
            for source in [DraftSource::Context, DraftSource::Drafter] {
                if random.unit() < 0.8 {
                    of_one.push(offer(source, &random.shares(), false));
                }
            }
            offers.push(of_one);
        }
        let chooser = Chooser {
            steps: &steps,
            passes: Some(&passes),
            most_extra_seconds: if round % 5 == 0 { 0.05 } else { 1.0 },
        };

        let chosen = chooser.choose(&offers);

        let best = best_by_search(&chooser, &offers, &mut Vec::new());
        let speed = speed_of(&chooser, &offers, &chosen);
        assert!(speed >= best - 1e-9, "round {round}: {speed} below {best}");
        with_drafts += u32::from(chosen.iter().any(|draft| draft.length > 0));
    }
    assert!((50..300).contains(&with_drafts), "{with_drafts}");
}

#[test]
fn a_source_that_is_tried_drafts_although_it_does_not_pay() {
    let mut steps = StepTimes::default();
    steps.record(2, 2, 0.1);
    let chooser = Chooser {
        steps: &steps,
        passes: None,
        most_extra_seconds: 1.0,
    };
    let offers = [
        vec![offer(DraftSource::Context, &[0.01, 0.01], true)],
        vec![offer(DraftSource::Context, &[0.01], false)],
    ];
    let chosen = chooser.choose(&offers);
    assert_eq!((chosen[0].length, chosen[0].is_a_try), (2, true));
    assert_eq!(chosen[1], PlannedDraft::NONE);
}

#[test]
fn nothing_is_drafted_that_an_answer_could_not_bear_to_lose() {
    let mut steps = StepTimes::default();
    steps.record(1, 1, 0.1);
    let chooser = Chooser {
        steps: &steps,
        passes: None,
        most_extra_seconds: 0.01,
    };
    let offers = [vec![offer(DraftSource::Context, &[1.0, 1.0], true)]];
    assert_eq!(chooser.choose(&offers), vec![PlannedDraft::NONE]);
}
