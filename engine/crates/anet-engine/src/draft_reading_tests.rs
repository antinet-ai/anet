//! When a drafter that reads the text itself reads an answer's (specs/0174,
//! DRM-8, DRM-9, DRM-42 and DRM-51).

use super::*;
use crate::draft_tries::TriesCost;

const LIMIT: u32 = 256;
const SECONDS_A_TOKEN: f64 = 0.001;
const TARGET_SECONDS_A_TOKEN: f64 = 0.005;
const PROMPT: u32 = 2_000;
/// An answer the drafter is this much behind waits for no reading of its
/// own.
const READ_IN_THE_PASS: u32 = MOST_DRAFTS + 2;

/// An answer whose text the drafter has to read before it can draft.
struct Followed {
    request: RequestId,
    unread: u32,
    tokens_left: u32,
}

#[derive(Debug, Default)]
struct Outcome {
    seconds: f64,
    tokens: u32,
    tokens_read: u32,
    most_read_in_a_step: u32,
}

impl Outcome {
    fn share_of_plain(&self, world: World) -> f64 {
        self.seconds / plain_seconds(world, self.tokens)
    }
}

fn went_well<'step>(parts: &'step [(RequestId, u32)], seconds: f64) -> DrafterReading<'step> {
    DrafterReading {
        parts,
        seconds,
        has_failed: false,
    }
}

impl Simulation {
    fn follow(&mut self, principal: &str, prompt: u32, tokens: u32) -> Followed {
        let request = self.begin(principal);
        self.tuner.record(&DraftedStep {
            prompt_parts: &[(request, prompt)],
            target_seconds: TARGET_SECONDS_A_TOKEN * f64::from(prompt),
            read_a_prompt: true,
            ..DraftedStep::NOTHING
        });
        Followed {
            request,
            unread: prompt,
            tokens_left: tokens,
        }
    }

    /// A step of `answers` with the reading planned beside it.
    fn step_and_read(&mut self, answers: &mut [Followed], world: World, limit: u32) -> Outcome {
        let requests: Vec<RequestId> = answers.iter().map(|answer| answer.request).collect();
        let behind = |answer: &&mut Followed| answer.unread > READ_IN_THE_PASS;
        let chances: Vec<ReadingChance> = answers
            .iter_mut()
            .filter(behind)
            .map(|answer| ReadingChance {
                request: answer.request,
                unread: answer.unread - 1,
                tokens_left: answer.tokens_left,
            })
            .collect();
        let parts = self.tuner.plan_reading(&requests, &chances, limit);
        for (answer, part) in answers.iter_mut().filter(behind).zip(&parts) {
            answer.unread -= part;
        }
        let tokens_read: u32 = parts.iter().sum();
        let reading_seconds = SECONDS_A_TOKEN * f64::from(tokens_read);
        let parts: Vec<(RequestId, u32)> = chances
            .iter()
            .map(|chance| chance.request)
            .zip(parts)
            .collect();
        self.tuner
            .record_reading(&requests, &went_well(&parts, reading_seconds));

        let with_worlds: Vec<(RequestId, World)> = answers
            .iter()
            .map(|answer| {
                let drafter_share = world
                    .drafter_share
                    .filter(|_| answer.unread <= READ_IN_THE_PASS);
                (
                    answer.request,
                    World {
                        drafter_share,
                        ..world
                    },
                )
            })
            .collect();
        let ran = self.step(&with_worlds, false);
        let mut tokens = 0;
        for (answer, turn) in answers.iter_mut().zip(&ran.turns) {
            let given = 1 + turn.accepted;
            tokens += given;
            answer.tokens_left = answer.tokens_left.saturating_sub(given);
            if turn.planned.source == Some(DraftSource::Drafter) {
                answer.unread = 1;
            } else {
                answer.unread += given;
            }
        }
        Outcome {
            seconds: ran.seconds + reading_seconds,
            tokens,
            tokens_read,
            most_read_in_a_step: tokens_read,
        }
    }

    fn whole_answer(&mut self, principal: &str, world: World, prompt: u32, tokens: u32) -> Outcome {
        let mut answers = [self.follow(principal, prompt, tokens)];
        let mut outcome = Outcome::default();
        while answers[0].tokens_left > 0 {
            let step = self.step_and_read(&mut answers, world, LIMIT);
            outcome.seconds += step.seconds;
            outcome.tokens += step.tokens;
            outcome.tokens_read += step.tokens_read;
            outcome.most_read_in_a_step = outcome.most_read_in_a_step.max(step.tokens_read);
        }
        self.tuner
            .end_answer(answers[0].request, AnswerEnding::ReachedItsLength);
        outcome
    }

    /// Sets what `request` may still lose.
    fn allow(&mut self, request: RequestId, seconds: f64) {
        let so_far = self.tuner.records.may_still_lose(request);
        self.tuner.records.charge(request, so_far - seconds, 0.0);
    }

    /// An answer that has 1,000 tokens and may still lose `seconds`.
    fn long_answer(&mut self, principal: &str, seconds: f64) -> RequestId {
        let request = self.begin(principal);
        self.tuner.records.add_tokens(request, 1_000);
        self.allow(request, seconds);
        request
    }
}

fn a_hundred_unread(request: RequestId) -> ReadingChance {
    ReadingChance {
        request,
        unread: 100,
        tokens_left: 1_000,
    }
}

/// Once the drafter was timed, with plain steps known for one and for two
/// answers.
fn warmed_up_for_two() -> Simulation {
    let world = World::GOOD_DRAFTER;
    let mut simulation = warmed_up(world);
    let answers = [simulation.begin("warm"), simulation.begin("warm")];
    for _ in 0..4 {
        simulation.step(&answers.map(|answer| (answer, world)), false);
    }
    assert!(simulation.tuner.steps.plain(2).is_some());
    simulation
}

/// Once the drafter was timed, with plain steps known for one answer.
fn warmed_up(world: World) -> Simulation {
    let mut simulation = Simulation::new();
    simulation.whole_answer("warm", world, 100, 400);
    simulation
}

#[test]
fn a_prompt_is_read_where_the_answers_are_long_enough_to_repay_it() {
    let world = World::GOOD_DRAFTER;
    let mut simulation = warmed_up(world);
    for _ in 0..8 {
        simulation.whole_answer("long", world, PROMPT, 800);
        simulation.whole_answer("short", world, PROMPT, 30);
    }
    let long = simulation.whole_answer("long", world, PROMPT, 800);
    assert!(long.tokens_read >= PROMPT, "{long:?}");
    assert!(long.share_of_plain(world) < 0.95, "{long:?}");
    let short = simulation.whole_answer("short", world, PROMPT, 30);
    assert_eq!(short.tokens_read, 0);
}

/// Its answer could still end at any token.
#[test]
fn no_reading_costs_an_answer_more_than_a_tenth() {
    let mut simulation = warmed_up(World::USELESS_DRAFTER);
    for (index, tokens) in [40, 90, 200, 400, 700, 1_000].repeat(3).iter().enumerate() {
        let caller = format!("caller {}", index % 4);
        let world = World::USELESS_DRAFTER;
        let outcome = simulation.whole_answer(&caller, world, PROMPT, *tokens);
        assert!(outcome.share_of_plain(world) < 1.1 + 1e-9, "{outcome:?}");
        assert!(outcome.most_read_in_a_step <= LIMIT);
    }
}

/// DRM-42: the answers take the step's limit in their order.
#[test]
fn all_answers_of_a_step_share_its_limit() {
    let world = World::GOOD_DRAFTER;
    let mut simulation = warmed_up(world);
    let mut answers = ["a", "b", "c"].map(|caller| simulation.follow(caller, 300, 4_000));
    for _ in 0..200 {
        let unread_before: Vec<u32> = answers.iter().map(|answer| answer.unread).collect();
        let step = simulation.step_and_read(&mut answers, world, 200);
        assert!(step.tokens_read <= 200, "{step:?}");
        if step.tokens_read > 0 {
            assert!(
                answers[0].unread < unread_before[0],
                "the first is read first"
            );
            break;
        }
    }
    let nothing = simulation.step_and_read(&mut answers, world, 0);
    assert_eq!(nothing.tokens_read, 0);
    for _ in 0..2_000 {
        simulation.step_and_read(&mut answers, world, 200);
    }
    for answer in &answers {
        assert!(answer.unread <= READ_IN_THE_PASS, "{}", answer.unread);
    }
}

/// DRM-9, before the drafter has read anything.
#[test]
fn an_untimed_reading_is_taken_to_be_faster_as_its_weights_are_smaller() {
    let mut passes = PassTimes::new(DrafterFacts {
        weight_ratio: 0.2,
        drafts_whole_blocks: false,
    });
    assert_eq!(passes.reading(10, 0.5), 10.0 * 0.5 * 0.2);
    passes.record_target_reading(100, 1.0);
    assert!((passes.reading(10, 0.5) - 10.0 * 0.01 * 0.2).abs() < 1e-12);
    passes.record_reading(100, 0.7);
    passes.record_reading(100, 0.7);
    assert!((passes.reading(10, 0.5) - 10.0 * 0.007).abs() < 1e-12);
}

/// The tokens an answer of `caller` that has 10 is expected to go on for.
fn rest_after_ten(simulation: &mut Simulation, caller: &str, tokens_left: u32) -> f64 {
    let request = simulation.begin(caller);
    simulation.tuner.records.add_tokens(request, 10);
    simulation.tuner.records.expected_rest(request, tokens_left)
}

fn end_answers(simulation: &mut Simulation, caller: &str, tokens: &[u32], ending: AnswerEnding) {
    for tokens in tokens {
        let request = simulation.begin(caller);
        simulation.tuner.records.add_tokens(request, *tokens);
        simulation.tuner.end_answer(request, ending);
    }
}

#[test]
fn an_answer_is_expected_to_be_as_long_as_its_callers_others() {
    let mut simulation = Simulation::new();
    let reached = AnswerEnding::ReachedItsLength;
    end_answers(&mut simulation, "a", &[110; 7], reached);
    assert_eq!(rest_after_ten(&mut simulation, "a", 500), 10.0, "too few");
    end_answers(&mut simulation, "a", &[9, 0], reached);
    end_answers(&mut simulation, "a", &[110], AnswerEnding::Failed);
    assert_eq!(rest_after_ten(&mut simulation, "a", 500), 10.0);
    end_answers(&mut simulation, "a", &[190], reached);
    assert_eq!(rest_after_ten(&mut simulation, "a", 500), 110.0);
    assert_eq!(rest_after_ten(&mut simulation, "a", 40), 40.0);
    assert_eq!(rest_after_ten(&mut simulation, "b", 500), 10.0);
    end_answers(&mut simulation, "a", &[20; 64], reached);
    assert_eq!(rest_after_ten(&mut simulation, "a", 500), 10.0);
}

/// DRM-8 and DRM-17: reading to try the drafter again belongs to the
/// tries, which have 2% of the time.
#[test]
fn reading_for_a_try_stays_within_the_share_of_the_tries() {
    let world = World::USELESS_DRAFTER;
    let mut simulation = warmed_up(world);
    for _ in 0..6 {
        simulation.whole_answer("a", world, 200, 600);
    }
    let mut outcome = Outcome::default();
    for _ in 0..40 {
        let answer = simulation.whole_answer("a", world, 200, 600);
        outcome.seconds += answer.seconds;
        outcome.tokens += answer.tokens;
        outcome.tokens_read += answer.tokens_read;
    }
    assert!(outcome.tokens_read > 0, "it was never tried again");
    let share = outcome.share_of_plain(world);
    assert!(share < 1.025, "{share}");
}

/// DRM-8: after the reading the answer still has to afford the burst.
#[test]
fn a_try_is_read_for_only_where_its_burst_fits_too() {
    let world = World::USELESS_DRAFTER;
    let mut simulation = warmed_up(world);
    for _ in 0..6 {
        simulation.whole_answer("a", world, 200, 600);
    }
    let request = simulation.long_answer("a", 0.0);
    let request_is_kept_off = simulation.tuner.is_kept_off(request, DraftSource::Drafter);
    assert!(request_is_kept_off);
    simulation.tuner.ledger = TryLedger::default();
    let hour = 3_600.0;
    simulation.tuner.ledger.record(hour, TriesCost::default());
    let chance = a_hundred_unread(request);
    let reading = SECONDS_A_TOKEN * 100.0;
    let burst = 4.0
        * simulation
            .tuner
            .extra_seconds(1, &[Burst::MOST_TOKENS], DraftSource::Drafter)
            .unwrap();
    for (may_lose, planned) in [(reading + 0.9 * burst, 0), (reading + 1.1 * burst, 100)] {
        simulation.allow(request, may_lose);
        let parts = simulation.tuner.plan_reading(&[request], &[chance], LIMIT);
        assert_eq!(parts, [planned]);
    }
}

/// DRM-16: a reading holds up every answer of the step, whoever it is for.
#[test]
fn no_part_is_longer_than_every_answer_of_the_step_can_bear() {
    let mut simulation = warmed_up_for_two();
    let read_for = simulation.long_answer("a", 1.0);
    let beside = simulation.long_answer("b", 0.15);
    let chance = a_hundred_unread(read_for);
    let both = [read_for, beside];
    let parts = simulation.tuner.plan_reading(&both, &[chance], LIMIT);
    assert_eq!(parts, [100]);
    simulation.allow(beside, 0.05);
    let parts = simulation.tuner.plan_reading(&both, &[chance], LIMIT);
    assert_eq!(parts, [0]);
}

#[test]
fn the_parts_of_a_step_are_borne_together() {
    let mut simulation = warmed_up_for_two();
    let both = [
        simulation.long_answer("a", 0.15),
        simulation.long_answer("b", 0.15),
    ];
    let chances = both.map(a_hundred_unread);
    let parts = simulation.tuner.plan_reading(&both, &chances, LIMIT);
    assert_eq!(parts, [100, 0]);
}

#[test]
fn the_first_answer_takes_the_limit_and_the_next_what_it_left() {
    let mut simulation = warmed_up_for_two();
    let both = [
        simulation.long_answer("a", 1.0),
        simulation.long_answer("b", 1.0),
    ];
    let chances = both.map(a_hundred_unread);
    let parts = simulation.tuner.plan_reading(&both, &chances, 150);
    assert_eq!(parts, [100, 50]);
}

#[test]
fn every_answer_of_the_step_is_charged_for_a_reading() {
    let mut simulation = warmed_up_for_two();
    let both = [
        simulation.long_answer("a", 1.0),
        simulation.long_answer("b", 1.0),
    ];
    simulation
        .tuner
        .record_reading(&both, &went_well(&[(both[0], 100)], 0.1));
    for answer in both {
        let left = simulation.tuner.records.may_still_lose(answer);
        assert!((left - 0.9).abs() < 1e-9, "{left}");
    }
}

/// DRM-8, for a caller who has the drafter in use and for one who does not.
#[test]
fn nothing_is_read_for_an_answer_about_to_end() {
    for world in [World::GOOD_DRAFTER, World::USELESS_DRAFTER] {
        let mut simulation = warmed_up(world);
        for _ in 0..6 {
            simulation.whole_answer("a", world, 200, 600);
        }
        simulation.tuner.ledger = TryLedger::default();
        let hour = 3_600.0;
        simulation.tuner.ledger.record(hour, TriesCost::default());
        for (tokens_left, planned) in [(3, 0), (1_000, 100)] {
            let request = simulation.long_answer("a", 10.0);
            let chance = ReadingChance {
                tokens_left,
                ..a_hundred_unread(request)
            };
            let parts = simulation.tuner.plan_reading(&[request], &[chance], LIMIT);
            assert_eq!(parts, [planned], "{world:?} with {tokens_left} left");
        }
    }
}

#[test]
fn a_try_is_read_for_only_where_the_tries_have_room() {
    let world = World::USELESS_DRAFTER;
    let mut simulation = warmed_up(world);
    for _ in 0..6 {
        simulation.whole_answer("a", world, 200, 600);
    }
    for (answering_seconds, planned) in [(5.0, 0), (3_600.0, 100)] {
        simulation.tuner.ledger = TryLedger::default();
        simulation
            .tuner
            .ledger
            .record(answering_seconds, TriesCost::default());
        let request = simulation.long_answer("a", 10.0);
        let chance = a_hundred_unread(request);
        let parts = simulation.tuner.plan_reading(&[request], &[chance], LIMIT);
        assert_eq!(parts, [planned], "after {answering_seconds} seconds");
    }
}

/// DRM-57: a reading that waited for a neighbour is weighed again.
#[test]
fn a_reading_that_had_to_wait_is_dropped_where_the_answer_is_about_to_end() {
    let mut simulation = warmed_up_for_two();
    let waiting = simulation.long_answer("a", 1.0);
    let beside = simulation.long_answer("b", 0.0);
    let both = [waiting, beside];
    let chance = a_hundred_unread(waiting);
    let parts = simulation.tuner.plan_reading(&both, &[chance], LIMIT);
    assert_eq!(parts, [0], "its neighbour cannot bear it");
    let nearly_done = ReadingChance {
        tokens_left: 3,
        ..chance
    };
    let parts = simulation
        .tuner
        .plan_reading(&[waiting], &[nearly_done], LIMIT);
    assert_eq!(parts, [0]);
    let parts = simulation.tuner.plan_reading(&[waiting], &[chance], LIMIT);
    assert_eq!(parts, [100]);
}

/// DRM-58: a time too long for any text to be read is never measured again.
#[test]
fn a_slow_reading_is_forgotten() {
    let mut passes = PassTimes::new(DrafterFacts {
        weight_ratio: 0.2,
        drafts_whole_blocks: false,
    });
    let assumed = 0.2 * 0.5;
    passes.record_reading(1, 7.0);
    assert_eq!(passes.reading(1, 0.5), assumed, "it may have been held up");
    passes.record_reading(1, 7.0);
    assert_eq!(passes.reading(1, 0.5), 7.0);
    for _ in 0..1_025 {
        passes.note_step();
    }
    assert_eq!(passes.reading(1, 0.5), assumed);
    passes.record_target_reading(1, 9.0);
    assert_eq!(passes.reading(1, 0.5), assumed);
}

#[test]
fn a_reading_that_failed_costs_its_time_and_teaches_nothing() {
    let mut simulation = warmed_up_for_two();
    let answer = simulation.long_answer("a", 1.0);
    let reading_seconds = |simulation: &Simulation| {
        let passes = simulation.tuner.passes.as_ref().expect("a drafter");
        passes.reading(100, 0.135)
    };
    let before = reading_seconds(&simulation);
    for _ in 0..3 {
        let failed = DrafterReading {
            parts: &[(answer, 100)],
            seconds: 0.000_1,
            has_failed: true,
        };
        simulation.tuner.record_reading(&[answer], &failed);
    }
    assert_eq!(reading_seconds(&simulation), before);
    let left = simulation.tuner.records.may_still_lose(answer);
    assert!((left - 0.999_7).abs() < 1e-9, "{left}");
}
