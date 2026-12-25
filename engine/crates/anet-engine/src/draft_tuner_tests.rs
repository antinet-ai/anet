//! The tuner beside a target and sources whose times and acceptances are
//! written down (specs/0174, DRM-13 to DRM-18, DRM-43, DRM-44 and DRM-48 to
//! DRM-50).

use super::*;

const MOST_DRAFTS: u32 = 4;

/// A machine and what the sources propose on it.
#[derive(Debug, Clone, Copy)]
struct World {
    plain_seconds: f64,
    seconds_a_further_token: f64,
    pass_seconds_a_token: f64,
    /// How often each source is right at a position.
    context_share: Option<f64>,
    drafter_share: Option<f64>,
    /// Copying has something to offer in one step of so many.
    context_offers_every: u32,
    /// The time the drafter takes to read a token the target computed.
    feeding_seconds_a_token: f64,
}

impl World {
    const GOOD_DRAFTER: Self = Self {
        plain_seconds: 0.135,
        seconds_a_further_token: 0.018,
        pass_seconds_a_token: 0.027,
        context_share: None,
        drafter_share: Some(0.75),
        context_offers_every: 1,
        feeding_seconds_a_token: 0.0,
    };
    const USELESS_DRAFTER: Self = Self {
        drafter_share: Some(0.0),
        ..Self::GOOD_DRAFTER
    };
    const COPIES_WELL: Self = Self {
        context_share: Some(0.9),
        drafter_share: None,
        ..Self::GOOD_DRAFTER
    };

    fn share(&self, source: DraftSource) -> Option<f64> {
        match source {
            DraftSource::Context => self.context_share,
            DraftSource::Drafter => self.drafter_share,
        }
    }
}

struct Simulation {
    tuner: DraftTuner,
    random: u64,
    next_request: u64,
    steps: u32,
    /// The next steps with the longest drafts that take three times as
    /// long.
    long_steps_to_hold_up: u32,
    /// Passes to come before some take longer, how many do, and by what.
    passes_before_a_stall: u32,
    passes_to_stall: u32,
    stall_seconds: f64,
}

/// One answer's part in the last step.
#[derive(Debug, Clone, Copy)]
struct Turn {
    planned: PlannedDraft,
    accepted: u32,
}

struct Ran {
    seconds: f64,
    turns: Vec<Turn>,
}

impl Simulation {
    fn new() -> Self {
        Self {
            tuner: DraftTuner::new(Some(DrafterFacts {
                weight_ratio: 0.2,
                drafts_whole_blocks: false,
            })),
            random: 0x0174_5EED,
            next_request: 1,
            steps: 0,
            long_steps_to_hold_up: 0,
            passes_before_a_stall: 0,
            passes_to_stall: 0,
            stall_seconds: 0.0,
        }
    }

    fn unit(&mut self) -> f64 {
        self.random ^= self.random << 13;
        self.random ^= self.random >> 7;
        self.random ^= self.random << 17;
        (self.random >> 11) as f64 / (1u64 << 53) as f64
    }

    fn begin(&mut self, principal: &str) -> RequestId {
        self.begin_kind(principal, false)
    }

    fn begin_kind(&mut self, principal: &str, completes_text: bool) -> RequestId {
        let request = RequestId(self.next_request);
        self.next_request += 1;
        self.tuner.begin_answer(
            request,
            DraftCaller {
                principal: principal.to_string(),
                completes_text,
            },
        );
        request
    }

    fn step(&mut self, answers: &[(RequestId, World)], read_a_prompt: bool) -> Ran {
        let world = answers[0].1;
        self.steps += 1;
        let copies = self.steps.is_multiple_of(world.context_offers_every);
        let chances: Vec<DraftChance> = answers
            .iter()
            .map(|(request, world)| DraftChance {
                request: *request,
                from_context: world
                    .context_share
                    .filter(|_| copies)
                    .map_or(0, |_| MOST_DRAFTS),
                from_drafter: world.drafter_share.map_or(0, |_| MOST_DRAFTS),
            })
            .collect();
        let planned = self.tuner.plan(&chances, read_a_prompt);
        let mut turns = Vec::new();
        for ((request, world), planned) in answers.iter().zip(planned) {
            let share = planned.source.and_then(|source| world.share(source));
            let mut accepted = 0;
            while accepted < planned.length && self.unit() < share.unwrap_or(0.0) {
                accepted += 1;
            }
            turns.push(DraftedTurn {
                request: *request,
                planned,
                proposed: planned.length,
                drafted: planned.length,
                accepted,
                judging_seconds: 0.0,
            });
        }
        let drafted: u32 = turns.iter().map(|turn| turn.drafted).sum();
        let longest_pass = turns
            .iter()
            .filter(|turn| turn.planned.source == Some(DraftSource::Drafter))
            .map(|turn| turn.drafted)
            .max()
            .unwrap_or(0);
        let further_tokens = answers.len() as u32 - 1 + drafted;
        let mut target_seconds =
            world.plain_seconds + world.seconds_a_further_token * f64::from(further_tokens);
        let mut drafting_seconds = world.pass_seconds_a_token * f64::from(longest_pass);
        if drafted == MOST_DRAFTS && self.long_steps_to_hold_up > 0 {
            self.long_steps_to_hold_up -= 1;
            target_seconds *= 3.0;
            drafting_seconds *= 3.0;
        }
        if longest_pass > 0 && self.passes_before_a_stall > 0 {
            self.passes_before_a_stall -= 1;
        } else if longest_pass > 0 && self.passes_to_stall > 0 {
            self.passes_to_stall -= 1;
            drafting_seconds += self.stall_seconds;
        }
        let feeding_seconds =
            world.feeding_seconds_a_token * f64::from(answers.len() as u32 + drafted);
        self.tuner.record(&DraftedStep {
            turns: &turns,
            // A prompt part lengthens the step by a time nobody can tell
            // apart.
            target_seconds: target_seconds + if read_a_prompt { 1.0 } else { 0.0 },
            drafting_seconds,
            feeding_seconds,
            read_a_prompt,
            ..DraftedStep::NOTHING
        });
        Ran {
            seconds: target_seconds + drafting_seconds + feeding_seconds,
            turns: turns
                .iter()
                .map(|turn| Turn {
                    planned: turn.planned,
                    accepted: turn.accepted,
                })
                .collect(),
        }
    }

    /// The seconds of one whole answer alone, and its turns.
    fn answer(&mut self, principal: &str, world: World, tokens: u32) -> (f64, Vec<Turn>) {
        let request = self.begin(principal);
        let ran = self.go_on(request, world, tokens);
        self.tuner
            .end_answer(request, AnswerEnding::ReachedItsLength);
        ran
    }

    fn go_on(&mut self, request: RequestId, world: World, tokens: u32) -> (f64, Vec<Turn>) {
        let mut decoded = 0;
        let mut seconds = 0.0;
        let mut turns = Vec::new();
        while decoded < tokens {
            let ran = self.step(&[(request, world)], false);
            seconds += ran.seconds;
            decoded += 1 + ran.turns[0].accepted;
            turns.extend(ran.turns);
        }
        (seconds, turns)
    }
}

fn caller_of(principal: &str) -> DraftCaller {
    DraftCaller {
        principal: principal.to_string(),
        completes_text: false,
    }
}

fn plain_seconds(world: World, tokens: u32) -> f64 {
    world.plain_seconds * f64::from(tokens)
}

fn drafted_turns(turns: &[Turn]) -> usize {
    turns.iter().filter(|turn| turn.planned.length > 0).count()
}

#[test]
fn a_good_source_helps_from_the_first_answer_on() {
    for world in [World::GOOD_DRAFTER, World::COPIES_WELL] {
        let mut simulation = Simulation::new();
        let plain = plain_seconds(world, 256);
        let (first, _) = simulation.answer("a", world, 256);
        assert!(first < 0.85 * plain, "{first} against {plain}");
        for _ in 0..5 {
            let (later, _) = simulation.answer("a", world, 256);
            assert!(later < 0.8 * plain, "{later} against {plain}");
        }
    }
}

/// The bound of DRM-29, as far as the tuner decides it.
#[test]
fn a_source_that_is_never_right_costs_little() {
    for callers in [1, 20] {
        for world in [
            World::USELESS_DRAFTER,
            World {
                context_share: Some(0.0),
                ..World::USELESS_DRAFTER
            },
        ] {
            let mut simulation = Simulation::new();
            let plain = plain_seconds(world, 256);
            let mut total = 0.0;
            for answer in 0..20 {
                let principal = format!("caller {}", answer % callers);
                let (seconds, _) = simulation.answer(&principal, world, 256);
                assert!(
                    seconds <= 1.1 * plain,
                    "answer {answer} of {callers} callers: {seconds} against {plain}"
                );
                total += seconds;
            }
            assert!(
                total <= 1.03 * 20.0 * plain,
                "{callers} callers: {}",
                total / (20.0 * plain)
            );
        }
    }
}

#[test]
fn a_source_is_stopped_when_the_text_changes_and_comes_back() {
    let mut simulation = Simulation::new();
    let good = World::GOOD_DRAFTER;
    for _ in 0..4 {
        simulation.answer("a", good, 256);
    }
    for _ in 0..4 {
        simulation.answer("a", World::USELESS_DRAFTER, 256);
    }
    let (_, turns) = simulation.answer("a", World::USELESS_DRAFTER, 256);
    assert!(drafted_turns(&turns) <= 16, "{}", drafted_turns(&turns));

    let mut answers_until_it_helps = 0;
    loop {
        answers_until_it_helps += 1;
        let (seconds, _) = simulation.answer("a", good, 256);
        if seconds < 0.85 * plain_seconds(good, 256) {
            break;
        }
        assert!(answers_until_it_helps < 30, "it was never tried again");
    }
}

#[test]
fn a_plain_step_comes_at_least_every_sixty_four_and_is_plain_for_all() {
    let world = World::GOOD_DRAFTER;
    let mut simulation = Simulation::new();
    let answers: Vec<(RequestId, World)> = (0..4).map(|_| (simulation.begin("a"), world)).collect();
    let mut steps_with_drafts = 0;
    let mut most_in_a_row = 0;
    for _ in 0..1_000 {
        let ran = simulation.step(&answers, false);
        if drafted_turns(&ran.turns) == 0 {
            steps_with_drafts = 0;
        } else {
            steps_with_drafts += 1;
            most_in_a_row = steps_with_drafts.max(most_in_a_row);
        }
    }
    assert_eq!(most_in_a_row, PLAIN_STEP_AFTER);
}

#[test]
fn the_first_step_of_each_number_of_answers_is_plain() {
    let world = World::GOOD_DRAFTER;
    let mut simulation = Simulation::new();
    let first = simulation.begin("a");
    simulation.go_on(first, world, 100);
    let second = simulation.begin("a");
    let ran = simulation.step(&[(first, world), (second, world)], false);
    assert_eq!(drafted_turns(&ran.turns), 0);
}

/// DRM-49: an answer cannot lose its tenth again each time it comes back.
#[test]
fn an_answer_that_was_suspended_goes_on_with_its_account() {
    let mut simulation = Simulation::new();
    let request = simulation.begin("a");
    simulation.go_on(request, World::USELESS_DRAFTER, 100);
    let left_before = simulation.tuner.records.may_still_lose(request);
    let turns_before = simulation.tuner.records.uses(request, DraftSource::Drafter);

    simulation.tuner.begin_answer(request, caller_of("a"));

    assert!(left_before > 0.0);
    let records = &simulation.tuner.records;
    assert_eq!(records.may_still_lose(request), left_before);
    assert_eq!(records.uses(request, DraftSource::Drafter), turns_before);
}

/// DRM-50: the second a prompt part adds must not count against a source.
#[test]
fn steps_that_also_read_a_prompt_do_not_stop_a_source_that_pays() {
    let world = World::GOOD_DRAFTER;
    let mut simulation = Simulation::new();
    let request = simulation.begin("a");
    assert_eq!(
        drafted_turns(&simulation.step(&[(request, world)], true).turns),
        0,
        "nothing was timed yet"
    );
    simulation.go_on(request, world, 100);
    for _ in 0..200 {
        simulation.step(&[(request, world)], true);
    }
    assert!(simulation.tuner.records.uses(request, DraftSource::Drafter));
    let (seconds, _) = simulation.go_on(request, world, 256);
    assert!(seconds < 0.8 * plain_seconds(world, 256));
}

#[test]
fn a_source_that_loses_only_beside_prompts_is_not_used_for_long() {
    let mut simulation = Simulation::new();
    let request = simulation.begin("a");
    simulation.go_on(request, World::GOOD_DRAFTER, 200);
    let useless = World::USELESS_DRAFTER;
    let mut drafted = 0;
    for step in 0..400 {
        let ran = simulation.step(&[(request, useless)], true);
        if step >= 100 {
            drafted += drafted_turns(&ran.turns);
        }
    }
    assert!(drafted <= 24, "{drafted} of 300 steps");
}

#[test]
fn two_principals_do_not_move_each_others_shares() {
    let mut simulation = Simulation::new();
    for _ in 0..4 {
        simulation.answer("lucky", World::GOOD_DRAFTER, 256);
        simulation.answer("unlucky", World::USELESS_DRAFTER, 256);
    }
    let (seconds, _) = simulation.answer("lucky", World::GOOD_DRAFTER, 256);
    assert!(seconds < 0.8 * plain_seconds(World::GOOD_DRAFTER, 256));
    let (_, turns) = simulation.answer("unlucky", World::USELESS_DRAFTER, 256);
    assert!(drafted_turns(&turns) <= 16);
}

/// DRM-43.
#[test]
fn completions_do_not_move_the_chats_of_the_same_principal() {
    let mut simulation = Simulation::new();
    for _ in 0..4 {
        simulation.answer("a", World::GOOD_DRAFTER, 256);
    }
    for _ in 0..30 {
        let request = simulation.begin_kind("a", true);
        simulation.go_on(request, World::USELESS_DRAFTER, 60);
        simulation
            .tuner
            .end_answer(request, AnswerEnding::ReachedItsLength);
    }
    let chat = simulation.begin("a");
    let completion = simulation.begin_kind("a", true);
    assert!(simulation.tuner.records.uses(chat, DraftSource::Drafter));
    assert!(
        !simulation
            .tuner
            .records
            .uses(completion, DraftSource::Drafter)
    );
}

/// DRM-44.
#[test]
fn nothing_of_a_removed_principal_is_left() {
    let mut simulation = Simulation::new();
    let running = simulation.begin("a");
    let world = World::GOOD_DRAFTER;
    simulation.go_on(running, world, 100);
    simulation.answer("b", world, 100);

    simulation.tuner.forget_principal("a");
    simulation.go_on(running, world, 100);
    simulation
        .tuner
        .end_answer(running, AnswerEnding::ReachedItsLength);

    let caller = |principal: &str| DraftCaller {
        principal: principal.to_string(),
        completes_text: false,
    };
    let callers = &simulation.tuner.records.callers;
    assert!(callers.of(&caller("a"), DraftSource::Drafter).is_none());
    assert!(callers.of(&caller("b"), DraftSource::Drafter).is_some());
}

#[test]
fn a_drafter_that_helps_nobody_is_given_up_and_a_useful_one_is_not() {
    let mut simulation = Simulation::new();
    for answer in 0..60 {
        let principal = format!("caller {answer}");
        simulation.answer(&principal, World::USELESS_DRAFTER, 1_000);
    }
    assert!(simulation.tuner.drafter_helps_nobody());

    let mut simulation = Simulation::new();
    for answer in 0..60 {
        let world = if answer % 2 == 0 {
            World::GOOD_DRAFTER
        } else {
            World::USELESS_DRAFTER
        };
        let principal = format!("caller {}", answer % 2);
        simulation.answer(&principal, world, 1_000);
        assert!(!simulation.tuner.drafter_helps_nobody());
    }
}

#[test]
fn only_the_callers_seen_last_are_kept() {
    let mut simulation = Simulation::new();
    for caller in 0..=crate::draft_callers::Callers::MOST {
        simulation.answer(&format!("caller {caller}"), World::GOOD_DRAFTER, 20);
    }
    let of = |principal: &str| {
        let caller = DraftCaller {
            principal: principal.to_string(),
            completes_text: false,
        };
        simulation
            .tuner
            .records
            .callers
            .of(&caller, DraftSource::Drafter)
            .is_some()
    };
    assert!(!of("caller 0"));
    assert!(of("caller 1") && of("caller 64"));
}

#[path = "draft_tuner_fault_tests.rs"]
mod faults;

#[path = "draft_reading_tests.rs"]
mod reading;
