//! States the tuner must not get stuck in, and costs it must not charge to
//! the wrong answer (specs/0174, DRM-16, DRM-17, DRM-53 and DRM-54).

use super::*;
use crate::draft_tries::TriesCost;

impl Simulation {
    /// The target reads a prompt and the drafter reads it along, with no
    /// answer beside them.
    fn read_a_prompt(&mut self, request: RequestId, tokens: u32, seconds_a_token: f64) {
        self.tuner.record(&DraftedStep {
            prompt_parts: &[(request, tokens)],
            target_seconds: 0.01 * f64::from(tokens),
            feeding_seconds: seconds_a_token * f64::from(tokens),
            read_a_prompt: true,
            ..DraftedStep::NOTHING
        });
    }
}

/// Nobody was judged yet, so nothing says that it helps nobody.
#[test]
fn a_drafter_that_pays_is_kept_for_callers_with_one_short_answer_each() {
    let mut simulation = Simulation::new();
    for answer in 0..60 {
        simulation.answer(&format!("caller {answer}"), World::GOOD_DRAFTER, 20);
        assert!(
            !simulation.tuner.drafter_helps_nobody(),
            "freed after answer {answer}"
        );
    }
}

/// The cheaper tries of copying must not take all the room for tries.
#[test]
fn copying_that_never_pays_does_not_keep_the_drafter_from_being_tried() {
    for context_offers_every in [1, 3, 10] {
        let both_useless = World {
            context_share: Some(0.0),
            context_offers_every,
            ..World::USELESS_DRAFTER
        };
        let good_again = World {
            drafter_share: Some(0.75),
            ..both_useless
        };
        let mut simulation = Simulation::new();
        for _ in 0..5 {
            simulation.answer("a", both_useless, 256);
        }
        let plain = plain_seconds(good_again, 256);
        let came_back = (0..60).any(|_| simulation.answer("a", good_again, 256).0 < 0.85 * plain);
        assert!(came_back, "with copies every {context_offers_every} steps");
    }
}

/// A burst whose source has nothing more to offer must not keep others from
/// being tried.
#[test]
fn a_burst_ends_when_its_source_runs_dry() {
    let mut simulation = Simulation::new();
    let both_useless = World {
        context_share: Some(0.0),
        ..World::USELESS_DRAFTER
    };
    for _ in 0..5 {
        simulation.answer("a", both_useless, 256);
    }
    let request = simulation.begin("a");
    for _ in 0..2_000 {
        simulation.step(&[(request, both_useless)], false);
        if simulation.tuner.burst.is_some() {
            break;
        }
    }
    assert!(simulation.tuner.burst.is_some(), "nothing was tried");
    let nothing_to_offer = World {
        context_share: None,
        drafter_share: None,
        ..both_useless
    };
    for _ in 0..Burst::STEPS {
        simulation.step(&[(request, nothing_to_offer)], false);
    }
    assert!(simulation.tuner.burst.is_none());
}

/// A length that looks slow is not chosen, so it has to be timed again.
#[test]
fn held_up_steps_do_not_shorten_the_drafts_for_good() {
    for world in [
        World {
            context_share: Some(0.97),
            ..World::COPIES_WELL
        },
        World {
            drafter_share: Some(0.97),
            ..World::GOOD_DRAFTER
        },
    ] {
        let drafted_after = |held_up: u32| {
            let mut simulation = Simulation::new();
            simulation.long_steps_to_hold_up = held_up;
            let request = simulation.begin("a");
            for _ in 0..4_000 {
                simulation.step(&[(request, world)], false);
            }
            assert_eq!(simulation.long_steps_to_hold_up, 0);
            (0..1_000)
                .map(|_| {
                    let ran = simulation.step(&[(request, world)], false);
                    ran.turns[0].planned.length
                })
                .sum::<u32>()
        };
        let undisturbed = drafted_after(0);
        for held_up in [1, 3] {
            let drafted = drafted_after(held_up);
            assert!(
                f64::from(drafted) > 0.9 * f64::from(undisturbed),
                "{held_up} held up: {drafted} tokens, undisturbed {undisturbed}"
            );
        }
    }
}

/// A step whose answer drafts well while the drafter reads what the target
/// computed, a prompt part of somebody else included.
fn step_with_feeding(
    simulation: &mut Simulation,
    request: RequestId,
    seconds_a_token: f64,
    prompt_part: Option<(RequestId, u32)>,
) -> PlannedDraft {
    let chance = DraftChance {
        request,
        from_context: 0,
        from_drafter: MOST_DRAFTS,
    };
    let planned = simulation.tuner.plan(&[chance], prompt_part.is_some())[0];
    let accepted = planned.length.min(2);
    let prompt_tokens = prompt_part.map_or(0, |(_, tokens)| tokens);
    simulation.tuner.record(&DraftedStep {
        turns: &[DraftedTurn {
            request,
            planned,
            proposed: planned.length,
            drafted: planned.length,
            accepted,
            judging_seconds: 0.0,
        }],
        prompt_parts: prompt_part.as_slice(),
        target_seconds: 0.135 + 0.018 * f64::from(planned.length) + 0.01 * f64::from(prompt_tokens),
        drafting_seconds: 0.027 * f64::from(planned.length),
        feeding_seconds: seconds_a_token * f64::from(1 + planned.length + prompt_tokens),
        read_a_prompt: prompt_part.is_some(),
    });
    planned
}

/// DRM-54: reading a prompt is no reason for its answer, or for one beside
/// it, not to draft.
#[test]
fn reading_a_prompt_holds_no_answer_back() {
    let mut simulation = Simulation::new();
    let request = simulation.begin("a");
    let other = simulation.begin("b");
    for _ in 0..100 {
        step_with_feeding(&mut simulation, request, 0.0004, None);
    }
    let mut with_drafts = 0;
    for _ in 0..200 {
        let part = Some((other, 256));
        let planned = step_with_feeding(&mut simulation, request, 0.0004, part);
        with_drafts += u32::from(planned.length > 0);
    }
    assert_eq!(with_drafts, 200);

    simulation.read_a_prompt(other, 8_000, 0.001);
    let world = World::GOOD_DRAFTER;
    let (seconds, _) = simulation.go_on(other, world, 300);
    let plain = plain_seconds(world, 300);
    assert!(seconds < 0.85 * plain, "{seconds} against {plain}");
}

/// DRM-53: it counts where the drafter is judged as a whole.
#[test]
fn a_drafter_that_never_earns_its_reading_of_prompts_is_given_up() {
    for (prompt_tokens, is_given_up) in [(4_000, true), (100, false)] {
        let mut simulation = Simulation::new();
        for answer in 0..40 {
            let request = simulation.begin(&format!("caller {answer}"));
            simulation.read_a_prompt(request, prompt_tokens, 0.001);
            simulation.go_on(request, World::GOOD_DRAFTER, 20);
            simulation
                .tuner
                .end_answer(request, AnswerEnding::ReachedItsLength);
        }
        assert_eq!(simulation.tuner.drafter_helps_nobody(), is_given_up);
    }
}

/// Its reading takes a larger part of a step the more answers run, which
/// must not cost those it helps the drafter.
#[test]
fn a_drafter_in_use_is_kept_when_several_answers_make_its_reading_dear() {
    let world = World {
        feeding_seconds_a_token: 0.05 * 0.135,
        ..World::GOOD_DRAFTER
    };
    let mut simulation = Simulation::new();
    for _ in 0..4 {
        simulation.answer("a", world, 256);
    }
    let answers: Vec<(RequestId, World)> = (0..4).map(|_| (simulation.begin("a"), world)).collect();
    for _ in 0..400 {
        simulation.step(&answers, false);
    }
    let further: Vec<(RequestId, World)> = (0..4).map(|_| (simulation.begin("b"), world)).collect();
    for _ in 0..400 {
        simulation.step(&further, false);
    }
    assert!(!simulation.tuner.drafter_helps_nobody());
}

/// Short answers earn too little to try a length that looks slow, so its
/// time has to go out of date while nothing is drafted.
#[test]
fn slow_first_passes_do_not_stop_drafting_for_good_where_answers_are_short() {
    let mut simulation = Simulation::new();
    simulation.passes_to_stall = 2;
    simulation.stall_seconds = 1.0;
    for _ in 0..200 {
        simulation.answer("a", World::GOOD_DRAFTER, 30);
    }
    let mut seconds = 0.0;
    for _ in 0..50 {
        seconds += simulation.answer("a", World::GOOD_DRAFTER, 30).0;
    }
    let plain = 50.0 * plain_seconds(World::GOOD_DRAFTER, 30);
    assert!(seconds < 0.9 * plain, "{seconds} against {plain}");
}

/// One pass the machine held up is no loss of the drafter's.
#[test]
fn a_stalled_pass_does_not_free_a_drafter_nobody_is_judged_on_yet() {
    let mut simulation = Simulation::new();
    simulation.passes_before_a_stall = 30;
    simulation.passes_to_stall = 1;
    simulation.stall_seconds = 20.0;
    for answer in 0..60 {
        simulation.answer(&format!("caller {answer}"), World::GOOD_DRAFTER, 20);
        assert!(!simulation.tuner.drafter_helps_nobody(), "{answer}");
    }
    assert_eq!(simulation.passes_to_stall, 0);
}

/// Were it begun, it would keep other answers' sources from being tried
/// and never run.
#[test]
fn no_burst_begins_on_an_answer_whose_drafts_are_too_costly_to_judge() {
    let mut simulation = Simulation::new();
    let world = World {
        context_share: Some(0.0),
        ..World::USELESS_DRAFTER
    };
    for _ in 0..5 {
        simulation.answer("a", world, 256);
    }
    let request = simulation.begin("a");
    simulation.go_on(request, world, 20);
    simulation.tuner.records.note_judging_seconds(request, 60.0);
    for _ in 0..400 {
        simulation.step(&[(request, world)], false);
        assert!(simulation.tuner.burst.is_none());
    }
}

/// Copying has all the room for tries once the drafter is gone.
#[test]
fn a_freed_drafter_leaves_its_room_for_tries() {
    let mut simulation = Simulation::new();
    simulation.answer("a", World::USELESS_DRAFTER, 256);
    let answering_seconds = plain_seconds(World::USELESS_DRAFTER, 256);
    let more_than_half = 0.015 * answering_seconds;
    let source = DraftSource::Context;
    simulation.tuner.ledger = TryLedger::new(true);
    simulation
        .tuner
        .ledger
        .record(answering_seconds, TriesCost::default());
    assert!(!simulation.tuner.ledger.has_room_for(source, more_than_half));
    simulation.tuner.note_drafter_is_gone();
    assert!(simulation.tuner.ledger.has_room_for(source, more_than_half));
}

/// The account of no answer would ever allow a draft beside it.
#[test]
fn a_drafter_whose_reading_alone_takes_a_tenth_is_given_up() {
    for (seconds_a_token, is_given_up) in [(0.12 * 0.135, true), (0.05 * 0.135, false)] {
        let mut simulation = Simulation::new();
        for answer in 0..10 {
            let request = simulation.begin(&format!("caller {answer}"));
            for _ in 0..30 {
                step_with_feeding(&mut simulation, request, seconds_a_token, None);
            }
            simulation
                .tuner
                .end_answer(request, AnswerEnding::ReachedItsLength);
        }
        assert_eq!(simulation.tuner.drafter_helps_nobody(), is_given_up);
    }
}

/// DRM-16 with several answers that come and go, prompt parts beside them
/// and sources that never help.
#[test]
fn no_answer_among_several_loses_more_than_a_tenth() {
    let world = World {
        context_share: Some(0.0),
        ..World::USELESS_DRAFTER
    };
    let mut simulation = Simulation::new();
    let mut running: Vec<(RequestId, World)> = Vec::new();
    let mut spent: BTreeMap<u64, (f64, f64)> = BTreeMap::new();
    for step in 0..6_000 {
        if running.len() < 4 && simulation.unit() < 0.05 {
            running.push((simulation.begin("a"), world));
        }
        if running.len() > 1 && simulation.unit() < 0.01 {
            let (request, _) = running.remove(0);
            simulation
                .tuner
                .end_answer(request, AnswerEnding::ReachedItsLength);
        }
        if running.is_empty() {
            continue;
        }
        let ran = simulation.step(&running, step % 7 == 0);
        let further = running.len() as f64 - 1.0;
        let plain = world.plain_seconds + world.seconds_a_further_token * further;
        for (request, _) in &running {
            let (seconds, plain_seconds) = spent.entry(request.0).or_default();
            *seconds += ran.seconds;
            *plain_seconds += plain;
        }
    }
    for (request, (seconds, plain_seconds)) in spent {
        assert!(
            seconds <= 1.1 * plain_seconds + 0.05,
            "answer {request}: {}",
            seconds / plain_seconds
        );
    }
}

/// DRM-16 also holds where the rules of an answer make its drafts costly to
/// judge, though every one is accepted.
#[test]
fn drafts_that_are_costly_to_judge_cost_at_most_a_tenth() {
    let mut simulation = Simulation::new();
    let request = simulation.begin("a");
    let mut judging_seconds = 0.0;
    let mut steps = 0.0;
    let mut tokens = 0;
    for _ in 0..2_000 {
        let chance = DraftChance {
            request,
            from_context: MOST_DRAFTS,
            from_drafter: 0,
        };
        let planned = simulation.tuner.plan(&[chance], false)[0];
        let judging = if planned.length > 0 { 1.0 } else { 0.0 };
        simulation.tuner.record(&DraftedStep {
            turns: &[DraftedTurn {
                request,
                planned,
                proposed: planned.length,
                drafted: planned.length,
                accepted: planned.length,
                judging_seconds: judging,
            }],
            target_seconds: 0.135,
            ..DraftedStep::NOTHING
        });
        judging_seconds += judging;
        steps += 1.0;
        tokens += 1 + planned.length;
        let seconds = steps * 0.135 + judging_seconds;
        let plain_seconds = 0.135 * f64::from(tokens);
        assert!(
            seconds <= 1.1 * plain_seconds + 1.0,
            "{seconds} against {plain_seconds}"
        );
    }
    assert!(judging_seconds > 1.0);
}

/// A source whose drafts the answer's rules refuse has proposed them, and
/// its pass took its time.
#[test]
fn drafts_cut_to_nothing_count_against_their_source() {
    let mut simulation = Simulation::new();
    let request = simulation.begin("a");
    simulation.go_on(request, World::GOOD_DRAFTER, 100);
    let mut passes = 0;
    for _ in 0..400 {
        let chance = DraftChance {
            request,
            from_context: 0,
            from_drafter: MOST_DRAFTS,
        };
        let planned = simulation.tuner.plan(&[chance], false)[0];
        passes += u32::from(planned.length > 0);
        simulation.tuner.record(&DraftedStep {
            turns: &[DraftedTurn {
                request,
                planned,
                proposed: planned.length,
                drafted: 0,
                accepted: 0,
                judging_seconds: 0.0,
            }],
            target_seconds: 0.135,
            drafting_seconds: 0.027 * f64::from(planned.length),
            ..DraftedStep::NOTHING
        });
    }
    let (of_the_answer, _) = simulation
        .tuner
        .records
        .of_answer(request, DraftSource::Drafter)
        .expect("a record");
    let expected = expected_accepted(&of_the_answer.shares, None, 1);
    assert!(expected[1] < 0.3, "the misses count: {expected:?}");
    assert!(passes < 80, "{passes} passes for nothing");
}
