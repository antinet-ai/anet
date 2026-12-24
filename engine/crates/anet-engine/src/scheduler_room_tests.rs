//! How requests make room for one another beside completions (specs/0172,
//! FIM-31 to FIM-33).

use std::time::Duration;

use crate::scheduler_completion_tests::{
    completion, sequence_of, step_at, with_completion_sequence,
};
use crate::scheduler_tests::{Simulation, request, requests_in, standard};
use crate::scheduler_types::*;

fn decoded_for(simulation: &Simulation, id: u64) -> usize {
    simulation
        .plans
        .iter()
        .flat_map(|plan| &plan.entries)
        .filter(|entry| entry.request == RequestId(id))
        .filter(|entry| matches!(entry.work, PlannedWork::DecodeNext { .. }))
        .count()
}

fn departures_of(simulation: &Simulation, id: u64) -> Vec<Departure> {
    simulation
        .keeper
        .departed
        .iter()
        .filter(|(request, ..)| *request == RequestId(id))
        .map(|(.., how)| *how)
        .collect()
}

/// With an output reserve of 10 cells, so that answers outgrow it.
fn with_small_reserve(sequence_count: u32, context_cells: u32) -> SchedulerSettings {
    SchedulerSettings {
        output_reserve_cells: 10,
        ..with_completion_sequence(sequence_count, context_cells)
    }
}

#[test]
fn a_chat_waits_for_a_completion_that_outgrows_its_reserve_and_then_goes_on() {
    let mut simulation = Simulation::new(with_small_reserve(1, 200));
    simulation.submit(standard(0, 80, 60));
    simulation.submit(completion(1, 80, 60));
    simulation.run_until_idle();
    assert_eq!(
        departures_of(&simulation, 0),
        vec![Departure::MadeRoom, Departure::Ended]
    );
    for (id, tokens) in [(0, 60), (1, 60)] {
        assert_eq!(simulation.end_reason(id), Some(EndReason::OutputLimit));
        assert_eq!(decoded_for(&simulation, id), tokens);
    }
}

#[test]
fn what_cannot_be_moved_pauses_until_the_completion_ends_and_loses_nothing() {
    for class in [RequestClass::Standard, RequestClass::Exact] {
        let mut simulation = Simulation::new(with_small_reserve(1, 200));
        simulation.keeper.keeps_nothing = true;
        simulation.submit(request(0, class, 80, 100));
        while decoded_for(&simulation, 0) < 20 {
            simulation.step().expect("a step");
        }
        simulation.submit(completion(1, 80, 10));
        simulation.run_until_idle();
        assert_eq!(departures_of(&simulation, 0), vec![Departure::Ended]);
        for (id, tokens) in [(0, 100), (1, 10)] {
            assert_eq!(simulation.end_reason(id), Some(EndReason::OutputLimit));
            assert_eq!(decoded_for(&simulation, id), tokens);
        }
    }
}

/// Completions one after another do not keep a request that lacks a cell
/// from going on.
#[test]
fn a_paused_request_gets_room_before_the_next_completion_starts() {
    let mut simulation = Simulation::new(with_small_reserve(1, 200));
    simulation.submit(request(0, RequestClass::Exact, 80, 100));
    let mut next_completion = 1;
    simulation.submit(completion(next_completion, 80, 25));
    for _ in 0..1000 {
        simulation.step().expect("a step");
        if simulation.end_reason(0).is_some() {
            break;
        }
        if simulation.end_reason(next_completion).is_some() {
            next_completion += 1;
            simulation.submit(completion(next_completion, 80, 25));
        }
    }
    assert_eq!(simulation.end_reason(0), Some(EndReason::OutputLimit));
}

#[test]
fn of_two_completions_that_fill_the_context_only_one_ends_early() {
    let mut simulation = Simulation::new(with_small_reserve(1, 200));
    simulation.submit(completion(0, 80, 60));
    simulation.submit(completion(1, 80, 60));
    simulation.run_until_idle();
    assert_eq!(simulation.end_reason(0), Some(EndReason::OutputLimit));
    assert_eq!(simulation.end_reason(1), Some(EndReason::ContextFull));
    assert!(decoded_for(&simulation, 1) >= 10);

    let mut simulation = Simulation::new(with_small_reserve(1, 200));
    simulation.submit(completion(0, 80, 60));
    for _ in 0..20 {
        simulation.step().expect("a step");
    }
    simulation.submit(completion(1, 80, 10));
    simulation.run_until_idle();
    assert_eq!(simulation.end_reason(1), Some(EndReason::OutputLimit));

    let mut simulation = Simulation::new(with_small_reserve(1, 200));
    simulation.submit(completion(0, 80, 60));
    while decoded_for(&simulation, 0) < 25 {
        simulation.step().expect("a step");
    }
    simulation.submit(completion(1, 80, 10));
    simulation.run_until_idle();
    for id in [0, 1] {
        assert_eq!(simulation.end_reason(id), Some(EndReason::OutputLimit));
    }
}

/// One chat has grown while the other was suspended, and holds the cells
/// that one needs.
#[test]
fn completions_do_not_wait_for_a_suspended_chat_that_another_chat_keeps_out() {
    let mut simulation = Simulation::new(with_small_reserve(2, 371));
    simulation.submit(standard(0, 150, 200));
    while decoded_for(&simulation, 0) < 20 {
        simulation.step().expect("a step");
    }
    simulation.submit(standard(1, 150, 60));
    while decoded_for(&simulation, 1) < 20 {
        simulation.step().expect("a step");
    }
    simulation.submit(completion(2, 80, 10));
    let plan = simulation.step().expect("a step");
    assert_eq!(plan.suspended, vec![RequestId(1)]);
    while simulation.end_reason(2).is_none() {
        simulation.step().expect("a step");
    }
    let plan = simulation.step().expect("a step");
    assert_eq!(requests_in(&plan), vec![0], "the other chat does not fit");

    simulation.submit(completion(3, 80, 10));
    let plan = simulation.step().expect("a step");
    assert!(requests_in(&plan).contains(&3), "{plan:?}");
    simulation.run_until_idle();
    for (id, tokens) in [(0, 200), (1, 60), (2, 10), (3, 10)] {
        assert_eq!(simulation.end_reason(id), Some(EndReason::OutputLimit));
        assert_eq!(decoded_for(&simulation, id), tokens);
    }
}

#[test]
fn a_chat_that_fits_beside_a_suspended_one_starts_at_once() {
    let mut simulation = Simulation::new(with_completion_sequence(2, 1000));
    simulation.submit(standard(0, 700, 100));
    simulation.step().expect("the chat starts");
    simulation.submit(completion(1, 400, 4));
    let plan = simulation.step().expect("a step");
    assert_eq!(plan.suspended, vec![RequestId(0)]);
    simulation.submit(standard(2, 100, 50));
    let plan = simulation.step().expect("a step");
    assert_eq!(requests_in(&plan), vec![1, 2]);
    while simulation.end_reason(1).is_none() {
        simulation.step().expect("a step");
    }
    let plan = simulation.step().expect("a step");
    assert_eq!(requests_in(&plan), vec![2, 0]);
}

#[test]
fn no_later_chat_takes_the_cells_of_a_suspended_one() {
    let mut simulation = Simulation::new(with_completion_sequence(2, 1000));
    simulation.submit(standard(0, 700, 100));
    simulation.step().expect("the chat starts");
    simulation.submit(completion(1, 400, 4));
    let plan = simulation.step().expect("a step");
    assert_eq!(plan.suspended, vec![RequestId(0)]);
    simulation.submit(standard(2, 300, 200));
    while simulation.end_reason(1).is_none() {
        simulation.step().expect("a step");
        assert_eq!(sequence_of(&simulation, 2), None);
    }
    let plan = simulation.step().expect("a step");
    assert_eq!(requests_in(&plan), vec![0]);
    simulation.run_until_idle();
    assert_eq!(simulation.end_reason(2), Some(EndReason::OutputLimit));
}

#[test]
fn an_overdue_chat_that_fits_computes_before_a_completion_suspends_it() {
    let mut simulation = Simulation::new(with_completion_sequence(1, 1000));
    simulation.submit(standard(0, 700, 100));
    simulation.now = Duration::from_secs(40);
    simulation.submit(completion(1, 400, 4));
    let plan = simulation.step().expect("a step");
    assert_eq!(requests_in(&plan), vec![0]);
    assert!(plan.suspended.is_empty());
    let plan = step_at(&mut simulation, 41_000);
    assert_eq!(requests_in(&plan), vec![0]);
    let plan = step_at(&mut simulation, 42_500);
    assert_eq!(plan.suspended, vec![RequestId(0)]);
    assert_eq!(requests_in(&plan), vec![1]);
}

/// Whatever arrives together, every request that may not be cut short gets
/// its whole answer and the scheduler never stands still.
#[test]
fn mixed_requests_all_end_and_only_completions_past_their_reserve_end_early() {
    let mut state = 0x9e37_79b9_u64;
    let mut below = |limit: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 33) % limit
    };
    for round in 0..300 {
        let mut simulation = Simulation::new(with_small_reserve(1 + below(3) as u32, 200));
        simulation.keeper.keeps_nothing = below(2) == 0;
        let mut submitted = Vec::new();
        // Two of them may fill the context, and then both end (SCH-10).
        let mut has_exact = false;
        let mut milliseconds = 0;
        for step in 0..20_000 {
            if submitted.len() < 12 && simulation.scheduler.waiting_count() < 8 && below(6) == 0 {
                let class = [
                    RequestClass::Standard,
                    RequestClass::Completion,
                    RequestClass::Exact,
                ][below(if has_exact { 2 } else { 3 }) as usize];
                has_exact |= class == RequestClass::Exact;
                let id = submitted.len() as u64;
                let output = 1 + below(100) as u32;
                simulation.submit(request(id, class, 1 + below(90) as u32, output));
                submitted.push((id, class, output));
            }
            milliseconds += below(400);
            simulation.now = Duration::from_millis(milliseconds);
            let idle = simulation.step().is_none();
            if idle && submitted.len() == 12 {
                break;
            }
            assert!(step < 19_999, "round {round} does not end");
        }
        for (id, class, output) in submitted {
            let reason = simulation.end_reason(id);
            if class == RequestClass::Completion && reason == Some(EndReason::ContextFull) {
                assert!(decoded_for(&simulation, id) >= output.min(10) as usize);
            } else {
                assert_eq!(
                    reason,
                    Some(EndReason::OutputLimit),
                    "round {round}, {class:?}"
                );
                assert_eq!(decoded_for(&simulation, id), output as usize);
            }
        }
    }
}
