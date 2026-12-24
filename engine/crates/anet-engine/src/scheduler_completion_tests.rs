//! Completions beside chats (specs/0172, FIM-12 and FIM-30 to FIM-34).

use std::time::Duration;

use crate::scheduler::Scheduler;
use crate::scheduler_tests::{Simulation, request, requests_in, settings, standard};
use crate::scheduler_types::*;

pub(crate) fn completion(id: u64, prompt_tokens: u32, output_limit: u32) -> NewRequest {
    request(id, RequestClass::Completion, prompt_tokens, output_limit)
}

pub(crate) fn with_completion_sequence(
    sequence_count: u32,
    context_cells: u32,
) -> SchedulerSettings {
    SchedulerSettings {
        has_completion_sequence: true,
        ..settings(sequence_count, context_cells)
    }
}

pub(crate) fn sequence_of(simulation: &Simulation, id: u64) -> Option<u32> {
    simulation
        .keeper
        .started
        .iter()
        .rev()
        .find(|(request, _)| *request == RequestId(id))
        .map(|(_, sequence)| *sequence)
}

pub(crate) fn step_at(simulation: &mut Simulation, milliseconds: u64) -> StepPlan {
    simulation.now = Duration::from_millis(milliseconds);
    simulation.step().expect("a step")
}

#[test]
fn a_completion_runs_on_its_own_sequence_beside_chats_that_fill_the_others() {
    let mut simulation = Simulation::new(with_completion_sequence(2, 4096));
    simulation.submit(standard(0, 10, 50));
    simulation.submit(standard(1, 10, 50));
    simulation.step().expect("the chats start");
    simulation.submit(standard(2, 10, 4));
    simulation.submit(completion(3, 10, 4));
    let plan = simulation.step().expect("a step");
    assert_eq!(requests_in(&plan), vec![0, 1, 3]);
    assert_eq!(sequence_of(&simulation, 3), Some(2));
}

#[test]
fn chats_never_take_the_sequence_of_completions() {
    let mut simulation = Simulation::new(with_completion_sequence(1, 4096));
    simulation.submit(standard(0, 10, 4));
    simulation.submit(standard(1, 10, 4));
    simulation.submit(request(2, RequestClass::Exact, 10, 4));
    simulation.run_until_idle();
    assert!(
        simulation
            .keeper
            .started
            .iter()
            .all(|(_, sequence)| *sequence == 0)
    );
}

#[test]
fn a_second_completion_takes_an_ordinary_sequence_only_while_no_other_request_waits() {
    let mut simulation = Simulation::new(with_completion_sequence(1, 4096));
    simulation.submit(completion(0, 10, 50));
    simulation.submit(completion(1, 10, 2));
    simulation.step().expect("both completions start");
    assert_eq!(sequence_of(&simulation, 1), Some(0));

    let mut simulation = Simulation::new(with_completion_sequence(1, 4096));
    simulation.submit(completion(0, 10, 50));
    simulation.submit(completion(1, 10, 2));
    simulation.submit(standard(2, 10, 50));
    simulation.step().expect("the chat takes its sequence");
    assert_eq!(sequence_of(&simulation, 1), None);
    assert_eq!(sequence_of(&simulation, 2), Some(0));
}

#[test]
fn completions_start_after_exact_requests_and_before_chats() {
    let mut simulation = Simulation::new(settings(1, 4096));
    simulation.submit(standard(0, 10, 1));
    simulation.step().expect("the chat starts");
    simulation.submit(standard(1, 10, 1));
    simulation.submit(completion(2, 10, 1));
    simulation.submit(request(3, RequestClass::Exact, 10, 1));
    simulation.run_until_idle();
    let started: Vec<u64> = simulation
        .keeper
        .started
        .iter()
        .map(|(request, _)| request.0)
        .collect();
    assert_eq!(started, vec![0, 3, 2, 1]);
}

/// FIM-31: an old chat holds a completion back only where it could start but
/// for its cells.
#[test]
fn an_overdue_chat_goes_first_only_where_a_sequence_is_free_for_it() {
    let mut simulation = Simulation::new(with_completion_sequence(1, 4096));
    simulation.submit(standard(0, 10, 500));
    simulation.step().expect("the first chat starts");
    simulation.submit(standard(1, 10, 4));
    simulation.now = Duration::from_secs(40);
    simulation.submit(completion(2, 10, 4));
    let plan = simulation.step().expect("a step");
    assert_eq!(requests_in(&plan), vec![0, 2]);

    let mut simulation = Simulation::new(with_completion_sequence(2, 1000));
    simulation.submit(standard(0, 600, 500));
    simulation.step().expect("the first chat starts");
    simulation.submit(standard(1, 600, 4));
    simulation.now = Duration::from_secs(40);
    simulation.submit(completion(2, 10, 4));
    simulation.step().expect("a step");
    assert_eq!(sequence_of(&simulation, 2), None);
}

#[test]
fn a_chat_older_than_the_waiting_limit_makes_room_and_then_ends_complete() {
    let mut simulation = Simulation::new(with_completion_sequence(1, 1000));
    simulation.submit(standard(0, 700, 100));
    step_at(&mut simulation, 0);
    step_at(&mut simulation, 100);
    step_at(&mut simulation, 200);
    simulation.now = Duration::from_secs(40);
    simulation.submit(completion(1, 400, 4));
    let plan = simulation.step().expect("a step");
    assert_eq!(plan.suspended, vec![RequestId(0)]);
    assert_eq!(requests_in(&plan), vec![1]);
    simulation.run_until_idle();
    assert_eq!(simulation.end_reason(0), Some(EndReason::OutputLimit));
    assert_eq!(simulation.end_reason(1), Some(EndReason::OutputLimit));
    let decoded_for_the_chat = simulation
        .plans
        .iter()
        .flat_map(|plan| &plan.entries)
        .filter(|entry| entry.request == RequestId(0))
        .filter(|entry| matches!(entry.work, PlannedWork::DecodeNext { .. }))
        .count();
    assert_eq!(decoded_for_the_chat, 100);
}

#[test]
fn a_suspended_chat_goes_on_before_the_chats_and_completions_that_wait() {
    let mut simulation = Simulation::new(with_completion_sequence(1, 1000));
    simulation.submit(standard(0, 700, 100));
    step_at(&mut simulation, 0);
    step_at(&mut simulation, 100);
    simulation.submit(completion(1, 400, 2));
    simulation.submit(standard(2, 10, 4));
    simulation.submit(standard(3, 10, 4));
    let plan = step_at(&mut simulation, 200);
    assert_eq!(plan.suspended, vec![RequestId(0)]);
    assert_eq!(
        requests_in(&plan),
        vec![1],
        "no chat takes the kept sequence"
    );
    simulation.submit(completion(4, 400, 2));
    while simulation.end_reason(1).is_none() {
        simulation.step().expect("a step");
        assert_eq!(sequence_of(&simulation, 2), None);
    }
    let plan = simulation.step().expect("a step");
    assert_eq!(requests_in(&plan), vec![0]);
    assert_eq!(sequence_of(&simulation, 4), None);
}

#[test]
fn completions_without_a_pause_let_the_chat_compute_two_seconds_between_them() {
    const STEP_MILLISECONDS: u64 = 100;
    let mut simulation = Simulation::new(with_completion_sequence(1, 1000));
    simulation.submit(standard(0, 600, 380));
    step_at(&mut simulation, 0);
    step_at(&mut simulation, 100);
    let mut next_completion = 1;
    simulation.submit(completion(next_completion, 400, 3));
    let mut chat_steps_between = Vec::new();
    let mut chat_steps = 0;
    for step in 2..600 {
        let plan = step_at(&mut simulation, step * STEP_MILLISECONDS);
        if plan.suspended.contains(&RequestId(0)) {
            chat_steps_between.push(chat_steps);
            chat_steps = 0;
        }
        if requests_in(&plan).contains(&0) {
            chat_steps += 1;
        }
        if simulation.end_reason(next_completion).is_some() {
            next_completion += 1;
            simulation.submit(completion(next_completion, 400, 3));
        }
    }
    assert!(chat_steps_between.len() > 10, "{chat_steps_between:?}");
    assert!(
        chat_steps_between[1..].iter().all(|steps| *steps >= 20),
        "{chat_steps_between:?}"
    );
}

#[test]
fn the_wait_for_a_completion_does_not_make_a_chat_overdue() {
    let mut simulation = Simulation::new(with_completion_sequence(1, 1000));
    simulation.submit(standard(0, 700, 100));
    step_at(&mut simulation, 0);
    step_at(&mut simulation, 100);
    simulation.submit(completion(1, 400, 2));
    step_at(&mut simulation, 200);
    simulation.now = Duration::from_secs(60);
    while simulation.end_reason(1).is_none() {
        simulation.step().expect("a step");
    }
    simulation.submit(request(2, RequestClass::Exact, 10, 4));
    let plan = simulation.step().expect("a step");
    assert_eq!(
        requests_in(&plan),
        vec![2],
        "an exact request still goes first"
    );
}

#[test]
fn a_chat_whose_state_cannot_be_kept_is_not_suspended() {
    let mut simulation = Simulation::new(with_completion_sequence(1, 1000));
    simulation.keeper.keeps_nothing = true;
    simulation.submit(standard(0, 700, 20));
    simulation.step().expect("the chat starts");
    simulation.submit(completion(1, 400, 2));
    simulation.run_until_idle();
    assert!(
        simulation
            .plans
            .iter()
            .all(|plan| plan.suspended.is_empty())
    );
    assert_eq!(simulation.end_reason(0), Some(EndReason::OutputLimit));
    assert_eq!(simulation.end_reason(1), Some(EndReason::OutputLimit));
}

#[test]
fn nobody_is_suspended_where_the_completion_would_still_not_fit() {
    let mut simulation = Simulation::new(with_completion_sequence(2, 1000));
    simulation.submit(request(0, RequestClass::Exact, 500, 50));
    simulation.submit(standard(1, 100, 50));
    simulation.step().expect("both start");
    simulation.submit(completion(2, 600, 2));
    let plan = simulation.step().expect("a step");
    assert!(plan.suspended.is_empty());
    assert_eq!(sequence_of(&simulation, 2), None);
}

#[test]
fn a_completion_is_never_suspended_for_a_chat() {
    let mut simulation = Simulation::new(with_completion_sequence(1, 200));
    simulation.submit(completion(0, 80, 60));
    simulation.submit(standard(1, 80, 60));
    simulation.run_until_idle();
    assert!(
        simulation
            .plans
            .iter()
            .all(|plan| !plan.suspended.contains(&RequestId(0)))
    );
    assert_eq!(simulation.end_reason(0), Some(EndReason::OutputLimit));
    assert_eq!(simulation.end_reason(1), Some(EndReason::OutputLimit));
}

fn prompt_tokens_of(plan: &StepPlan, id: u64) -> u32 {
    plan.entries
        .iter()
        .filter(|entry| entry.request == RequestId(id))
        .map(|entry| match entry.work {
            PlannedWork::ReadPrompt { tokens } => tokens,
            PlannedWork::DecodeNext { .. } => 0,
        })
        .sum()
}

#[test]
fn chats_read_short_pieces_while_a_completion_waits_or_runs() {
    let mut simulation = Simulation::new(with_completion_sequence(2, 8192));
    simulation.submit(standard(0, 2000, 4));
    simulation.submit(standard(1, 2000, 4));
    let alone = simulation.step().expect("a step");
    assert_eq!(prompt_tokens_of(&alone, 0), 512);
    simulation.submit(completion(2, 100, 1));
    let beside = simulation.step().expect("a step");
    assert_eq!(prompt_tokens_of(&beside, 2), 100);
    assert_eq!(prompt_tokens_of(&beside, 0), 128);
    assert_eq!(prompt_tokens_of(&beside, 1), 0);
    simulation.step().expect("the completion ends");
    let after = simulation.step().expect("a step");
    assert_eq!(prompt_tokens_of(&after, 0), 512);
}

#[test]
fn chats_read_short_pieces_while_another_model_has_a_completion() {
    let mut simulation = Simulation::new(settings(2, 8192));
    simulation.submit(standard(0, 2000, 4));
    simulation.scheduler.note_completions_of_other_models(true);
    let beside = simulation.step().expect("a step");
    assert_eq!(prompt_tokens_of(&beside, 0), 128);
    simulation.scheduler.note_completions_of_other_models(false);
    let after = simulation.step().expect("a step");
    assert_eq!(prompt_tokens_of(&after, 0), 512);
}

#[test]
fn a_completion_without_an_answer_ends_once_its_prompt_is_read() {
    let mut simulation = Simulation::new(with_completion_sequence(1, 4096));
    simulation.submit(completion(0, 700, 0));
    simulation.run_until_idle();
    assert_eq!(simulation.end_reason(0), Some(EndReason::OutputLimit));
    assert_eq!(
        simulation.keeper.departed,
        vec![(RequestId(0), 1, 700, Departure::Ended)]
    );
}

#[test]
fn only_a_completion_may_ask_for_no_answer() {
    let mut scheduler = Scheduler::new(settings(1, 4096));
    assert_eq!(
        scheduler.submit(standard(0, 10, 0), Duration::ZERO),
        Err(SubmitError::NoOutputAllowed)
    );
}
