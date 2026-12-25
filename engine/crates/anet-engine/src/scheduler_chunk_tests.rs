//! How many prompt tokens one step reads (specs/0117, PRC-1 and PRC-2).

use crate::scheduler_tests::{Simulation, request, settings, standard};
use crate::scheduler_types::*;

const CHUNK_BESIDE_ANSWERS: u32 = 256;
const CHUNK_WITHOUT_ANSWERS: u32 = 512;

fn prompt_tokens_read_in(plan: &StepPlan) -> u32 {
    plan.entries
        .iter()
        .map(|entry| match entry.work {
            PlannedWork::ReadPrompt { tokens } => tokens,
            PlannedWork::DecodeNext { .. } => 0,
        })
        .sum()
}

fn decoding_requests_in(plan: &StepPlan) -> usize {
    plan.entries
        .iter()
        .filter(|entry| matches!(entry.work, PlannedWork::DecodeNext { .. }))
        .count()
}

#[test]
fn the_test_settings_tell_the_two_chunk_sizes_apart() {
    let settings = settings(4, 8192);
    assert_eq!(settings.prompt_chunk_beside_answers, CHUNK_BESIDE_ANSWERS);
    assert_eq!(settings.prompt_chunk_without_answers, CHUNK_WITHOUT_ANSWERS);
}

#[test]
fn a_request_alone_in_the_model_reads_at_the_runtime_size() {
    let mut simulation = Simulation::new(settings(4, 8192));
    simulation.submit(standard(0, 1000, 4));

    let alone = simulation.step().expect("a step");
    assert_eq!(
        alone.entries[0].work,
        PlannedWork::ReadPrompt {
            tokens: CHUNK_WITHOUT_ANSWERS
        }
    );
}

#[test]
fn requests_admitted_together_read_at_the_runtime_size_until_one_decodes() {
    let mut simulation = Simulation::new(settings(4, 8192));
    for id in 0..4 {
        simulation.submit(standard(id, 1000, 4));
    }

    for step in 0..2 {
        let plan = simulation.step().expect("a step");
        assert_eq!(decoding_requests_in(&plan), 0, "step {step}: {plan:?}");
        assert_eq!(
            prompt_tokens_read_in(&plan),
            CHUNK_WITHOUT_ANSWERS,
            "step {step}: {plan:?}"
        );
    }

    let beside_the_first_answer = simulation.step().expect("a step");
    assert_eq!(decoding_requests_in(&beside_the_first_answer), 1);
    assert_eq!(
        prompt_tokens_read_in(&beside_the_first_answer),
        CHUNK_BESIDE_ANSWERS,
        "the first request's 1,000 tokens are read, so it decodes: {beside_the_first_answer:?}"
    );
}

#[test]
fn beside_a_decoding_request_the_chunk_is_the_site_setting_at_every_depth() {
    const LONG_PROMPT: u32 = 3_500;
    let mut simulation = Simulation::new(settings(2, 8192));
    simulation.submit(standard(0, 10, 4000));
    simulation.step().expect("the short prompt is read");
    simulation.submit(standard(1, LONG_PROMPT, 4));

    let mut chunks = Vec::new();
    while chunks.iter().map(|(_, tokens)| tokens).sum::<u32>() < LONG_PROMPT {
        let plan = simulation.step().expect("a step");
        assert_eq!(
            decoding_requests_in(&plan),
            1,
            "the answer got no token: {plan:?}"
        );
        let reading = plan
            .entries
            .iter()
            .find(|entry| entry.request == RequestId(1))
            .expect("the long prompt is read in every step");
        chunks.push((reading.first_position, prompt_tokens_read_in(&plan)));
    }

    let whole_chunks = LONG_PROMPT / CHUNK_BESIDE_ANSWERS;
    let mut expected: Vec<(u32, u32)> = (0..whole_chunks)
        .map(|chunk| (chunk * CHUNK_BESIDE_ANSWERS, CHUNK_BESIDE_ANSWERS))
        .collect();
    expected.push((
        whole_chunks * CHUNK_BESIDE_ANSWERS,
        LONG_PROMPT % CHUNK_BESIDE_ANSWERS,
    ));
    assert_eq!(chunks, expected);
}

#[test]
fn an_exact_request_reads_its_prompt_by_the_same_rule() {
    let mut alone = Simulation::new(settings(2, 8192));
    alone.submit(request(0, RequestClass::Exact, 1000, 4));
    let plan = alone.step().expect("a step");
    assert_eq!(prompt_tokens_read_in(&plan), CHUNK_WITHOUT_ANSWERS);

    let mut beside_an_answer = Simulation::new(settings(2, 8192));
    beside_an_answer.submit(standard(0, 10, 64));
    beside_an_answer.step().expect("the short prompt is read");
    beside_an_answer.submit(request(1, RequestClass::Exact, 1000, 4));
    let plan = beside_an_answer.step().expect("a step");
    assert_eq!(plan.entries.len(), 1, "an exact request shared a step");
    assert_eq!(plan.entries[0].request, RequestId(1));
    assert_eq!(prompt_tokens_read_in(&plan), CHUNK_BESIDE_ANSWERS);
}

/// specs/0174, DRM-42: a drafter reads what the prompts of the step leave of
/// its limit.
#[test]
fn a_drafter_reads_what_the_prompts_leave_of_the_step() {
    let mut simulation = Simulation::new(settings(2, 8192));
    simulation.submit(standard(0, 10, 400));
    simulation.step().expect("the short prompt is read");
    let alone = simulation.step().expect("a step");
    assert_eq!(alone.most_drafter_reading, CHUNK_BESIDE_ANSWERS);

    simulation.submit(standard(1, CHUNK_BESIDE_ANSWERS + 100, 4));
    let beside_a_whole_chunk = simulation.step().expect("a step");
    assert_eq!(beside_a_whole_chunk.most_drafter_reading, 0);
    let beside_the_rest = simulation.step().expect("a step");
    assert_eq!(
        beside_the_rest.most_drafter_reading,
        CHUNK_BESIDE_ANSWERS - 100
    );
}

#[test]
fn a_drafter_reads_short_pieces_while_another_model_has_a_completion() {
    let mut simulation = Simulation::new(settings(1, 8192));
    simulation.submit(standard(0, 10, 400));
    simulation.step().expect("the short prompt is read");
    simulation.scheduler.note_completions_of_other_models(true);
    let beside = simulation.step().expect("a step");
    assert_eq!(beside.most_drafter_reading, 128);
}
