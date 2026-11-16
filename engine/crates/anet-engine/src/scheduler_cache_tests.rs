//! The scheduler and the prefix cache behind its sequences, over a
//! simulated runtime (specs/0063, PCH-1, PCH-4, SCH-9 and SCH-10).

use crate::scheduler_tests::{Simulation, requests_in, settings, standard};
use crate::scheduler_types::*;

#[test]
fn a_request_starts_after_its_cached_prefix_and_reads_only_the_rest() {
    let mut simulation = Simulation::new(settings(2, 4096));
    simulation.keeper.cached_prefixes.insert(RequestId(0), 60);
    simulation.submit(standard(0, 100, 4));

    let plan = simulation.step().expect("a step");

    assert_eq!(simulation.keeper.started, vec![(RequestId(0), 0)]);
    assert_eq!(plan.entries[0].first_position, 60);
    assert_eq!(plan.entries[0].work, PlannedWork::ReadPrompt { tokens: 40 });
}

#[test]
fn a_wholly_cached_prompt_still_reads_its_last_position_for_the_logits() {
    let mut simulation = Simulation::new(settings(2, 4096));
    simulation.keeper.cached_prefixes.insert(RequestId(0), 100);
    simulation.submit(standard(0, 100, 4));

    let plan = simulation.step().expect("a step");

    assert_eq!(plan.entries[0].first_position, 99);
    assert_eq!(plan.entries[0].work, PlannedWork::ReadPrompt { tokens: 1 });
}

#[test]
fn cached_prefixes_are_evicted_to_admit_a_request() {
    let mut simulation = Simulation::new(settings(2, 200));
    simulation.keeper.cached_cells = 150;
    simulation.submit(standard(0, 100, 4));

    let plan = simulation.step().expect("a step");

    assert_eq!(requests_in(&plan), vec![0]);
    assert_eq!(simulation.keeper.cells_released, 54);
    assert_eq!(simulation.keeper.cached_cells, 96);
}

#[test]
fn cached_prefixes_are_evicted_before_any_request_is_suspended() {
    let mut simulation = Simulation::new(settings(4, 300));
    simulation.keeper.cached_cells = 60;
    simulation.submit(standard(0, 100, 200));
    simulation.submit(standard(1, 100, 30));
    simulation.run_until_idle();

    assert_eq!(simulation.keeper.cells_released, 60);
    assert_eq!(simulation.end_reason(0), Some(EndReason::OutputLimit));
    assert_eq!(simulation.end_reason(1), Some(EndReason::OutputLimit));
    assert!(
        simulation
            .keeper
            .departed
            .iter()
            .all(|(_, _, _, how)| *how == Departure::Ended)
    );
}

#[test]
fn an_ended_request_hands_back_its_sequence_with_everything_it_holds() {
    let mut simulation = Simulation::new(settings(1, 4096));
    simulation.submit(standard(0, 10, 3));
    simulation.run_until_idle();

    assert_eq!(
        simulation.keeper.departed,
        vec![(RequestId(0), 0, 13, Departure::Ended)]
    );
}

fn drafting_settings(context_cells: u32) -> crate::scheduler_types::SchedulerSettings {
    crate::scheduler_types::SchedulerSettings {
        max_draft_tokens: 8,
        ..settings(2, context_cells)
    }
}

/// The draft budget of the only decoding entry of the next plan, after the
/// outcome given for the last one.
fn next_draft_budget(simulation: &mut Simulation, last: Option<EntryOutcome>) -> Option<u32> {
    let plan = simulation
        .scheduler
        .plan_step(simulation.now, &mut simulation.keeper)?;
    let entry = plan.entries[0];
    let outcome = match entry.work {
        PlannedWork::ReadPrompt { tokens } => EntryOutcome::PromptRead { tokens },
        PlannedWork::DecodeNext { .. } => last.unwrap_or(EntryOutcome::Decoded { tokens: 1 }),
    };
    simulation.ended.extend(simulation.scheduler.record_step(
        &plan,
        0.01,
        &[(entry.request, outcome)],
        &mut simulation.keeper,
    ));
    match entry.work {
        PlannedWork::DecodeNext { draft_budget } => Some(draft_budget),
        PlannedWork::ReadPrompt { .. } => None,
    }
}

#[test]
fn drafts_never_carry_an_answer_past_its_token_limit() {
    let mut simulation = Simulation::new(drafting_settings(4096));
    simulation.submit(standard(0, 10, 5));
    assert_eq!(next_draft_budget(&mut simulation, None), None);

    let accepted_two = Some(EntryOutcome::Decoded { tokens: 3 });
    assert_eq!(next_draft_budget(&mut simulation, accepted_two), Some(4));
    let accepted_one = Some(EntryOutcome::Decoded { tokens: 2 });
    assert_eq!(next_draft_budget(&mut simulation, accepted_one), Some(1));

    assert_eq!(simulation.end_reason(0), Some(EndReason::OutputLimit));
    assert_eq!(
        simulation.keeper.departed,
        vec![(RequestId(0), 0, 15, Departure::Ended)]
    );
}

#[test]
fn drafts_take_only_cells_no_request_has_a_claim_on() {
    let mut roomy = Simulation::new(drafting_settings(4096));
    roomy.submit(standard(0, 10, 100));
    next_draft_budget(&mut roomy, None);
    assert_eq!(next_draft_budget(&mut roomy, None), Some(8));

    // 10 prompt cells and 16 reserved for the answer leave 4 of 30 free:
    // one for the next token, three for drafts.
    let mut tight = Simulation::new(drafting_settings(30));
    tight.submit(standard(0, 10, 100));
    next_draft_budget(&mut tight, None);
    assert_eq!(next_draft_budget(&mut tight, None), Some(3));
}

#[test]
fn a_reproducible_request_is_never_given_a_draft_budget() {
    let mut simulation = Simulation::new(drafting_settings(4096));
    simulation.submit(crate::scheduler_types::NewRequest {
        id: RequestId(0),
        class: RequestClass::Exact,
        prompt_tokens: 10,
        output_limit: 100,
    });
    next_draft_budget(&mut simulation, None);
    assert_eq!(next_draft_budget(&mut simulation, None), Some(0));
}

#[test]
fn a_request_alone_in_the_model_reads_its_prompt_in_larger_chunks() {
    let mut simulation = Simulation::new(settings(4, 4096));
    simulation.submit(standard(0, 1000, 4));

    let alone = simulation.step().expect("a step");
    assert_eq!(
        alone.entries[0].work,
        PlannedWork::ReadPrompt { tokens: 512 }
    );

    simulation.submit(standard(1, 10, 4));
    let with_company = simulation.step().expect("a step");
    assert_eq!(
        with_company.entries[0].work,
        PlannedWork::ReadPrompt { tokens: 256 },
        "a second request shortens the chunks again"
    );
}
