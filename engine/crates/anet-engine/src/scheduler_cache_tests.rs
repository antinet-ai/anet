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
