//! How requests that end before their answer does leave the scheduler
//! (specs/0063, SCH-11; specs/0172, FIM-25, FIM-27 and FIM-28).

use crate::scheduler_tests::{Simulation, requests_in, settings, standard};
use crate::scheduler_types::{Departure, RequestId};

const LEAVING: RequestId = RequestId(0);

/// The prompt is longer than one step reads, so the request is left in the
/// middle of it.
#[test]
fn an_abandoned_request_leaves_at_once_with_the_positions_it_read() {
    let mut simulation = Simulation::new(settings(1, 4096));
    simulation.submit(standard(0, 2000, 100));
    simulation.submit(standard(1, 10, 2));
    let first = simulation.step().expect("request 0 reads");
    assert_eq!(requests_in(&first), vec![0]);
    let sequence = first.entries[0].sequence;

    assert!(
        simulation
            .scheduler
            .abandon_request(LEAVING, &mut simulation.keeper)
    );

    assert_eq!(
        simulation.keeper.departed,
        vec![(LEAVING, sequence, 512, Departure::Abandoned)]
    );
    let next = simulation.step().expect("a step");
    assert_eq!(requests_in(&next), vec![1]);
    assert_eq!(next.entries[0].sequence, sequence);
    assert!(
        !simulation
            .scheduler
            .abandon_request(LEAVING, &mut simulation.keeper)
    );
}

#[test]
fn an_abandoned_waiting_request_never_runs_and_leaves_no_sequence() {
    let mut simulation = Simulation::new(settings(1, 4096));
    simulation.submit(standard(1, 10, 2));
    simulation.step().expect("request 1 runs");
    simulation.submit(standard(0, 10, 2));

    assert!(
        simulation
            .scheduler
            .abandon_request(LEAVING, &mut simulation.keeper)
    );

    assert!(simulation.keeper.departed.is_empty());
    simulation.run_until_idle();
    assert!(
        simulation
            .plans
            .iter()
            .all(|plan| !requests_in(plan).contains(&LEAVING.0))
    );
}
