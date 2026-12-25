//! Where a request stops on the way through its prompt so that a later one
//! can start there (specs/0176, RDO-2, RDO-5 and RDO-12).

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum StopPurpose {
    /// The sequence's whole state is stored.
    StoreState,
    /// The part of its state that cannot be cut is saved.
    TakeSavePoint,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Stop {
    pub(crate) position: u32,
    pub(crate) purpose: StopPurpose,
}

/// The stops still ahead, the nearest first.
#[derive(Debug, Default)]
pub(crate) struct StopsOnTheWay {
    ahead: Vec<Stop>,
}

impl StopsOnTheWay {
    pub(crate) fn new(states: impl IntoIterator<Item = u32>, save_point: Option<u32>) -> Self {
        let states = states.into_iter().map(|position| Stop {
            position,
            purpose: StopPurpose::StoreState,
        });
        let save_point = save_point.map(|position| Stop {
            position,
            purpose: StopPurpose::TakeSavePoint,
        });
        let mut ahead: Vec<Stop> = states.chain(save_point).collect();
        ahead.sort_unstable();
        ahead.dedup();
        Self { ahead }
    }

    /// The next stop from `first_position` on and before `end_position`,
    /// taken out. A stop before `first_position` was passed inside a
    /// medium, which is read whole, and is dropped.
    pub(crate) fn take_next(&mut self, first_position: u32, end_position: u32) -> Option<Stop> {
        self.ahead.retain(|stop| stop.position >= first_position);
        let next = *self.ahead.first()?;
        (next.position < end_position).then(|| self.ahead.remove(0))
    }

    pub(crate) fn clear(&mut self) {
        self.ahead.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn taken(stops: &mut StopsOnTheWay, first: u32, end: u32) -> Vec<(u32, StopPurpose)> {
        std::iter::from_fn(|| stops.take_next(first, end))
            .map(|stop| (stop.position, stop.purpose))
            .collect()
    }

    #[test]
    fn stops_are_taken_in_the_order_of_their_positions() {
        let mut stops = StopsOnTheWay::new([900, 100], Some(500));
        assert_eq!(
            taken(&mut stops, 0, 1000),
            vec![
                (100, StopPurpose::StoreState),
                (500, StopPurpose::TakeSavePoint),
                (900, StopPurpose::StoreState),
            ]
        );
    }

    #[test]
    fn a_stop_waits_for_the_step_that_reaches_past_it() {
        let mut stops = StopsOnTheWay::new([512], None);
        assert!(taken(&mut stops, 0, 512).is_empty());
        assert_eq!(
            taken(&mut stops, 512, 600),
            vec![(512, StopPurpose::StoreState)]
        );
    }

    #[test]
    fn a_state_and_a_save_point_at_one_position_are_both_taken_and_a_state_once() {
        let mut stops = StopsOnTheWay::new([40, 40], Some(40));
        assert_eq!(
            taken(&mut stops, 0, 100),
            vec![
                (40, StopPurpose::StoreState),
                (40, StopPurpose::TakeSavePoint),
            ]
        );
    }

    #[test]
    fn a_stop_inside_a_medium_is_passed() {
        let mut stops = StopsOnTheWay::new([50], Some(300));
        assert_eq!(
            taken(&mut stops, 200, 400),
            vec![(300, StopPurpose::TakeSavePoint)]
        );
    }
}
