//! Making room in the engine's memory for a load (specs/0162, MST-2 and
//! MST-3).

use crate::errors::ServeError;
use anet_explain::errors::{BudgetError, LoadModelError};

/// Whether unloading other models could let the refused load through. A
/// load larger than the whole budget, or one asking for more threads than
/// the engine has, fails with every other model gone too.
fn room_would_help(refusal: &BudgetError) -> bool {
    matches!(
        refusal,
        BudgetError::MemoryExceeded { requested, limit, .. } if requested <= limit
    )
}

/// Calls `load` until the budget lets it through, freeing something with
/// `free_one` before each further try. `free_one` answers false once it has
/// nothing left to free, and the budget's last refusal is then the answer.
pub(crate) fn load_making_room<T>(
    mut load: impl FnMut() -> Result<T, ServeError>,
    mut free_one: impl FnMut() -> Result<bool, ServeError>,
) -> Result<T, ServeError> {
    loop {
        match load() {
            Err(ServeError::Load(LoadModelError::Budget(refusal))) => {
                if !room_would_help(&refusal) || !free_one()? {
                    return Err(ServeError::Budget(refusal.to_string()));
                }
            }
            outcome => return outcome,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    fn refusal(requested: u64, reserved: u64) -> ServeError {
        ServeError::Load(LoadModelError::Budget(BudgetError::MemoryExceeded {
            purpose: "The language model",
            requested,
            reserved,
            limit: 100,
        }))
    }

    /// Loads `requested` of a budget of 100 while `idle` models hold their
    /// bytes, and answers what is left of them.
    fn load_beside(
        requested: u64,
        busy: u64,
        idle: Vec<u64>,
    ) -> (Result<(), ServeError>, Vec<u64>) {
        let idle = RefCell::new(idle);
        let outcome = load_making_room(
            || {
                let reserved = busy + idle.borrow().iter().sum::<u64>();
                if requested + reserved <= 100 {
                    Ok(())
                } else {
                    Err(refusal(requested, reserved))
                }
            },
            || Ok(idle.borrow_mut().pop().is_some()),
        );
        (outcome, idle.into_inner())
    }

    #[test]
    fn as_many_idle_models_go_as_the_load_needs_and_no_more() {
        let (outcome, left) = load_beside(60, 0, vec![30, 30, 30]);
        assert!(outcome.is_ok());
        assert_eq!(left, [30]);
    }

    #[test]
    fn with_nothing_left_to_free_the_last_refusal_is_the_answer() {
        let (outcome, left) = load_beside(60, 50, vec![30]);
        assert!(left.is_empty());
        let Err(ServeError::Budget(message)) = outcome else {
            panic!("the load was not refused by the budget");
        };
        assert!(message.contains("needs 60 bytes, but 50"), "{message}");
    }

    #[test]
    fn a_load_larger_than_the_budget_frees_nothing() {
        let (outcome, left) = load_beside(101, 0, vec![30, 30]);
        assert!(matches!(outcome, Err(ServeError::Budget(_))));
        assert_eq!(left, [30, 30]);
    }

    #[test]
    fn a_failure_other_than_the_budget_s_is_passed_on_at_once() {
        let tries = Cell::new(0);
        let outcome: Result<(), ServeError> = load_making_room(
            || {
                tries.set(tries.get() + 1);
                Err(ServeError::Engine("the file is damaged".to_string()))
            },
            || panic!("nothing may be freed"),
        );
        assert!(matches!(outcome, Err(ServeError::Engine(_))));
        assert_eq!(tries.get(), 1);
    }
}
