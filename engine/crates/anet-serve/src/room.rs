//! Making room in the engine's memory for a load (specs/0162, MST-2 and
//! MST-3; specs/0174, DRM-24).

use crate::errors::ServeError;
use anet_explain::errors::{BudgetError, LoadModelError, MemoryError};

/// What a refused load needs that others hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Lacking {
    /// The bytes the budget would have to have free.
    Budget { bytes: u64 },
    /// Memory on the graphics card.
    Card,
}

impl Lacking {
    /// `None` where no other model's memory would let the load through: one
    /// larger than the whole budget, or one asking for more threads than the
    /// engine has.
    fn of(refusal: &BudgetError) -> Option<Self> {
        match refusal {
            BudgetError::MemoryExceeded {
                requested, limit, ..
            } if requested <= limit => Some(Self::Budget { bytes: *requested }),
            _ => None,
        }
    }
}

fn is_for_a_full_card(refusal: &ServeError) -> bool {
    match refusal {
        ServeError::MemoryRefusal { refusal, .. } => is_for_a_full_card(refusal),
        ServeError::Load(LoadModelError::Memory(refusal)) => matches!(
            refusal,
            MemoryError::InsufficientGpuMemory { .. }
                | MemoryError::CardTooSmallForNonExperts { .. }
        ),
        _ => false,
    }
}

/// Which memory a load was refused for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LacksMemory {
    InTheBudget,
    OnTheCard,
}

/// Whether a shorter context could let a refused load through. On a card a
/// context that could not be made comes back as a failure of the worker,
/// which names no cause a program can read (specs/0182, RFW-3).
pub(crate) fn lacks_memory(refusal: &ServeError, on_a_card: bool) -> Option<LacksMemory> {
    match refusal {
        ServeError::MemoryRefusal { refusal, .. } => lacks_memory(refusal, on_a_card),
        ServeError::Budget(_) | ServeError::Load(LoadModelError::Budget(_)) => {
            Some(LacksMemory::InTheBudget)
        }
        ServeError::Worker(_) | ServeError::WorkerLoad(_) if on_a_card => {
            Some(LacksMemory::OnTheCard)
        }
        refusal => is_for_a_full_card(refusal).then_some(LacksMemory::OnTheCard),
    }
}

/// The memory others hold beside a load.
pub(crate) trait HeldMemory {
    fn free_bytes(&self) -> u64;

    fn drafter_bytes(&self) -> u64;

    /// Answers whether there was a drafter to free.
    fn free_drafters(&self) -> bool;

    fn parked_prefix_bytes(&self) -> u64;

    /// Answers whether they held any memory.
    fn release_parked_prefixes(&self) -> bool;

    fn has_idle_model(&self) -> bool;

    /// Answers whether there was one.
    fn unload_one_idle(&self) -> Result<bool, ServeError>;
}

/// Frees what a refused load lacks, first what costs the least to do
/// without: the drafters, without which their models answer all the same
/// (specs/0174, DRM-24), then the prefixes parked for a model that is not
/// loaded (specs/0143, PRK-3), then the model longest idle (specs/0162,
/// MST-2). Drafters stay where even without them nothing could let the load
/// through.
pub(crate) fn free_one(lacking: Lacking, held: &impl HeldMemory) -> Result<bool, ServeError> {
    let bytes = match lacking {
        // No model is unloaded for the card.
        Lacking::Card => return Ok(held.free_drafters()),
        Lacking::Budget { bytes } => bytes,
    };
    // Read before the free bytes, so that what another load frees in
    // between is counted at least once.
    let drafter_bytes = held.drafter_bytes();
    let drafters_are_enough = bytes <= held.free_bytes().saturating_add(drafter_bytes);
    let others_can_go = held.parked_prefix_bytes() > 0 || held.has_idle_model();
    if (drafters_are_enough || others_can_go) && held.free_drafters() {
        return Ok(true);
    }
    Ok(held.release_parked_prefixes() || held.unload_one_idle()?)
}

/// Calls `load` until there is memory for it, freeing something with
/// `free_one` before each further try. `free_one` answers false once it has
/// nothing left to free that would help, and the last refusal is then the
/// answer.
pub(crate) fn load_making_room<T>(
    mut load: impl FnMut() -> Result<T, ServeError>,
    mut free_one: impl FnMut(Lacking) -> Result<bool, ServeError>,
) -> Result<T, ServeError> {
    loop {
        match load() {
            Err(ServeError::Load(LoadModelError::Budget(refusal))) => {
                let has_freed = match Lacking::of(&refusal) {
                    Some(lacking) => free_one(lacking)?,
                    None => false,
                };
                if !has_freed {
                    return Err(ServeError::Budget(refusal.to_string()));
                }
            }
            Err(refusal) if refusal.lacks_room_to_measure().is_some() => {
                let bytes = refusal.lacks_room_to_measure().unwrap_or(0);
                if !free_one(Lacking::Budget { bytes })? {
                    return Err(ServeError::Budget(refusal.to_string()));
                }
            }
            Err(refusal) if is_for_a_full_card(&refusal) => {
                if !free_one(Lacking::Card)? {
                    return Err(refusal);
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

    /// specs/0203, PRJ-17: a load that finds no room to judge its projector
    /// makes it as it does to measure its model.
    #[test]
    fn a_load_makes_room_to_judge_its_projector() {
        use anet_explain::errors::ProjectorError;
        use anet_explain::measure::MeasureError;
        let (tries, freed) = (Cell::new(0), RefCell::new(Vec::new()));
        let loaded = load_making_room(
            || {
                tries.set(tries.get() + 1);
                if tries.get() == 1 {
                    return Err(ServeError::Load(LoadModelError::Projector(
                        ProjectorError::NotJudged(MeasureError::NoRoom {
                            needed_bytes: 70,
                            reason: "full".to_string(),
                        }),
                    )));
                }
                Ok("loaded")
            },
            |lacking| {
                freed.borrow_mut().push(match lacking {
                    Lacking::Budget { bytes } => bytes,
                    Lacking::Card => 0,
                });
                Ok(true)
            },
        );
        assert_eq!(loaded.unwrap(), "loaded");
        assert_eq!(*freed.borrow(), [70]);
    }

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
            |_| Ok(idle.borrow_mut().pop().is_some()),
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
            |_| panic!("nothing may be freed"),
        );
        assert!(matches!(outcome, Err(ServeError::Engine(_))));
        assert_eq!(tries.get(), 1);
    }

    #[test]
    fn a_full_card_is_told_apart_and_its_own_refusal_is_the_answer() {
        let full_card = || {
            ServeError::Load(LoadModelError::Memory(
                MemoryError::CardTooSmallForNonExperts {
                    needed_bytes: 90,
                    free_bytes: 70,
                },
            ))
        };
        let with_a_hint = || ServeError::MemoryRefusal {
            refusal: Box::new(full_card()),
            needs: String::new(),
        };
        for refusal in [&full_card as &dyn Fn() -> ServeError, &with_a_hint] {
            let drafters = Cell::new(1);
            let free_one = |lacking| {
                assert_eq!(lacking, Lacking::Card);
                Ok(drafters.replace(0) > 0)
            };
            let load = || match drafters.get() {
                0 => Ok(()),
                _ => Err(refusal()),
            };
            assert!(load_making_room(load, free_one).is_ok());

            let refused: Result<(), _> = load_making_room(|| Err(refusal()), |_| Ok(false));
            assert_eq!(refused.unwrap_err().to_string(), refusal().to_string());
        }
    }

    #[derive(Default)]
    struct Others {
        free: Cell<u64>,
        drafters: Cell<u64>,
        parked: Cell<u64>,
        idle: RefCell<Vec<u64>>,
        freed: RefCell<Vec<&'static str>>,
    }

    impl Others {
        fn give(&self, name: &'static str, bytes: u64) -> bool {
            if bytes > 0 {
                self.free.set(self.free.get() + bytes);
                self.freed.borrow_mut().push(name);
            }
            bytes > 0
        }

        fn freed_for(self, bytes: u64) -> (bool, Vec<&'static str>) {
            let outcome = load_making_room(
                || match self.free.get() {
                    free if bytes <= free => Ok(()),
                    free => Err(refusal(bytes, 100 - free)),
                },
                |lacking| free_one(lacking, &self),
            );
            (outcome.is_ok(), self.freed.into_inner())
        }
    }

    impl HeldMemory for Others {
        fn free_bytes(&self) -> u64 {
            self.free.get()
        }

        fn drafter_bytes(&self) -> u64 {
            self.drafters.get()
        }

        fn free_drafters(&self) -> bool {
            self.give("drafters", self.drafters.take())
        }

        fn parked_prefix_bytes(&self) -> u64 {
            self.parked.get()
        }

        fn release_parked_prefixes(&self) -> bool {
            self.give("prefixes", self.parked.take())
        }

        fn has_idle_model(&self) -> bool {
            !self.idle.borrow().is_empty()
        }

        fn unload_one_idle(&self) -> Result<bool, ServeError> {
            let idle = self.idle.borrow_mut().pop();
            Ok(idle.is_some_and(|bytes| self.give("idle model", bytes)))
        }
    }

    fn others(drafters: u64, parked: u64, idle: Vec<u64>) -> Others {
        Others {
            free: Cell::new(10),
            drafters: Cell::new(drafters),
            parked: Cell::new(parked),
            idle: RefCell::new(idle),
            freed: RefCell::default(),
        }
    }

    /// DRM-24 (specs/0174), PRK-3 (specs/0143) and MST-2.
    #[test]
    fn drafters_go_first_then_parked_prefixes_then_idle_models() {
        let all = || others(20, 10, vec![30, 20]);
        assert_eq!(all().freed_for(10), (true, vec![]));
        assert_eq!(all().freed_for(30), (true, vec!["drafters"]));
        assert_eq!(all().freed_for(40), (true, vec!["drafters", "prefixes"]));
        assert_eq!(
            all().freed_for(60),
            (true, vec!["drafters", "prefixes", "idle model"])
        );
    }

    /// MST-2 takes no model away for the card.
    #[test]
    fn a_full_card_frees_the_drafters_and_nothing_else() {
        let held = others(20, 10, vec![30]);
        assert!(free_one(Lacking::Card, &held).unwrap());
        assert!(!free_one(Lacking::Card, &held).unwrap());
        assert_eq!(held.freed.into_inner(), ["drafters"]);
    }

    #[test]
    fn drafters_stay_where_nothing_could_let_the_load_through() {
        assert_eq!(others(20, 0, vec![]).freed_for(31), (false, vec![]));
        assert_eq!(
            others(20, 0, vec![]).freed_for(30),
            (true, vec!["drafters"])
        );
    }
}
