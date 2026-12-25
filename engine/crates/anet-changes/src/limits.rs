//! How many changes the store keeps, and for how long (specs/0177, CHG-20, CHG-26).

use chrono::TimeDelta;

#[derive(Debug, Clone, Copy)]
pub struct StoreLimits {
    pub waiting_for_one_person: usize,
    pub waits: TimeDelta,
    pub can_be_taken_back: TimeDelta,
    pub undo_bytes: u64,
}

impl Default for StoreLimits {
    fn default() -> Self {
        Self {
            waiting_for_one_person: 50,
            waits: TimeDelta::days(7),
            can_be_taken_back: TimeDelta::days(30),
            undo_bytes: 1024 * 1024 * 1024,
        }
    }
}
