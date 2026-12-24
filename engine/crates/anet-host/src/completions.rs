//! How many completions are waiting or running in this process, whatever
//! model answers them, so that every model gives them short steps
//! (specs/0172, FIM-34).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::budget::EngineBudget;

#[derive(Debug, Default)]
pub(crate) struct OpenCompletions(AtomicU64);

/// One model's share of the count, which goes with the model.
#[derive(Debug)]
pub struct CompletionShare {
    budget: Arc<EngineBudget>,
    own: u64,
}

impl CompletionShare {
    pub fn of(budget: &Arc<EngineBudget>) -> Self {
        Self {
            budget: Arc::clone(budget),
            own: 0,
        }
    }

    /// Notes how many completions this model has now.
    pub fn set(&mut self, own: u64) {
        let count = &self.budget.open_completions().0;
        if own > self.own {
            count.fetch_add(own - self.own, Ordering::SeqCst);
        } else {
            count.fetch_sub(self.own - own, Ordering::SeqCst);
        }
        self.own = own;
    }

    pub fn others_have_some(&self) -> bool {
        self.budget
            .open_completions()
            .0
            .load(Ordering::SeqCst)
            .saturating_sub(self.own)
            > 0
    }
}

impl Drop for CompletionShare {
    fn drop(&mut self) {
        self.set(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU32;

    #[test]
    fn a_model_sees_the_completions_of_the_others_only() {
        let budget = EngineBudget::new(1 << 20, NonZeroU32::MIN).expect("a budget");
        let mut one = CompletionShare::of(&budget);
        let mut other = CompletionShare::of(&budget);
        one.set(2);
        assert!(!one.others_have_some());
        assert!(other.others_have_some());
        other.set(1);
        one.set(0);
        assert!(one.others_have_some());
        assert!(!other.others_have_some());
        drop(other);
        assert!(!one.others_have_some());
    }
}
