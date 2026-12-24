//! The models the measurement asks for (specs/0173, Measurement C).

use super::{DOCUMENT_TASKS, Model, ValidTask, is_valid_for};
use anet_explain::memory::precision::AttentionKind;

/// A model the measurement asks for, by its name in words. Three of the four
/// have to show what eight-bit cells do; the smallest may be too weak for a
/// task (at least three valid models are asked for, not four).
pub(super) struct NeededModel {
    name: &'static str,
    has_to_be_valid: bool,
    is_one: fn(&Model<'_>) -> bool,
}

/// Measurement C: at least one of each.
pub(super) const NEEDED_MODELS: [NeededModel; 4] = [
    NeededModel {
        name: "a dense model of 4 to 8 billion parameters",
        has_to_be_valid: true,
        is_one: |model| {
            model.is_of(AttentionKind::Dense, false)
                && model
                    .parameters
                    .is_some_and(|count| (3_500_000_000..=8_500_000_000).contains(&count))
        },
    },
    NeededModel {
        name: "a sliding-window model with experts",
        has_to_be_valid: true,
        is_one: |model| model.is_of(AttentionKind::SlidingWindow, true),
    },
    NeededModel {
        name: "a hybrid model with experts",
        has_to_be_valid: true,
        is_one: |model| model.is_of(AttentionKind::Hybrid, true),
    },
    NeededModel {
        name: "a model below a billion parameters",
        has_to_be_valid: false,
        is_one: |model| model.parameters.is_some_and(|count| count < 1_000_000_000),
    },
];

/// What is still to be measured before the needed models can speak.
pub(super) fn not_measured(models: &[Model<'_>], valid: &[ValidTask<'_>]) -> Vec<String> {
    let mut missing = Vec::new();
    for needed in NEEDED_MODELS {
        let is_measured = models
            .iter()
            .filter(|model| (needed.is_one)(model))
            .any(|model| {
                if needed.has_to_be_valid {
                    is_valid_for(valid, &model.file, &DOCUMENT_TASKS)
                } else {
                    DOCUMENT_TASKS
                        .iter()
                        .all(|task| model.whole_tests(*task).next().is_some())
                }
            });
        if !is_measured {
            missing.push(format!(
                "retrieval and code on {}{}",
                needed.name,
                if needed.has_to_be_valid {
                    ", at a difficulty that shows a loss"
                } else {
                    ""
                }
            ));
        }
    }
    missing
}
