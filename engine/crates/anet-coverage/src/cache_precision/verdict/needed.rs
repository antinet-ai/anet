//! The models the measurement asks for (specs/0173, Measurement C).

use super::models::{Model, TaskState};
use crate::cache_precision::items::Task;

/// A model the measurement asks for. Three of the four have to show what
/// eight-bit cells do; the smallest may be too weak for a task (at least
/// three valid models are asked for, not four).
pub(super) struct NeededModel {
    pub(super) name: &'static str,
    pub(super) sha256: &'static str,
    has_to_be_valid: bool,
    reasons: bool,
}

pub(super) const NEEDED_MODELS: [NeededModel; 4] = [
    NeededModel {
        name: "Qwen3 4B Q4_K_M",
        sha256: "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
        has_to_be_valid: true,
        reasons: false,
    },
    NeededModel {
        name: "GPT-OSS 20B MXFP4",
        sha256: "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
        has_to_be_valid: true,
        reasons: true,
    },
    NeededModel {
        name: "LFM2.5 8B-A1B Q4_0",
        sha256: "48ed1465d761311b2fd57b7fb46cf969a20b3a8281945b04e10f52bd1609e715",
        has_to_be_valid: true,
        reasons: true,
    },
    NeededModel {
        name: "Qwen3 0.6B Q4_K_M",
        sha256: "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
        has_to_be_valid: false,
        reasons: false,
    },
];

/// The needed models `task` is not finished on yet.
pub(super) fn not_finished(
    task: Task,
    models: &[Model<'_>],
    states: &[TaskState<'_>],
) -> Vec<String> {
    lacking(task, models, states, |_, state| {
        !matches!(state, TaskState::Unfinished)
    })
}

/// The needed models that have to show a loss and cannot.
pub(super) fn not_valid(task: Task, models: &[Model<'_>], states: &[TaskState<'_>]) -> Vec<String> {
    lacking(task, models, states, |needed, state| {
        !needed.has_to_be_valid || matches!(state, TaskState::Valid(_))
    })
    .into_iter()
    .map(|name| format!("{name}, at a difficulty that shows a loss"))
    .collect()
}

fn lacking(
    task: Task,
    models: &[Model<'_>],
    states: &[TaskState<'_>],
    is_enough: impl Fn(&NeededModel, &TaskState<'_>) -> bool,
) -> Vec<String> {
    NEEDED_MODELS
        .iter()
        .filter(|needed| task != Task::Reasoning || needed.reasons)
        .filter(|needed| {
            !models
                .iter()
                .zip(states)
                .any(|(model, state)| model.sha256 == needed.sha256 && is_enough(needed, state))
        })
        .map(|needed| format!("{} on {}", task.name(), needed.name))
        .collect()
}
