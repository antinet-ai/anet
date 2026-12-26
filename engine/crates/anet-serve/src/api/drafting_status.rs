//! What `GET /v1/status` tells of a model's drafter and of how drafting goes
//! for the caller (specs/0174, DRM-26).

use anet_explain::drafter_plan::DrafterLeftOut;
use anet_explain::drafter_slot::{DrafterReport, DrafterState};
use anet_explain::drafting_report::{CallerStates, SourceState};
use serde::Serialize;

use crate::engine::ModelDrafting;

#[derive(Debug, Default, Serialize)]
pub struct DraftingStatus {
    /// Left out for a bundle without a drafter.
    #[serde(skip_serializing_if = "Option::is_none")]
    drafter: Option<DrafterStatus>,
    /// Left out for a model that drafts nothing and before its first answer.
    #[serde(skip_serializing_if = "Option::is_none")]
    drafting: Option<SourcesStatus>,
}

#[derive(Debug, Serialize)]
struct DrafterStatus {
    kind: &'static str,
    digest: String,
    state: &'static str,
    /// Why it is not loaded, as a name and as a sentence.
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    explanation: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    needed_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    free_bytes: Option<u64>,
}

impl DrafterStatus {
    fn of(report: DrafterReport) -> Self {
        let (reason, explanation) = match &report.state {
            DrafterState::Waiting | DrafterState::Loaded => (None, None),
            DrafterState::LeftOut(reason) => (Some(reason.as_str()), Some(reason.to_string())),
            DrafterState::Freed(reason) => (Some(reason.as_str()), Some(reason.to_string())),
        };
        let room = match report.state {
            DrafterState::LeftOut(DrafterLeftOut::NoRoom {
                needed_bytes,
                free_bytes,
            }) => Some((needed_bytes, free_bytes)),
            _ => None,
        };
        Self {
            kind: report.kind,
            digest: report.digest.to_string(),
            state: report.state.as_str(),
            reason,
            explanation,
            needed_bytes: room.map(|(needed_bytes, _)| needed_bytes),
            free_bytes: room.map(|(_, free_bytes)| free_bytes),
        }
    }
}

#[derive(Debug, Serialize)]
struct SourcesStatus {
    /// Of all callers' answers that have ended, together.
    drafted_tokens: u64,
    accepted_tokens: u64,
    /// How each source stands with the caller's own chats and with its own
    /// text completions; left out for what it has not asked for lately.
    #[serde(skip_serializing_if = "Option::is_none")]
    your_chats: Option<SourceStates>,
    #[serde(skip_serializing_if = "Option::is_none")]
    your_text_completions: Option<SourceStates>,
}

#[derive(Debug, Serialize)]
struct SourceStates {
    /// Tokens copied from the text so far.
    copying: &'static str,
    /// Left out where no drafter is loaded.
    #[serde(skip_serializing_if = "Option::is_none")]
    drafter: Option<&'static str>,
}

fn name_of(state: SourceState) -> &'static str {
    match state {
        SourceState::NotJudged => "not_judged",
        SourceState::InUse => "in_use",
        SourceState::Stopped => "stopped",
    }
}

impl DraftingStatus {
    pub fn of(model: ModelDrafting) -> Self {
        let is_loaded = model
            .drafter
            .as_ref()
            .is_some_and(|report| report.state == DrafterState::Loaded);
        let states = |states: &CallerStates| SourceStates {
            copying: name_of(states.context),
            drafter: is_loaded.then(|| name_of(states.drafter)),
        };
        let drafting = model.of_the_caller.map(|drafting| {
            let of = |completes_text: bool| {
                drafting
                    .sources
                    .iter()
                    .find(|states| states.caller.completes_text == completes_text)
                    .map(states)
            };
            SourcesStatus {
                drafted_tokens: drafting.finished.drafted,
                accepted_tokens: drafting.finished.accepted,
                your_chats: of(false),
                your_text_completions: of(true),
            }
        });
        Self {
            drafter: model.drafter.map(DrafterStatus::of),
            drafting,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anet_explain::drafter_slot::DrafterFreed;
    use anet_explain::drafting_report::{DraftCaller, DraftedTokens, PrincipalDrafting};
    use anet_trust::Sha256Digest;
    use serde_json::json;

    fn status(state: DrafterState) -> serde_json::Value {
        let drafter = DrafterReport {
            digest: Sha256Digest::of_bytes(b"a drafter"),
            kind: "ordinary",
            block_size: None,
            state,
        };
        let sources = vec![CallerStates {
            caller: DraftCaller {
                principal: "a person".to_string(),
                completes_text: false,
            },
            context: SourceState::Stopped,
            drafter: SourceState::InUse,
        }];
        let status = DraftingStatus::of(ModelDrafting {
            drafter: Some(drafter),
            of_the_caller: Some(PrincipalDrafting {
                finished: DraftedTokens {
                    drafted: 40,
                    accepted: 30,
                },
                sources,
            }),
        });
        serde_json::to_value(status).unwrap()
    }

    #[test]
    fn a_loaded_drafter_is_shown_with_the_state_of_each_source() {
        let shown = status(DrafterState::Loaded);
        assert_eq!(shown["drafter"]["state"], "loaded");
        assert_eq!(shown["drafter"].get("reason"), None);
        assert_eq!(
            shown["drafting"],
            json!({
                "drafted_tokens": 40,
                "accepted_tokens": 30,
                "your_chats": { "copying": "stopped", "drafter": "in_use" },
            })
        );
        assert!(!shown.to_string().contains("a person"), "{shown}");
    }

    #[test]
    fn a_drafter_that_is_not_loaded_is_shown_with_the_reason() {
        let no_room = DrafterLeftOut::NoRoom {
            needed_bytes: 700,
            free_bytes: 500,
        };
        let shown = status(DrafterState::LeftOut(no_room));
        assert_eq!(shown["drafter"]["state"], "left_out");
        assert_eq!(shown["drafter"]["reason"], "no_room");
        assert_eq!(shown["drafter"]["needed_bytes"], 700);
        assert_eq!(shown["drafter"]["free_bytes"], 500);
        assert_eq!(
            shown["drafting"]["your_chats"],
            json!({ "copying": "stopped" })
        );

        let shown = status(DrafterState::Freed(DrafterFreed::RoomForAnotherModel));
        assert_eq!(shown["drafter"]["state"], "freed");
        assert_eq!(shown["drafter"]["reason"], "room_for_another_model");
        assert_eq!(shown["drafter"].get("needed_bytes"), None);
    }

    #[test]
    fn a_model_without_a_drafter_or_drafting_says_nothing_of_them() {
        let status = DraftingStatus::of(ModelDrafting::default());
        assert_eq!(serde_json::to_value(status).unwrap(), json!({}));
    }
}
