//! The decision loop's answers and a person's action on them (specs/0059,
//! RS-6), read strictly: a field the service always sends is required, and
//! an unknown route or outcome is refused.

use serde::{Deserialize, Serialize};

/// A decision model's answer to one case of a task.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Decision {
    pub id: String,
    pub task: String,
    pub time: String,
    pub label: String,
    pub attributes: Option<serde_json::Value>,
    pub assignee: Option<String>,
    pub confidence: f64,
    pub threshold: f64,
    /// True when the confidence was below the threshold, so the case goes
    /// to a person with an explanation; false when the answer is advice.
    pub to_person: bool,
    pub model_digest: String,
    pub model_version: u64,
    pub runtime_digest: String,
}

#[derive(Deserialize)]
pub(crate) struct DecisionAnswer {
    id: String,
    task: String,
    time: String,
    answer: AnswerFields,
    confidence: f64,
    threshold: f64,
    route: Route,
    model: ModelFields,
    runtime_digest: String,
}

#[derive(Deserialize)]
struct AnswerFields {
    label: String,
    #[serde(default)]
    attributes: Option<serde_json::Value>,
    #[serde(default)]
    assignee: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Route {
    Advice,
    ToPerson,
}

#[derive(Deserialize)]
struct ModelFields {
    digest: String,
    version: u64,
}

impl From<DecisionAnswer> for Decision {
    fn from(answer: DecisionAnswer) -> Self {
        Self {
            id: answer.id,
            task: answer.task,
            time: answer.time,
            label: answer.answer.label,
            attributes: answer.answer.attributes,
            assignee: answer.answer.assignee,
            confidence: answer.confidence,
            threshold: answer.threshold,
            to_person: matches!(answer.route, Route::ToPerson),
            model_digest: answer.model.digest,
            model_version: answer.model.version,
            runtime_digest: answer.runtime_digest,
        }
    }
}

/// The local language model's explanation of a decision sent to a person.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum Explanation {
    Written { id: String, text: String },
    Failed { id: String, error: String },
}

/// A person's action on a decision. Only a reassignment names who takes the
/// case, so an assignee can never go with a confirmation or a dismissal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    Confirm,
    Dismiss,
    Reassign { assignee: String },
}

impl Action {
    /// The body the action routes read, with an optional comment.
    pub(crate) fn body(&self, comment: Option<&str>) -> serde_json::Map<String, serde_json::Value> {
        let mut body = serde_json::Map::new();
        let name = match self {
            Action::Confirm => "confirm",
            Action::Dismiss => "dismiss",
            Action::Reassign { assignee } => {
                body.insert("assignee".into(), assignee.clone().into());
                "reassign"
            }
        };
        body.insert("action".into(), name.into());
        if let Some(comment) = comment {
            body.insert("comment".into(), comment.into());
        }
        body
    }

    /// The action named `confirm`, `dismiss` or `reassign`, for callers that
    /// hold the name as text, such as the C interface.
    pub fn named(name: &str, assignee: Option<&str>) -> Result<Self, String> {
        match (name, assignee) {
            ("confirm", None) => Ok(Action::Confirm),
            ("dismiss", None) => Ok(Action::Dismiss),
            ("reassign", Some(assignee)) if !assignee.is_empty() => Ok(Action::Reassign {
                assignee: assignee.to_string(),
            }),
            ("reassign", _) => Err("reassign needs the assignee who takes the case".into()),
            ("confirm" | "dismiss", Some(_)) => {
                Err(format!("{name} takes no assignee; only reassign does"))
            }
            _ => Err(format!(
                "action must be one of confirm, dismiss, reassign, not {name:?}"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decision(route: &str) -> serde_json::Value {
        serde_json::json!({
            "id": "d", "task": "t", "time": "now", "answer": {"label": "ok"},
            "confidence": 0.4, "threshold": 0.5, "route": route,
            "model": {"digest": "m", "version": 1}, "runtime_digest": "r"
        })
    }

    #[test]
    fn answers_missing_a_field_or_naming_an_unknown_value_are_refused() {
        let read: Decision = serde_json::from_value::<DecisionAnswer>(decision("to_person"))
            .unwrap()
            .into();
        assert!(read.to_person);
        assert_eq!((read.assignee, read.attributes), (None, None));
        assert!(serde_json::from_value::<DecisionAnswer>(decision("elsewhere")).is_err());
        let mut missing = decision("advice");
        missing.as_object_mut().unwrap().remove("confidence");
        assert!(serde_json::from_value::<DecisionAnswer>(missing).is_err());
        assert_eq!(
            serde_json::from_value::<Explanation>(
                serde_json::json!({"id": "d", "outcome": "written", "text": "why"})
            )
            .unwrap(),
            Explanation::Written {
                id: "d".into(),
                text: "why".into()
            }
        );
        assert!(
            serde_json::from_value::<Explanation>(
                serde_json::json!({"id": "d", "outcome": "pending"})
            )
            .is_err()
        );
        assert!(
            serde_json::from_value::<Explanation>(
                serde_json::json!({"id": "d", "outcome": "written"})
            )
            .is_err()
        );
    }

    #[test]
    fn actions_are_checked_before_anything_is_sent() {
        assert_eq!(
            serde_json::Value::Object(
                Action::Reassign {
                    assignee: "night shift".into()
                }
                .body(Some("check the seal"))
            ),
            serde_json::json!({"assignee": "night shift", "action": "reassign", "comment": "check the seal"})
        );
        assert_eq!(Action::named("confirm", None), Ok(Action::Confirm));
        assert!(
            Action::named("reassign", None)
                .unwrap_err()
                .contains("needs the assignee")
        );
        assert!(
            Action::named("confirm", Some("x"))
                .unwrap_err()
                .contains("takes no assignee")
        );
        assert!(
            Action::named("approve", None)
                .unwrap_err()
                .contains("must be one of")
        );
    }
}
