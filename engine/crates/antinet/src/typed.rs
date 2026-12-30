//! Typed decisions (specs/0059, RS-7): the questions a typed model answers
//! and its answers, read strictly.

use crate::errors::AntinetError;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// One question for a typed model, built by `choice`, `choice_of`, `score`
/// or `yes_or_no`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(transparent)]
pub struct Question(serde_json::Map<String, serde_json::Value>);

impl Question {
    fn of(kind: &str, criteria: Option<serde_json::Value>) -> Self {
        let mut question = serde_json::Map::new();
        question.insert("type".into(), kind.into());
        if let Some(criteria) = criteria {
            question.insert("criteria".into(), criteria);
        }
        Self(question)
    }

    /// Answered by one of the named options, each with a description
    /// (`[("refund", "Wants money back")]`).
    pub fn choice<N: Into<String>, D: Into<String>>(
        options: impl IntoIterator<Item = (N, D)>,
    ) -> Self {
        let described: serde_json::Map<String, serde_json::Value> = options
            .into_iter()
            .map(|(name, description)| (name.into(), description.into().into()))
            .collect();
        Self::of("choice", Some(described.into()))
    }

    /// Answered by one of the named options.
    pub fn choice_of<L: Into<String>>(labels: impl IntoIterator<Item = L>) -> Self {
        let labels: Vec<serde_json::Value> = labels
            .into_iter()
            .map(|label| label.into().into())
            .collect();
        Self::of("choice", Some(labels.into()))
    }

    /// Answered by a level, lowest first (`["calm", "angry"]`).
    pub fn score<L: Into<String>>(levels: impl IntoIterator<Item = L>) -> Self {
        let levels: Vec<serde_json::Value> = levels
            .into_iter()
            .map(|level| level.into().into())
            .collect();
        Self::of("score", Some(levels.into()))
    }

    /// A yes-or-no question, answered with how true it is, from 0 to 1.
    pub fn yes_or_no() -> Self {
        Self::of("noul", None)
    }

    /// A yes-or-no question whose two ends are described.
    pub fn yes_or_no_described(
        when_true: impl Into<String>,
        when_false: impl Into<String>,
    ) -> Self {
        Self::of(
            "noul",
            Some(serde_json::json!({"true": when_true.into(), "false": when_false.into()})),
        )
    }

    /// What the model should consider when it answers.
    pub fn instructions(mut self, text: impl Into<String>) -> Self {
        self.0.insert("instructions".into(), text.into().into());
        self
    }

    /// A question already written as JSON, as the C interface receives it;
    /// it must be an object of one of the three types.
    pub fn from_json(value: serde_json::Value) -> Result<Self, String> {
        let serde_json::Value::Object(question) = value else {
            return Err("a question must be a JSON object".into());
        };
        match question.get("type").and_then(serde_json::Value::as_str) {
            Some("choice" | "score" | "noul") => Ok(Self(question)),
            other => Err(format!(
                "a question's type must be choice, score or noul, not {other:?}"
            )),
        }
    }

    /// Marks a choice's options as ordered, lowest first.
    pub fn ordinal(mut self) -> Self {
        self.0.insert("ordinal".into(), true.into());
        self
    }
}

/// A question's answer: a label for a choice, the level of a score as a
/// number, or for a yes-or-no how true the statement is, from 0 to 1.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum TypedValue {
    Choice(String),
    Score(f64),
    Noul(f64),
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TypedAnswer {
    pub question: String,
    pub decision_id: String,
    #[serde(flatten)]
    pub value: TypedValue,
    pub confidence: Option<f64>,
    pub probabilities: Option<BTreeMap<String, f64>>,
    pub legend: Option<serde_json::Value>,
}

/// A typed model's answers to the questions of one request.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TypedDecision {
    pub model: String,
    pub answers: BTreeMap<String, TypedAnswer>,
    pub state_truncated: bool,
    pub input_tokens: u64,
}

#[derive(Deserialize)]
pub(crate) struct TypedDecisionAnswer {
    model: String,
    answers: BTreeMap<String, AnswerFields>,
    decisions: BTreeMap<String, String>,
    state_truncated: bool,
    usage: UsageFields,
}

#[derive(Deserialize)]
struct UsageFields {
    input_tokens: u64,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnswerFields {
    Choice {
        choice: String,
        #[serde(flatten)]
        common: CommonFields,
    },
    Score {
        score: f64,
        #[serde(flatten)]
        common: CommonFields,
    },
    Noul {
        noul: f64,
        #[serde(flatten)]
        common: CommonFields,
    },
}

#[derive(Deserialize)]
struct CommonFields {
    #[serde(default)]
    confidence: Option<f64>,
    #[serde(default)]
    probabilities: Option<BTreeMap<String, f64>>,
    #[serde(default)]
    legend: Option<serde_json::Value>,
}

impl TryFrom<TypedDecisionAnswer> for TypedDecision {
    type Error = AntinetError;

    fn try_from(mut answer: TypedDecisionAnswer) -> Result<Self, AntinetError> {
        let mut answers = BTreeMap::new();
        for (question, fields) in answer.answers {
            let decision_id = answer.decisions.remove(&question).ok_or_else(|| {
                AntinetError::Answer(format!("no decision id for the answer to {question}"))
            })?;
            let (value, common) = match fields {
                AnswerFields::Choice { choice, common } => (TypedValue::Choice(choice), common),
                AnswerFields::Score { score, common } => (TypedValue::Score(score), common),
                AnswerFields::Noul { noul, common } => (TypedValue::Noul(noul), common),
            };
            answers.insert(
                question.clone(),
                TypedAnswer {
                    question,
                    decision_id,
                    value,
                    confidence: common.confidence,
                    probabilities: common.probabilities,
                    legend: common.legend,
                },
            );
        }
        Ok(Self {
            model: answer.model,
            answers,
            state_truncated: answer.state_truncated,
            input_tokens: answer.usage.input_tokens,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn questions_are_built_as_the_service_reads_them() {
        let json = |question: Question| serde_json::to_value(question).unwrap();
        assert_eq!(
            json(
                Question::choice([("refund", "Wants money back")]).instructions("What is wanted?")
            ),
            serde_json::json!({"type": "choice", "criteria": {"refund": "Wants money back"}, "instructions": "What is wanted?"})
        );
        assert_eq!(
            json(Question::score(["calm", "angry"])),
            serde_json::json!({"type": "score", "criteria": ["calm", "angry"]})
        );
        assert_eq!(
            json(Question::yes_or_no().instructions("Urgent?")),
            serde_json::json!({"type": "noul", "instructions": "Urgent?"})
        );
        assert_eq!(
            json(Question::yes_or_no_described("it is", "it is not")),
            serde_json::json!({"type": "noul", "criteria": {"true": "it is", "false": "it is not"}})
        );
    }

    #[test]
    fn typed_answers_are_read_strictly() {
        let answer = |answers: serde_json::Value, decisions: serde_json::Value| {
            serde_json::from_value::<TypedDecisionAnswer>(serde_json::json!({
                "model": "largha:v1", "answers": answers, "decisions": decisions,
                "state_truncated": false, "usage": {"input_tokens": 12}
            }))
            .map_err(|error| AntinetError::Answer(error.to_string()))
            .and_then(TypedDecision::try_from)
        };
        let read = answer(
            serde_json::json!({"urgent": {"type": "noul", "noul": 0.8}}),
            serde_json::json!({"urgent": "abc"}),
        )
        .unwrap();
        let urgent = &read.answers["urgent"];
        assert_eq!(
            (&urgent.value, urgent.confidence),
            (&TypedValue::Noul(0.8), None)
        );
        assert_eq!(
            serde_json::to_value(urgent).unwrap(),
            serde_json::json!({"question": "urgent", "decision_id": "abc", "type": "noul", "value": 0.8, "confidence": null, "probabilities": null, "legend": null})
        );
        assert!(
            answer(
                serde_json::json!({"urgent": {"type": "rank", "rank": 1}}),
                serde_json::json!({"urgent": "abc"})
            )
            .is_err()
        );
        assert!(
            answer(
                serde_json::json!({"urgent": {"type": "noul", "noul": 0.8}}),
                serde_json::json!({})
            )
            .is_err()
        );
    }
}
