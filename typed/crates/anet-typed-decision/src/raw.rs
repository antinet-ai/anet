//! A runner's raw scores turned into calibrated answers: what the daemon and the anet service both
//! do with a runner's reply (specs/0047).

use serde::{Deserialize, Serialize};

use crate::answer::Answer;
use crate::calibration::Calibration;
use crate::question::Questions;

/// One question's raw scores, as a runner returns them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RawQuestion {
    /// One score per option, in option order.
    pub logits: Vec<f32>,
    /// Act/escalate scores, when the model has an act head.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub act_logits: Option<Vec<f32>>,
}

/// A runner's reply to one request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RawDecision {
    pub questions: Vec<RawQuestion>,
    /// Encoder tokens processed, summed over questions.
    pub input_tokens: usize,
    /// Tokens in the serialized state, before truncation.
    pub state_tokens: usize,
    /// The state was cut to fit at least one question's sequence.
    pub state_truncated: bool,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum RawError {
    #[error("the runner answered {answered} of {asked} questions")]
    QuestionCount { answered: usize, asked: usize },
    #[error("question {question:?}: the runner returned {scores} scores for {options} options")]
    OptionCount {
        question: String,
        scores: usize,
        options: usize,
    },
    #[error("question {question:?}: a score from the runner is not a finite number")]
    NotFinite { question: String },
    #[error("question {question:?}: act_logits from the runner must not be empty")]
    EmptyActLogits { question: String },
    #[error("question {question:?}: the answer cannot be built: {reason}")]
    Answer { question: String, reason: String },
}

/// Calibrated answers, in question order, from a runner's reply.
pub fn answers_from_raw(
    questions: &Questions,
    calibration: &Calibration,
    raw: &RawDecision,
) -> Result<Vec<Answer>, RawError> {
    if raw.questions.len() != questions.len() {
        return Err(RawError::QuestionCount {
            answered: raw.questions.len(),
            asked: questions.len(),
        });
    }
    questions
        .iter()
        .zip(&raw.questions)
        .map(|((id, question), row)| {
            if row.logits.len() != question.num_options() {
                return Err(RawError::OptionCount {
                    question: id.clone(),
                    scores: row.logits.len(),
                    options: question.num_options(),
                });
            }
            if row.act_logits.as_deref().is_some_and(<[f32]>::is_empty) {
                return Err(RawError::EmptyActLogits {
                    question: id.clone(),
                });
            }
            let all_finite = row
                .logits
                .iter()
                .chain(row.act_logits.iter().flatten())
                .all(|score| score.is_finite());
            if !all_finite {
                return Err(RawError::NotFinite {
                    question: id.clone(),
                });
            }
            Answer::new(
                question,
                calibration,
                &row.logits,
                row.act_logits.as_deref(),
                raw.state_tokens,
            )
            .map_err(|error| RawError::Answer {
                question: id.clone(),
                reason: error.to_string(),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::question::parse_questions;
    use serde_json::json;

    fn questions() -> Questions {
        parse_questions(&json!({
            "intent": {"type": "choice", "instructions": "What?", "criteria": {"a": null, "b": null, "c": null}},
            "urgent": {"type": "noul", "instructions": "Urgent?"},
        }))
        .unwrap()
    }

    fn row(logits: &[f32]) -> RawQuestion {
        RawQuestion {
            logits: logits.to_vec(),
            act_logits: None,
        }
    }

    fn raw(rows: Vec<RawQuestion>) -> RawDecision {
        RawDecision {
            questions: rows,
            input_tokens: 10,
            state_tokens: 4,
            state_truncated: false,
        }
    }

    #[test]
    fn scores_become_calibrated_answers_in_question_order() {
        let answers = answers_from_raw(
            &questions(),
            &Calibration::default(),
            &raw(vec![row(&[0.0, 2.0, 0.0]), row(&[0.0, 3.0])]),
        )
        .unwrap();
        assert_eq!(answers.len(), 2);
        let sum: f64 = answers[0].probabilities.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9);
        assert!(answers[0].probabilities[1] > answers[0].probabilities[0]);
    }

    #[test]
    fn replies_that_do_not_fit_the_questions_are_refused() {
        let calibration = Calibration::default();
        let refused = |rows: Vec<RawQuestion>| {
            answers_from_raw(&questions(), &calibration, &raw(rows)).unwrap_err()
        };
        assert_eq!(
            refused(vec![row(&[0.0, 1.0, 2.0])]),
            RawError::QuestionCount {
                answered: 1,
                asked: 2
            }
        );
        assert_eq!(
            refused(vec![row(&[0.0, 1.0]), row(&[0.0, 1.0])]),
            RawError::OptionCount {
                question: "intent".into(),
                scores: 2,
                options: 3
            }
        );
        assert_eq!(
            refused(vec![row(&[0.0, f32::NAN, 1.0]), row(&[0.0, 1.0])]),
            RawError::NotFinite {
                question: "intent".into()
            }
        );
        assert_eq!(
            refused(vec![
                RawQuestion {
                    logits: vec![0.0, 1.0, 2.0],
                    act_logits: Some(vec![]),
                },
                row(&[0.0, 1.0]),
            ]),
            RawError::EmptyActLogits {
                question: "intent".into()
            }
        );
    }

    #[test]
    fn the_reply_refuses_unknown_fields() {
        let error = serde_json::from_value::<RawDecision>(json!({
            "questions": [], "input_tokens": 0, "state_tokens": 0, "state_truncated": false, "extra": 1
        }))
        .unwrap_err();
        assert!(error.to_string().contains("unknown field"), "{error}");
    }
}
