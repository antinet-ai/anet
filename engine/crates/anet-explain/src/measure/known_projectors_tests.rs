use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use super::*;
use crate::measure::{Measurement, Question};

/// Answers every question with the next of `answers`, and the last for
/// good.
struct Scripted {
    answers: Vec<Result<Result<ProjectorMemory, ProjectorRefusal>, MeasureError>>,
    asked: AtomicUsize,
    models_named: Mutex<Vec<usize>>,
}

impl Scripted {
    fn new(answers: Vec<Result<Result<ProjectorMemory, ProjectorRefusal>, MeasureError>>) -> Self {
        Self {
            answers,
            asked: AtomicUsize::new(0),
            models_named: Mutex::default(),
        }
    }
}

impl Measurer for Scripted {
    fn measure(&self, _: &Question) -> Result<Measurement, MeasureError> {
        panic!("no model is measured here")
    }

    fn set_up_projector(
        &self,
        question: &ProjectorQuestion,
    ) -> Result<Result<ProjectorMemory, ProjectorRefusal>, MeasureError> {
        self.models_named.lock().unwrap().push(question.model.len());
        let asked = self.asked.fetch_add(1, Ordering::SeqCst);
        self.answers[asked.min(self.answers.len() - 1)].clone()
    }
}

const MEMORY: ProjectorMemory = ProjectorMemory {
    weights: 1,
    compute: 2,
    output: 0,
};

fn question() -> ProjectorQuestion {
    ProjectorQuestion {
        model: vec![HeaderFile::new(b"a model".to_vec(), 7)],
        projector: HeaderFile::new(b"a projector".to_vec(), 11),
        threads: 1,
    }
}

#[test]
fn a_stop_of_the_runtime_is_a_refusal_and_a_run_without_an_answer_is_none() {
    let stopped = Scripted::new(vec![Err(MeasureError::Ended("signal: 6".to_string()))]);
    let Err(ProjectorProblem::DoesNotOpen(reason)) = judge(&stopped, question()) else {
        panic!("it is a refusal");
    };
    assert!(
        reason.contains("the runtime stopped") && reason.contains("signal: 6"),
        "{reason}"
    );
    for error in [
        MeasureError::TookTooLong(30),
        MeasureError::HeldTooMuch(1),
        MeasureError::Process("not started".to_string()),
    ] {
        let unanswered = Scripted::new(vec![Err(error.clone())]);
        assert_eq!(
            judge(&unanswered, question()),
            Err(ProjectorProblem::NotJudged(error))
        );
    }
}

#[test]
fn a_projector_whose_model_the_processor_refuses_is_asked_of_by_itself() {
    let measurer = Scripted::new(vec![Ok(Err(ProjectorRefusal::Model)), Ok(Ok(MEMORY))]);
    assert_eq!(judge(&measurer, question()), Ok(MEMORY));
    assert_eq!(*measurer.models_named.lock().unwrap(), [1, 0]);
}

#[test]
fn a_refusal_stays_and_a_want_of_an_answer_is_asked_about_again() {
    let pair = |judgement, ago| KnownPair {
        judgement: Some((judgement, Instant::now().checked_sub(ago).unwrap())),
        ..KnownPair::default()
    };
    let asked_at = Instant::now();
    let long_ago = FAILURE_COUNTS_FOR + Duration::from_secs(1);
    let refused = Err(ProjectorProblem::DoesNotOpen("no".to_string()));
    assert_eq!(
        pair(refused.clone(), long_ago).answer(asked_at),
        Some(refused)
    );
    let too_long = Err(ProjectorProblem::NotJudged(MeasureError::TookTooLong(30)));
    assert_eq!(pair(too_long.clone(), long_ago).answer(asked_at), None);
    assert_eq!(
        pair(too_long.clone(), Duration::from_secs(1)).answer(asked_at),
        Some(too_long)
    );
    let no_room = Err(ProjectorProblem::NotJudged(MeasureError::NoRoom {
        needed_bytes: 1,
        reason: String::new(),
    }));
    assert_eq!(pair(no_room, Duration::from_secs(1)).answer(asked_at), None);
}
