//! specs/0191, MSR-11: a model is measured once, however often and by however
//! many it is asked for, and so is one that cannot be measured. This program
//! has the process's one measurer to itself. Needs `TEST_MODEL`.

use anet_explain::llm::FlashAttention;
use anet_explain::measure::{
    measure, measure_with, measured, only_what_is_known, projector_beside, ContextPair,
    MeasureError, MeasuredModel, Measurement, Measurer, ProjectorMemory, ProjectorProblem,
    ProjectorQuestion, ProjectorRefusal, Question, WeightsPlace,
};
use anet_explain::memory::ContextLayout;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Longer than eight callers take to ask.
const A_WHILE: Duration = Duration::from_millis(500);

#[derive(Default)]
struct Counting {
    questions: AtomicUsize,
    contexts: AtomicUsize,
    fails_with: Mutex<Option<MeasureError>>,
    projectors: AtomicUsize,
}

impl Measurer for Counting {
    fn measure(&self, question: &Question) -> Result<Measurement, MeasureError> {
        self.questions.fetch_add(1, Ordering::SeqCst);
        self.contexts
            .fetch_add(question.contexts.len(), Ordering::SeqCst);
        std::thread::sleep(A_WHILE);
        match self.fails_with.lock().unwrap().clone() {
            Some(error) => Err(error),
            None => measure(question),
        }
    }

    fn set_up_projector(
        &self,
        _: &ProjectorQuestion,
    ) -> Result<Result<ProjectorMemory, ProjectorRefusal>, MeasureError> {
        self.projectors.fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(A_WHILE);
        Ok(Ok(ProjectorMemory {
            weights: 1,
            compute: 2,
            output: 0,
        }))
    }
}

impl Counting {
    fn taken(&self) -> (usize, usize) {
        (
            self.questions.swap(0, Ordering::SeqCst),
            self.contexts.swap(0, Ordering::SeqCst),
        )
    }
}

fn context(tokens: u32) -> ContextPair {
    ContextPair::alone(ContextLayout::chat(
        tokens,
        NonZeroU32::MIN,
        FlashAttention::On,
    ))
}

fn asked_by_eight(
    model: &MeasuredModel,
    contexts: &[ContextPair],
) -> Vec<Result<Measurement, MeasureError>> {
    std::thread::scope(|scope| {
        let asking: Vec<_> = (0..8)
            .map(|_| scope.spawn(|| measured(model, None, contexts)))
            .collect();
        asking
            .into_iter()
            .map(|asked| asked.join().unwrap())
            .collect()
    })
}

#[test]
fn a_model_is_measured_once_for_everyone_who_asks() {
    let counting = Arc::new(Counting::default());
    measure_with(Arc::clone(&counting) as Arc<dyn Measurer>, 2);
    let path = std::env::var_os("TEST_MODEL").expect("TEST_MODEL names a model file");
    let model = |repack| MeasuredModel {
        files: anet_gguf::read(std::path::Path::new(&path)).unwrap().files,
        place: WeightsPlace::Cpu { repack },
    };

    let answers = asked_by_eight(&model(true), &[context(1024)]);
    assert!(answers.iter().all(|answer| answer == &answers[0]));
    assert!(answers[0].is_ok(), "{:?}", answers[0]);
    assert_eq!(counting.taken(), (1, 1));

    // Only the new context is asked for, and once though it is named twice.
    let more = [context(1024), context(2048), context(2048)];
    assert_eq!(
        measured(&model(true), None, &more).unwrap().contexts.len(),
        3
    );
    assert_eq!(counting.taken(), (1, 1));

    // Another place for the weights is another measurement.
    measured(&model(false), None, &[context(1024)]).unwrap();
    assert_eq!(counting.taken(), (1, 1));

    // Whoever waited for a failed measurement does not start it again, and
    // what is only out of room now is asked again by the next caller.
    let no_room = MeasureError::NoRoom {
        needed_bytes: 1,
        reason: "full".to_string(),
    };
    *counting.fails_with.lock().unwrap() = Some(no_room.clone());
    for answer in asked_by_eight(&model(true), &[context(4096)]) {
        assert_eq!(answer, Err(no_room.clone()));
    }
    assert_eq!(counting.taken().0, 1);
    let ended = MeasureError::Ended("signal 6".to_string());
    *counting.fails_with.lock().unwrap() = Some(ended.clone());
    for _ in 0..3 {
        let answer = measured(&model(true), None, &[context(4096)]);
        assert_eq!(answer, Err(ended.clone()));
    }
    assert_eq!(counting.taken().0, 1);

    // It says nothing about the contexts that were measured.
    assert!(measured(&model(true), None, &[context(1024)]).is_ok());
    assert_eq!(counting.taken().0, 0);

    // specs/0203, PRJ-17: a projector is set up once for all who ask.
    let model = model(true).files;
    let file = |bytes: &[u8]| anet_gguf::HeaderFile::new(bytes.to_vec(), bytes.len() as u64);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| projector_beside(&model, &file(b"one")).unwrap());
        }
    });
    projector_beside(&model, &file(b"one")).unwrap();
    assert_eq!(counting.projectors.swap(0, Ordering::SeqCst), 1);
    let not_yet = only_what_is_known(|| projector_beside(&model, &file(b"another")));
    assert_eq!(
        not_yet,
        Err(ProjectorProblem::NotJudged(MeasureError::NotYet))
    );
    assert_eq!(counting.projectors.load(Ordering::SeqCst), 0);
}
