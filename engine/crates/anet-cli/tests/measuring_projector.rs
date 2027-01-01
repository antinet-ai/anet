//! specs/0203: a projector set up from its header beside its model's, by the
//! task of the measuring process that `anet` starts for it. The model is the
//! one `TEST_MODEL` names, and the projectors are small ones made for its
//! width.

use anet_explain::EngineBudget;
use anet_explain::measure::{
    MeasureError, Measurer, ProjectorQuestion, ProjectorRefusal, read_projector_answer,
    set_up_projector, write_projector_question,
};
use anet_gguf::HeaderFile;
use anet_serve::measuring::{
    MEASURE_COMMAND, MeasuringLimits, MeasuringProcess, PROJECTOR_COMMAND,
};
use anet_test_support::projectors::SmallProjector;
use std::io::Write;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

/// The test model's headers and the width of its embeddings.
fn test_model() -> (Vec<HeaderFile>, u64) {
    let path =
        PathBuf::from(std::env::var_os("TEST_MODEL").expect("TEST_MODEL names a model file"));
    let header = anet_gguf::read(&path).unwrap();
    let architecture = header
        .string("general.architecture")
        .unwrap()
        .unwrap()
        .to_string();
    let width = header
        .u32(&format!("{architecture}.embedding_length"))
        .unwrap()
        .unwrap();
    (header.files, u64::from(width))
}

fn question(projector: &SmallProjector) -> ProjectorQuestion {
    ProjectorQuestion {
        model: test_model().0,
        projector: HeaderFile::new(projector.header_bytes(), projector.file_bytes()),
        threads: 2,
    }
}

/// What the process writes for `question`, and whether it ended well.
fn asked_of_the_process(question: &ProjectorQuestion) -> (Vec<u8>, bool) {
    let mut process = Command::new(env!("CARGO_BIN_EXE_anet"))
        .arg(PROJECTOR_COMMAND)
        .env_clear()
        .env("ANET_NO_BACKTRACE", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut input = process.stdin.take().unwrap();
    let mut sent = Vec::new();
    write_projector_question(&mut sent, question).unwrap();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            // A process that ended early has closed its input.
            let _ = input.write_all(&sent);
        });
        let output = process.wait_with_output().unwrap();
        (output.stdout, output.status.success())
    })
}

#[test]
fn the_process_answers_as_a_set_up_here_does() {
    let (_, width) = test_model();
    let asked = question(&SmallProjector::plain(width, 64, 4));
    let (answer, ended_well) = asked_of_the_process(&asked);
    assert!(ended_well);
    let here = set_up_projector(&asked);
    assert!(here.is_ok(), "{here:?}");
    assert_eq!(read_projector_answer(&answer), Ok(here));
}

#[test]
fn a_refusal_crosses_with_the_runtimes_reason() {
    let (_, width) = test_model();
    let asked = question(&SmallProjector::plain(width, 64, 4).without_tensor("mm.2.bias"));
    let (answer, ended_well) = asked_of_the_process(&asked);
    assert!(ended_well);
    assert_eq!(
        read_projector_answer(&answer),
        Ok(Err(ProjectorRefusal::Projector(
            "unable to find tensor mm.2.bias".to_string()
        )))
    );
}

#[test]
fn what_is_no_question_ends_the_process_without_an_answer() {
    let mut process = Command::new(env!("CARGO_BIN_EXE_anet"))
        .arg(PROJECTOR_COMMAND)
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    process
        .stdin
        .take()
        .unwrap()
        .write_all(&u32::MAX.to_le_bytes())
        .unwrap();
    let output = process.wait_with_output().unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
}

/// specs/0203, PRJ-2 and PRJ-4: what a run is not given the time or the
/// memory for is no refusal of the projector.
#[test]
fn a_projector_is_judged_under_the_limits_of_a_measurement() {
    const BUDGET_BYTES: u64 = 2 << 30;
    let (_, width) = test_model();
    let question = question(&SmallProjector::plain(width, 64, 4));
    let budget = EngineBudget::new(BUDGET_BYTES, NonZeroU32::MIN).unwrap();
    let process = |limits| {
        MeasuringProcess::new(
            PathBuf::from(env!("CARGO_BIN_EXE_anet")),
            vec![MEASURE_COMMAND.into()],
            Arc::clone(&budget),
        )
        .with_limits(limits)
    };
    let limits = MeasuringLimits::default();
    let judged = process(limits).set_up_projector(&question).unwrap();
    assert!(judged.is_ok(), "{judged:?}");

    let no_time = MeasuringLimits {
        longest_run: Duration::ZERO,
        ..limits
    };
    assert_eq!(
        process(no_time).set_up_projector(&question),
        Err(MeasureError::TookTooLong(0))
    );
    let little_memory = MeasuringLimits {
        most_bytes: 1 << 20,
        ..limits
    };
    assert_eq!(
        process(little_memory).set_up_projector(&question),
        Err(MeasureError::HeldTooMuch(1 << 20))
    );

    let _others = budget
        .reserve(BUDGET_BYTES - (1 << 20), "Everything else")
        .unwrap();
    let impatient = MeasuringLimits {
        patience: Duration::ZERO,
        ..limits
    };
    let refused = process(impatient).set_up_projector(&question);
    assert!(
        matches!(refused, Err(MeasureError::NoRoom { .. })),
        "{refused:?}"
    );
}
