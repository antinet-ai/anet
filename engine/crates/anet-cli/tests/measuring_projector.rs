//! specs/0203: a projector set up from its header beside its model's, by the
//! task of the measuring process that `anet` starts for it. The model is the
//! one `TEST_MODEL` names, and the projectors are small ones made for its
//! width.

use anet_explain::measure::{
    ProjectorQuestion, ProjectorRefusal, read_projector_answer, set_up_projector,
    write_projector_question,
};
use anet_gguf::HeaderFile;
use anet_serve::measuring::PROJECTOR_COMMAND;
use anet_test_support::projectors::SmallProjector;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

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
