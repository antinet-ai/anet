//! A reader process that misbehaves, played by a shell of the system
//! (specs/0200, FIL-9 and FIL-10).

use super::*;
use std::ffi::OsString;
use std::path::PathBuf;

const SMALL_LIMITS: ReaderLimits = ReaderLimits {
    time: Duration::from_secs(2),
    memory_bytes: 48 * 1024 * 1024,
};

fn shell_that_runs(script: &str) -> HelperProgram {
    HelperProgram {
        executable: PathBuf::from("/bin/bash"),
        arguments: vec![OsString::from("-c"), OsString::from(script)],
    }
}

fn outcome_of(script: &str) -> Result<PagesRead, DocumentRefusal> {
    let stop = StopSignal::after(Duration::from_secs(30));
    read_in_a_process(
        &shell_that_runs(script),
        DocumentKind::Pdf,
        b"%PDF-1.4 a document".to_vec(),
        SMALL_LIMITS,
        &stop,
    )
    .unwrap()
}

#[test]
fn a_reader_that_answers_in_the_agreed_form_is_believed() {
    let pages = outcome_of(
        r#"printf 'anet document reader 1\n{"Ok":{"pages":["one","two"],"pages_not_read":[],"has_lost_a_part":false}}'"#,
    )
    .unwrap();
    assert_eq!(pages.pages, ["one", "two"]);
}

#[test]
fn a_reader_that_hangs_is_ended_at_its_time() {
    let started = Instant::now();
    let outcome = outcome_of("printf 'anet document reader 1\\n'; while :; do :; done");
    assert_eq!(outcome, Err(DocumentRefusal::BeyondALimit));
    assert!(started.elapsed() < Duration::from_secs(10));
}

#[test]
fn a_reader_that_takes_too_much_memory_is_ended() {
    let started = Instant::now();
    let outcome = outcome_of(
        "printf 'anet document reader 1\\n'; x=aaaaaaaaaaaaaaaa; while :; do x=$x$x; done",
    );
    assert_eq!(outcome, Err(DocumentRefusal::BeyondALimit));
    // Well before its time was up: it was the memory that ended it.
    assert!(started.elapsed() < Duration::from_millis(1900));
}

#[test]
fn a_reader_that_ends_without_an_answer_is_a_damaged_document() {
    let outcome = outcome_of("printf 'anet document reader 1\\n'; exit 3");
    assert_eq!(outcome, Err(DocumentRefusal::Damaged));
}

#[test]
fn an_answer_of_another_form_is_refused() {
    for answer in [
        r#"{"Ok":{"pages":["one"],"pages_not_read":[],"has_lost_a_part":false,"more":1}}"#,
        r#"{"Ok":{"pages":"one"}}"#,
        r#"{"Err":"reader_not_started"}"#,
        r#"{"Err":"not_confined_here"}"#,
        "not an answer",
    ] {
        let script = format!("printf '%s' 'anet document reader 1\n{answer}'");
        assert_eq!(
            outcome_of(&script),
            Err(DocumentRefusal::Damaged),
            "{answer}"
        );
    }
    let script = r#"printf 'anet document reader 1\n{"Ok":{"pages":["\377"],"pages_not_read":[],"has_lost_a_part":false}}'"#;
    assert_eq!(outcome_of(script), Err(DocumentRefusal::Damaged));
}

#[test]
fn a_reader_may_say_that_a_document_is_locked_or_beyond_a_limit() {
    for (answer, reason) in [
        ("locked", DocumentRefusal::Locked),
        ("beyond_a_limit", DocumentRefusal::BeyondALimit),
    ] {
        let script = format!(r#"printf 'anet document reader 1\n{{"Err":"{answer}"}}'"#);
        assert_eq!(outcome_of(&script), Err(reason));
    }
}

#[test]
fn an_answer_longer_than_any_text_may_be_is_refused() {
    let outcome = outcome_of(
        "printf 'anet document reader 1\\n'; x=aaaaaaaaaaaaaaaa; while :; do printf %s%s%s%s $x $x $x $x; done",
    );
    assert_eq!(outcome, Err(DocumentRefusal::BeyondALimit));
}

#[test]
fn a_program_that_is_not_there_is_a_reader_that_did_not_start() {
    let missing = HelperProgram {
        executable: PathBuf::from("/nowhere/anet"),
        arguments: Vec::new(),
    };
    let stop = StopSignal::after(Duration::from_secs(30));
    let outcome =
        read_in_a_process(&missing, DocumentKind::Pdf, Vec::new(), SMALL_LIMITS, &stop).unwrap();
    assert_eq!(outcome, Err(DocumentRefusal::ReaderNotStarted));
    // A program that starts and is no reader says nothing a reader says.
    assert_eq!(outcome_of("exit 0"), Err(DocumentRefusal::ReaderNotStarted));
    assert_eq!(
        outcome_of("printf 'anet document reader unconfined\\n'"),
        Err(DocumentRefusal::NotConfinedHere)
    );
}

#[test]
fn a_call_that_is_stopped_ends_the_reader_and_keeps_no_verdict() {
    let stop = StopSignal::after(Duration::from_millis(200));
    let outcome = read_in_a_process(
        &shell_that_runs("printf 'anet document reader 1\\n'; while :; do :; done"),
        DocumentKind::Pdf,
        Vec::new(),
        SMALL_LIMITS,
        &stop,
    );
    assert!(matches!(outcome, Err(CallError::TimedOut)));
}

/// On Linux the reader confines itself, which `confinement_tests` shows.
#[cfg(target_os = "macos")]
#[test]
fn the_reader_reaches_no_file_and_no_socket() {
    let place = tempfile::tempdir().unwrap();
    let secret = place.path().canonicalize().unwrap().join("secret.txt");
    std::fs::write(&secret, "the secret").unwrap();
    // It may not read a file, write one, or start another program.
    let script = format!(
        "printf 'anet document reader 1\\n'; \
         if cat '{0}' >/dev/null 2>&1; then printf 'read'; fi; \
         if printf x > '{0}.new' 2>/dev/null; then printf 'wrote'; fi; \
         if /bin/ls / >/dev/null 2>&1; then printf 'ran'; fi; \
         if /usr/bin/nc -z 127.0.0.1 1 2>/dev/null; then printf 'dialled'; fi",
        secret.display()
    );
    // Whatever it could do stands in its answer, which is then of no agreed form.
    let stop = StopSignal::after(Duration::from_secs(30));
    let mut command =
        confinement::command_that_reads_only(std::path::Path::new("/bin/bash"), &[], &[]).unwrap();
    let output = command.arg("-c").arg(&script).env_clear().output().unwrap();
    assert_eq!(
        output.stdout,
        READY_LINE,
        "{:?}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(!secret.with_extension("txt.new").exists());
    stop.check().unwrap();
}

#[test]
fn a_reader_that_cannot_be_measured_is_given_a_moment_and_no_more() {
    let gone = {
        let mut ended = std::process::Command::new("/bin/bash")
            .args(["-c", "exit 0"])
            .spawn()
            .unwrap();
        ended.wait().unwrap();
        ended.id()
    };
    let mut memory = MemoryWatch {
        process_id: gone,
        max_bytes: u64::MAX,
        unmeasured_since: None,
    };
    assert!(!memory.finds_too_much());
    std::thread::sleep(MemoryWatch::LONGEST_UNMEASURED + Duration::from_millis(50));
    assert!(memory.finds_too_much());
}
