//! Arbitrary bytes as a connected database file and a statement on it (specs/0170, CNX-10). The
//! first line is the statement, the rest the file. Whatever they are, the call ends with a
//! result within its limit or an error, and the file is as it was.

#![no_main]

use anet_connections::{CallLimits, Database, ProgramDeaths, StopSignal};
use libfuzzer_sys::fuzz_target;
use std::fs;
use std::panic;
use std::sync::Once;
use std::time::Duration;

const MAX_RESULT_BYTES: usize = 2048;

/// The database library panics inside its callbacks on a name that is not text, catches that
/// itself and refuses the statement. The fuzzer would take any panic for a crash.
fn let_the_library_catch_its_own_panics() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let end_the_run = panic::take_hook();
        panic::set_hook(Box::new(move |panic| {
            let is_in_a_callback = panic
                .location()
                .is_some_and(|location| location.file().ends_with("/src/hooks/mod.rs"));
            if !is_in_a_callback {
                end_the_run(panic);
            }
        }));
    });
}

fuzz_target!(|input: &[u8]| {
    let_the_library_catch_its_own_panics();
    let Some(end) = input.iter().position(|byte| *byte == b'\n') else {
        return;
    };
    let Ok(statement) = std::str::from_utf8(&input[..end]) else {
        return;
    };
    let file = &input[end + 1..];
    let folder = tempfile::tempdir().expect("a temporary folder");
    let path = folder
        .path()
        .canonicalize()
        .expect("its real path")
        .join("sample.db");
    fs::write(&path, file).expect("the sample is written");

    let database = Database::new(path.clone());
    for (tool, arguments) in [
        ("tables", serde_json::json!({})),
        ("query", serde_json::json!({ "sql": statement })),
    ] {
        let limits = CallLimits {
            max_result_bytes: MAX_RESULT_BYTES,
            stop: StopSignal::after(Duration::from_secs(1)),
            deaths: ProgramDeaths::default(),
            passages_not_shown: Vec::new(),
            passages_shown_before: Vec::new(),
        };
        if let Ok(result) = database.call(tool, &arguments, &limits) {
            assert!(result.text.len() <= MAX_RESULT_BYTES);
        }
    }
    assert_eq!(fs::read(&path).expect("the sample is still there"), file);
    let entries = fs::read_dir(folder.path()).expect("the folder is listed");
    assert_eq!(entries.count(), 1, "something was written beside the file");
});
