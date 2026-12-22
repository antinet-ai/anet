//! Arbitrary bytes as a connected database file and a statement on it (specs/0170, CNX-10). The
//! first line is the statement, the rest the file. Whatever they are, the call ends with a
//! result within its limit or an error, and the file is as it was.

#![no_main]

use anet_connections::{CallLimits, Database, StopSignal};
use libfuzzer_sys::fuzz_target;
use std::fs;
use std::time::Duration;

const MAX_RESULT_BYTES: usize = 2048;

fuzz_target!(|input: &[u8]| {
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
        };
        if let Ok(result) = database.call(tool, &arguments, &limits) {
            assert!(result.text.len() <= MAX_RESULT_BYTES);
        }
    }
    assert_eq!(fs::read(&path).expect("the sample is still there"), file);
    let entries = fs::read_dir(folder.path()).expect("the folder is listed");
    assert_eq!(entries.count(), 1, "something was written beside the file");
});
