#![no_main]

mod fuzzer_entry;

use anet_explain::grammar_engine::check_json_schema;
use libfuzzer_sys::fuzz_target;

// A caller's `response_format` schema and a tool's parameters reach the
// grammar engine (specs/0063, ESC-2), so compiling any JSON value as a
// schema must end in a grammar or a refusal, never a panic, a hang or
// unbounded memory. The service bounds a schema's bytes and depth before
// this point; the input size limit of a run stands in for that bound.
fuzz_target!(|data: &[u8]| {
    if let Ok(schema) = serde_json::from_slice::<serde_json::Value>(data) {
        // Either outcome is fine here; only a crash is a finding.
        let _ = check_json_schema(&schema);
    }
});
