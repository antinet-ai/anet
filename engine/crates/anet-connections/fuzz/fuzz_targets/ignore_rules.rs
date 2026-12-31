//! Arbitrary bytes of an ignore file of a checkout (specs/0200, FIL-2, FIL-4, FIL-17). The first
//! line is a path and the rest is the rule file. Whatever they hold, reading them ends, says
//! the same of a path each time and wherever in a checkout the rule file lies, and rules that
//! are only comments name nothing.

#![no_main]

use anet_connections::decision_of_rules;
use libfuzzer_sys::fuzz_target;

const FOLDER_BELOW_THE_TOP: &str = "engine/crates/";

fuzz_target!(|bytes: &[u8]| {
    let line_end = bytes.iter().position(|byte| *byte == b'\n');
    let (path, rule_file) = bytes.split_at(line_end.unwrap_or(bytes.len()));
    let Ok(path) = std::str::from_utf8(path) else {
        return;
    };
    for is_folder in [false, true] {
        let at_the_top = decision_of_rules(rule_file, "", path, is_folder);
        let below_the_top = decision_of_rules(rule_file, FOLDER_BELOW_THE_TOP, path, is_folder);
        assert_eq!(
            at_the_top, below_the_top,
            "decided by where the rule file lies"
        );
    }
    if let Ok(rules) = std::str::from_utf8(rule_file) {
        let only_comments: String = rules.lines().map(|line| format!("#{line}\n")).collect();
        assert_eq!(
            decision_of_rules(only_comments.as_bytes(), "", path, false),
            None
        );
    }
});
