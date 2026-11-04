//! Turns the password blocklist (specs/0014, ACC-6) into the form the
//! engine searches: NFC-normalised, lower-cased, deduplicated and sorted,
//! one entry per line, so the check at runtime is one binary search.

use std::collections::BTreeSet;
use std::path::PathBuf;
use unicode_normalization::UnicodeNormalization;

const BLOCKLIST_SOURCE: &str = "src/access/blocklist.txt";
const BLOCKLIST_OUTPUT: &str = "password-blocklist.txt";

fn main() {
    println!("cargo:rerun-if-changed={BLOCKLIST_SOURCE}");
    let source = std::fs::read_to_string(BLOCKLIST_SOURCE)
        .unwrap_or_else(|error| panic!("could not read {BLOCKLIST_SOURCE}: {error}"));
    let entries: BTreeSet<String> = source
        .lines()
        .map(|line| line.nfc().collect::<String>().to_lowercase())
        .filter(|entry| !entry.is_empty())
        .collect();
    if entries.len() < 1000 {
        panic!(
            "{BLOCKLIST_SOURCE} holds {} entries; the blocklist is meant to hold the 100,000 most common passwords",
            entries.len()
        );
    }
    let mut output = String::with_capacity(source.len());
    for entry in &entries {
        output.push_str(entry);
        output.push('\n');
    }
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR is set by cargo"));
    let output_path = out_dir.join(BLOCKLIST_OUTPUT);
    std::fs::write(&output_path, output)
        .unwrap_or_else(|error| panic!("could not write {}: {error}", output_path.display()));
}
