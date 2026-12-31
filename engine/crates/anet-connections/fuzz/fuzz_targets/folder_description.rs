//! Arbitrary bytes as the paths of a folder's files, one in a line (specs/0201, WIC-2). Whatever
//! the names are, the description stays within its length and holds nothing but letters, digits
//! and the few marks the engine's own words and a named file may have.

#![no_main]

use anet_connections::{FolderDescription, MOST_DESCRIPTION_BYTES};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|paths: &[u8]| {
    let Some((&first, paths)) = paths.split_first() else {
        return;
    };
    let paths = String::from_utf8_lossy(paths);
    let is_whole = first % 2 == 0;
    let Some(description) = FolderDescription::of(paths.lines(), is_whole) else {
        assert!(!is_whole && paths.lines().next().is_none());
        return;
    };
    let text = description.text();
    assert!(text.len() <= MOST_DESCRIPTION_BYTES, "{}", text.len());
    assert!(
        text.chars().all(|character| character.is_alphanumeric()
            || matches!(character, ' ' | '.' | '-' | '_' | ',')),
        "{text:?}"
    );
});
