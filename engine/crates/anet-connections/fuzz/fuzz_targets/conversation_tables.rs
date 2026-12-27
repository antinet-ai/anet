//! Arbitrary text of a conversation (specs/0186, TQA-1, TQA-4 to TQA-7). Whatever it holds, the
//! tables in it are found and described within their limits, and a description copies nothing
//! where it may not.

#![no_main]

use anet_connections::{ConversationTables, FoundTables, HelperProgram};
use libfuzzer_sys::fuzz_target;

const MOST_DESCRIPTION_BYTES: usize = 4096;
/// Room for what the tool says beside the tables.
const MOST_OTHER_BYTES: usize = 2048;

fuzz_target!(|text: &str| {
    let found = FoundTables::in_texts([text]);
    assert_eq!(found, FoundTables::in_texts([text, text]), "taken twice");
    let reader = HelperProgram {
        executable: "/no/reader".into(),
        arguments: Vec::new(),
    };
    let mut left = ConversationTables::new(reader, found, MOST_DESCRIPTION_BYTES);
    while let Some(tables) = left {
        let names = tables.names_for(&serde_json::json!({ "sql": "" }));
        assert!(names.len() <= MOST_DESCRIPTION_BYTES);
        let description = tables.tool().description;
        let most_tables = tables.column_count() / 2;
        assert!(description.len() <= MOST_OTHER_BYTES + most_tables * MOST_DESCRIPTION_BYTES);
        assert!(!description.contains(['\n', '\r', '\0']), "{description:?}");
        let copies_nothing = tables.showing_text_of(|_| false).tool().description;
        assert!(!copies_nothing.contains("written '"), "{copies_nothing:?}");
        left = tables.without_the_largest();
    }
});
