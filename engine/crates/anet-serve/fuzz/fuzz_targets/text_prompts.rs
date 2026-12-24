#![no_main]

mod fuzzer_entry;

use std::sync::OnceLock;

use anet_explain::fuzzing::FuzzedVocabulary;
use libfuzzer_sys::fuzz_target;

const CURSOR: char = '\u{1}';

static VOCABULARIES: OnceLock<Vec<FuzzedVocabulary>> = OnceLock::new();

// A completion's prompt is a file that a person edits, or a prompt that an
// editor wrote with a model's marks in it (specs/0172, FIM-13 to FIM-17).
// Whatever the text spells, only marks may steer the model. The first byte
// picks the vocabulary, and a cursor in the text picks the form.
fuzz_target!(|data: &[u8]| {
    let Some((choice, text)) = data.split_first() else {
        return;
    };
    let vocabularies = VOCABULARIES.get_or_init(FuzzedVocabulary::every);
    let vocabulary = &vocabularies[usize::from(*choice) % vocabularies.len()];
    let text = String::from_utf8_lossy(text);
    match text.split_once(CURSOR) {
        Some((before, after)) => vocabulary.read_around(before, after),
        None => vocabulary.read_raw(&text),
    }
});
