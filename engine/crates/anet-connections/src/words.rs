//! Words as a search compares them, in any language that separates words.

use std::collections::BTreeSet;

/// The shortest word that also finds longer words starting with it, so that
/// "contract" finds "contracts" and "sözleşme" finds "sözleşmesi".
const MIN_STEM_CHARACTERS: usize = 4;

/// The words of `text` in lower case. Every Turkish i, dotted or not,
/// becomes the same letter, so that a word is found however it was typed. A
/// name with capitals inside it, as code writes them, is followed by its
/// parts, so that `readText` is found by "text" too (specs/0200, FIL-7).
fn words_of(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|character: char| !character.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .flat_map(|word| {
            std::iter::once(word)
                .chain(parts_of_name(word))
                .map(as_compared)
        })
}

pub(crate) fn as_compared(word: &str) -> String {
    word.chars()
        .flat_map(char::to_lowercase)
        .filter(|character| *character != '\u{307}')
        .map(|character| if character == 'ı' { 'i' } else { character })
        .collect()
}

/// The parts of a name that is written with capitals inside it: `readText`
/// is `read` and `Text`, and `HTTPServer` is `HTTP` and `Server`. A plural of
/// capitals such as `PDFs` stays whole, since a capital begins a part only
/// before two small letters or after a small letter or a digit. A word of
/// one part has none, and costs no allocation.
pub(crate) fn parts_of_name(word: &str) -> Vec<&str> {
    if !word.chars().skip(1).any(char::is_uppercase) {
        return Vec::new();
    }
    let characters: Vec<(usize, char)> = word.char_indices().collect();
    let is_small = |position: usize| {
        characters
            .get(position)
            .is_some_and(|(_, character)| character.is_lowercase())
    };
    let mut parts = Vec::new();
    let mut part_start = 0;
    for position in 1..characters.len() {
        let (byte_index, character) = characters[position];
        let (_, before) = characters[position - 1];
        let begins_a_part = character.is_uppercase()
            && (!before.is_uppercase() || (is_small(position + 1) && is_small(position + 2)));
        if begins_a_part {
            parts.push(&word[part_start..byte_index]);
            part_start = byte_index;
        }
    }
    if parts.is_empty() {
        return parts;
    }
    parts.push(&word[part_start..]);
    parts
}

/// Whether a word of a text answers a word of a search.
pub(crate) fn finds(searched: &str, written: &str) -> bool {
    if searched == written {
        return true;
    }
    let (shorter, longer) = if searched.len() <= written.len() {
        (searched, written)
    } else {
        (written, searched)
    };
    shorter.chars().count() >= MIN_STEM_CHARACTERS
        && !shorter.chars().any(char::is_numeric)
        && longer.starts_with(shorter)
}

/// How many different words of `question` a word of `text` answers.
pub fn shared_word_count(question: &str, text: &str) -> usize {
    let asked: BTreeSet<String> = words_of(question).collect();
    let written: BTreeSet<String> = words_of(text).collect();
    asked
        .iter()
        .filter(|asked| written.iter().any(|written| finds(asked, written)))
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_are_compared_without_case_or_punctuation() {
        let words: Vec<String> = words_of("The LEASE, §4: İstanbul ışık").collect();
        assert_eq!(words, ["the", "lease", "4", "istanbul", "işik"]);
    }

    #[test]
    fn a_name_with_capitals_inside_is_also_its_parts() {
        let words = |text: &str| words_of(text).collect::<Vec<String>>();
        assert_eq!(words("readText"), ["readtext", "read", "text"]);
        assert_eq!(words("read_text"), ["read", "text"]);
        assert_eq!(words("HTTPServer"), ["httpserver", "http", "server"]);
        assert_eq!(
            words("XMLHttpRequest2"),
            ["xmlhttprequest2", "xml", "http", "request2"]
        );
        assert_eq!(words("Sha256Digest"), ["sha256digest", "sha256", "digest"]);
        assert_eq!(words("ışıkAçık"), ["işikaçik", "işik", "açik"]);
    }

    #[test]
    fn a_word_of_prose_stays_one_word() {
        let words = |text: &str| words_of(text).collect::<Vec<String>>();
        assert_eq!(
            words("PDFs URLs LEASE Lease İstanbul"),
            ["pdfs", "urls", "lease", "lease", "istanbul"]
        );
        assert_eq!(shared_word_count("Text", "fn read_text()"), 1);
        assert_eq!(shared_word_count("text", "let x = readText();"), 1);
    }

    #[test]
    fn a_word_finds_its_longer_forms_but_a_number_only_itself() {
        assert!(finds("contract", "contracts"));
        assert!(finds("contracts", "contract"));
        assert!(finds("sözleşme", "sözleşmesi"));
        assert!(!finds("car", "carpet"));
        assert!(!finds("2024", "20241"));
        assert!(finds("2024", "2024"));
    }
}
