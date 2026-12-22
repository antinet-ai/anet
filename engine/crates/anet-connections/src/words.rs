//! Words as a search compares them, in any language that separates words.

use std::collections::BTreeSet;

/// The shortest word that also finds longer words starting with it, so that
/// "contract" finds "contracts" and "sözleşme" finds "sözleşmesi".
const MIN_STEM_CHARACTERS: usize = 4;

/// The words of `text` in lower case. Every Turkish i, dotted or not,
/// becomes the same letter, so that a word is found however it was typed.
pub(crate) fn words_of(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|character: char| !character.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(|word| {
            word.chars()
                .flat_map(char::to_lowercase)
                .filter(|character| *character != '\u{307}')
                .map(|character| if character == 'ı' { 'i' } else { character })
                .collect()
        })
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
    fn a_word_finds_its_longer_forms_but_a_number_only_itself() {
        assert!(finds("contract", "contracts"));
        assert!(finds("contracts", "contract"));
        assert!(finds("sözleşme", "sözleşmesi"));
        assert!(!finds("car", "carpet"));
        assert!(!finds("2024", "20241"));
        assert!(finds("2024", "2024"));
    }
}
