//! What a task asks and how the program tells a right answer from a wrong
//! one (specs/0173, Measurement B).

use super::seeded::SeededNumbers;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Task {
    Retrieval,
    Code,
    Reasoning,
}

impl Task {
    pub(super) const ALL: [Self; 3] = [Self::Retrieval, Self::Code, Self::Reasoning];

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Retrieval => "retrieval",
            Self::Code => "code",
            Self::Reasoning => "reasoning",
        }
    }
}

/// What the answer has to hold to be right.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Expected {
    /// Exactly these numbers of the length the facts have, in this order.
    Numbers(Vec<u32>),
    /// The answer's last number.
    LastNumber(i64),
    /// This text, whatever the spaces and the marks around it.
    Text(String),
    /// This name as a word of its own.
    Name(String),
}

pub(super) struct Question {
    pub(super) text: String,
    pub(super) expected: Expected,
}

/// A text with the questions about it; a reasoning problem has no text.
pub(super) struct Document {
    pub(super) text: String,
    pub(super) questions: Vec<Question>,
}

pub(super) const FACT_LOWEST: u32 = 10_000;
pub(super) const FACT_HIGHEST: u32 = 99_999;

impl Expected {
    pub(super) fn is_met_by(&self, answer: &str) -> bool {
        match self {
            Self::Numbers(expected) => {
                let mut told: Vec<i64> = numbers_of(answer)
                    .into_iter()
                    .filter(|number| {
                        (i64::from(FACT_LOWEST)..=i64::from(FACT_HIGHEST)).contains(number)
                    })
                    .collect();
                if expected.len() == 1 {
                    told.dedup();
                }
                told.iter()
                    .copied()
                    .eq(expected.iter().copied().map(i64::from))
            }
            Self::LastNumber(expected) => numbers_of(answer).last() == Some(expected),
            Self::Text(expected) => without_spaces(answer).contains(&without_spaces(expected)),
            Self::Name(expected) => words_of(answer).any(|word| word == expected),
        }
    }
}

/// The whole numbers of a text; a comma between three digits belongs to
/// its number.
fn numbers_of(text: &str) -> Vec<i64> {
    let characters: Vec<char> = text.chars().collect();
    let mut numbers = Vec::new();
    let mut index = 0;
    while index < characters.len() {
        if !characters[index].is_ascii_digit() {
            index += 1;
            continue;
        }
        let is_negative = index > 0
            && characters[index - 1] == '-'
            && (index < 2 || !characters[index - 2].is_alphanumeric());
        let mut digits = String::new();
        while index < characters.len() {
            let groups_digits = characters[index] == ','
                && characters.len() > index + 3
                && characters[index + 1..=index + 3]
                    .iter()
                    .all(char::is_ascii_digit)
                && !characters.get(index + 4).is_some_and(char::is_ascii_digit);
            if characters[index].is_ascii_digit() {
                digits.push(characters[index]);
            } else if !groups_digits {
                break;
            }
            index += 1;
        }
        if let Ok(number) = digits.parse::<i64>() {
            numbers.push(if is_negative { -number } else { number });
        }
    }
    numbers
}

fn without_spaces(text: &str) -> String {
    text.chars()
        .filter(|character| !character.is_whitespace() && *character != '`')
        .collect()
}

pub(super) fn words_of(text: &str) -> impl Iterator<Item = &str> {
    text.split(|character: char| !character.is_alphanumeric() && character != '_')
        .filter(|word| !word.is_empty())
}

/// Made-up names of six letters, none of them twice.
pub(super) struct Names {
    given: HashSet<String>,
}

impl Names {
    pub(super) fn new() -> Self {
        Self {
            given: HashSet::new(),
        }
    }

    pub(super) fn next(&mut self, numbers: &mut SeededNumbers) -> String {
        const CONSONANTS: &[u8] = b"BDFGKLMNPRSTVZ";
        const VOWELS: &[u8] = b"AEIOU";
        loop {
            let name: String = (0..6)
                .map(|place| {
                    let letters = if place % 2 == 0 { CONSONANTS } else { VOWELS };
                    char::from(letters[numbers.below(letters.len())])
                })
                .collect();
            if self.given.insert(name.clone()) {
                return name;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_right_answer_is_told_from_a_wrong_one() {
        let one = Expected::Numbers(vec![48_213]);
        assert!(one.is_met_by("The code is **48213**. So: 48,213"));
        assert!(!one.is_met_by("48214"));
        assert!(!one.is_met_by("Either 48213 or 48214."));
        assert!(!one.is_met_by(""));
        let two = Expected::Numbers(vec![11_111, 22_222]);
        assert!(two.is_met_by("1. 11111\n2. 22222"));
        assert!(!two.is_met_by("22222, 11111"));
        assert!(!two.is_met_by("11111"));
        let last = Expected::LastNumber(-1_204);
        assert!(last.is_met_by("3 + 4 = 7, then Answer: -1,204."));
        assert!(!last.is_met_by("Answer: 1204"));
        assert!(Expected::LastNumber(5).is_met_by("10-5 leaves\nAnswer: 5"));
        let signature = Expected::Text("fn load(path: &Path) -> u32".to_string());
        assert!(signature.is_met_by("```rust\npub fn load(\n  path: &Path) -> u32 {\n```"));
        assert!(!signature.is_met_by("fn load(path: &str) -> u32"));
        let name = Expected::Name("read_all".to_string());
        assert!(name.is_met_by("It is `read_all()`."));
        assert!(!name.is_met_by("read_all_files"));
    }

    #[test]
    fn names_are_never_given_twice() {
        let mut numbers = SeededNumbers::new(3);
        let mut names = Names::new();
        let given: HashSet<String> = (0..500).map(|_| names.next(&mut numbers)).collect();
        assert_eq!(given.len(), 500);
    }
}
