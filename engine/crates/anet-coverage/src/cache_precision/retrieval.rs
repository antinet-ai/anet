//! Facts hidden in long prose and questions that ask for them (specs/0173,
//! Measurement B, task 1): one fact, eight facts at once, or a chain of
//! four assignments.

use super::items::{Document, Expected, FACT_HIGHEST, FACT_LOWEST, Names, Question};
use super::seeded::SeededNumbers;

/// Where the facts lie in the text, in hundredths of its paragraphs.
const FACT_DEPTHS: [usize; 5] = [10, 30, 50, 70, 90];
const FACTS_AT_ONCE: usize = 8;
const CHAIN_LENGTH: usize = 4;
const ANSWER_WITH_NUMBERS: &str = "Answer with nothing but the number or numbers.";

/// A sentence and the depth it is put at.
struct Fact {
    sentence: String,
    depth: usize,
}

/// Questions and the facts they and their false leads need.
pub(super) struct Facts {
    questions: Vec<Question>,
    facts: Vec<Fact>,
}

impl Facts {
    /// Every fact, for its length in tokens.
    pub(super) fn text(&self) -> String {
        let sentences: Vec<&str> = self
            .facts
            .iter()
            .map(|fact| fact.sentence.as_str())
            .collect();
        sentences.join("\n\n")
    }

    pub(super) fn hidden_in(self, prose: &str, numbers: &mut SeededNumbers) -> Document {
        Document {
            text: with_facts(prose, self.facts, numbers),
            questions: self.questions,
        }
    }
}

/// `question_count` questions, each with `false_leads` more facts of its
/// own form that answer nothing.
pub(super) fn write_facts(
    first_item: usize,
    question_count: usize,
    false_leads: usize,
    numbers: &mut SeededNumbers,
) -> Facts {
    let mut writer = FactWriter {
        numbers,
        names: Names::new(),
        facts: Vec::new(),
    };
    let mut questions = Vec::with_capacity(question_count);
    for item in first_item..first_item + question_count {
        questions.push(match item % 4 {
            0 => writer.one_fact(item / 4),
            1 => writer.facts_at_once(),
            _ => writer.chain(),
        });
        for _ in 0..false_leads {
            match item % 4 {
                0 => drop(writer.one_fact(item / 4)),
                1 => drop(writer.facts_at_once()),
                _ => drop(writer.chain()),
            }
        }
    }
    Facts {
        questions,
        facts: writer.facts,
    }
}

struct FactWriter<'numbers> {
    numbers: &'numbers mut SeededNumbers,
    names: Names,
    facts: Vec<Fact>,
}

impl FactWriter<'_> {
    fn name(&mut self) -> String {
        self.names.next(self.numbers)
    }

    fn value(&mut self) -> u32 {
        self.numbers.between(FACT_LOWEST, FACT_HIGHEST)
    }

    fn put(&mut self, sentence: String, depth: usize) {
        self.facts.push(Fact { sentence, depth });
    }

    fn one_fact(&mut self, turn: usize) -> Question {
        let (name, value) = (self.name(), self.value());
        self.put(
            format!("The access code of {name} is {value}."),
            FACT_DEPTHS[turn % FACT_DEPTHS.len()],
        );
        Question {
            text: format!("What is the access code of {name}? {ANSWER_WITH_NUMBERS}"),
            expected: Expected::Numbers(vec![value]),
        }
    }

    fn facts_at_once(&mut self) -> Question {
        let station = self.name();
        let mut values = Vec::with_capacity(FACTS_AT_ONCE);
        for slot in 1..=FACTS_AT_ONCE {
            let value = self.value();
            values.push(value);
            let depth = FACT_DEPTHS[self.numbers.below(FACT_DEPTHS.len())];
            self.put(
                format!("Station {station} holds {value} in slot {slot}."),
                depth,
            );
        }
        Question {
            text: format!(
                "Which numbers does station {station} hold in slots 1 to {FACTS_AT_ONCE}? List them in the order of the slots. {ANSWER_WITH_NUMBERS}"
            ),
            expected: Expected::Numbers(values),
        }
    }

    fn chain(&mut self) -> Question {
        let value = self.value();
        let mut told = self.name();
        let depth = FACT_DEPTHS[self.numbers.below(FACT_DEPTHS.len())];
        self.put(format!("The variable {told} is set to {value}."), depth);
        for _ in 1..CHAIN_LENGTH {
            let next = self.name();
            let depth = FACT_DEPTHS[self.numbers.below(FACT_DEPTHS.len())];
            self.put(
                format!("The variable {next} is set to the value of the variable {told}."),
                depth,
            );
            told = next;
        }
        Question {
            text: format!("What is the value of the variable {told}? {ANSWER_WITH_NUMBERS}"),
            expected: Expected::Numbers(vec![value]),
        }
    }
}

fn with_facts(prose: &str, mut facts: Vec<Fact>, numbers: &mut SeededNumbers) -> String {
    let paragraphs: Vec<&str> = prose
        .split("\n\n")
        .filter(|paragraph| !paragraph.trim().is_empty())
        .collect();
    numbers.shuffle(&mut facts);
    let mut text = String::with_capacity(prose.len() * 2);
    for (index, paragraph) in paragraphs.iter().enumerate() {
        text.push_str(paragraph);
        text.push_str("\n\n");
        for fact in facts
            .iter()
            .filter(|fact| (paragraphs.len() * fact.depth).div_ceil(100) == index + 1)
        {
            text.push_str(&fact.sentence);
            text.push_str("\n\n");
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document_of(
        prose: &str,
        first_item: usize,
        questions: usize,
        false_leads: usize,
        seed: u64,
    ) -> Document {
        let mut numbers = SeededNumbers::new(seed);
        write_facts(first_item, questions, false_leads, &mut numbers).hidden_in(prose, &mut numbers)
    }

    #[test]
    fn every_fact_is_in_the_text_and_the_kinds_are_shared_out_as_the_spec_says() {
        let prose: String = (0..100)
            .map(|part| format!("Paragraph {part}.\n\n"))
            .collect();
        let document = document_of(&prose, 0, 20, 1, 1);
        assert_eq!(document.questions.len(), 20);
        let at_once = document
            .questions
            .iter()
            .filter(|question| matches!(&question.expected, Expected::Numbers(all) if all.len() == FACTS_AT_ONCE))
            .count();
        assert_eq!(at_once, 5);
        let chains = document
            .questions
            .iter()
            .filter(|question| question.text.contains("variable"))
            .count();
        assert_eq!(chains, 10);
        for question in &document.questions {
            let Expected::Numbers(values) = &question.expected else {
                panic!("a retrieval question expects numbers");
            };
            for value in values {
                assert!(document.text.contains(&value.to_string()));
            }
        }
        let first_fact = document.text.find("The access code of").unwrap();
        assert!(document.text[..first_fact].contains("Paragraph 9."));
        assert!(!document.text[..first_fact].contains("Paragraph 10."));
        // The same seed writes the same document.
        let again = document_of(&prose, 0, 20, 1, 1);
        assert_eq!(document.text, again.text);
    }
}
