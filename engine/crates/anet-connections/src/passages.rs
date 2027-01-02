//! Finds the passages of many texts that answer a search best.
//!
//! A passage is a paragraph, or a part of a long one. Passages are ranked by BM25: a word
//! counts more when few passages hold it, and a passage more when it is short for the words
//! it holds.

use crate::call::{CallError, StopSignal};
use crate::word_forms::{HALVES_IN_A_WORD, SearchedWords};
use std::ops::Range;

const MAX_PASSAGE_BYTES: usize = 1200;
const MAX_SEARCH_WORDS: usize = 16;
/// The found passages kept while more texts are read; past twice as many,
/// the worst are dropped.
const KEPT_PASSAGES: usize = 1024;

/// How fast more of the same word stops counting, and how much a passage's
/// length counts: the usual values of BM25.
const REPEATED_WORD_SATURATION: f64 = 1.2;
const LENGTH_WEIGHT: f64 = 0.75;

pub(crate) struct PassageSearch {
    searched_words: SearchedWords,
    /// For each searched word, the passages that hold it.
    passages_with_word: Vec<u64>,
    passage_count: u64,
    word_count: u64,
    found: Vec<FoundPassage>,
}

#[derive(Debug)]
pub(crate) struct FoundPassage {
    pub(crate) file: String,
    pub(crate) first_line: usize,
    pub(crate) last_line: usize,
    pub(crate) text: String,
    /// How often each searched word occurs in it, in halves of a word: one in another form
    /// counts half.
    halves_found: Vec<u32>,
    word_count: u64,
}

impl PassageSearch {
    /// `None` where `query` holds no word.
    pub(crate) fn of(query: &str) -> Option<Self> {
        let searched_words = SearchedWords::of(query, MAX_SEARCH_WORDS);
        if searched_words.is_empty() {
            return None;
        }
        Some(Self {
            passages_with_word: vec![0; searched_words.len()],
            searched_words,
            passage_count: 0,
            word_count: 0,
            found: Vec::new(),
        })
    }

    /// Looks through one file. The words of its path count for each of its
    /// passages, since a file's name often says what it is about.
    pub(crate) fn read(
        &mut self,
        file: &str,
        text: &str,
        stop: &StopSignal,
    ) -> Result<(), CallError> {
        let mut halves_in_path = vec![0; self.searched_words.len()];
        self.searched_words.count_in(file, &mut halves_in_path);
        for passage in passages_of(text) {
            stop.check()?;
            let passage_text = &text[passage.bytes.clone()];
            let mut halves_found = halves_in_path.clone();
            let word_count = self
                .searched_words
                .count_in(passage_text, &mut halves_found);
            self.passage_count += 1;
            self.word_count += word_count;
            if halves_found.iter().all(|halves| *halves == 0) {
                continue;
            }
            for (passages, halves) in self.passages_with_word.iter_mut().zip(&halves_found) {
                *passages += u64::from(*halves > 0);
            }
            self.found.push(FoundPassage {
                file: file.to_string(),
                first_line: passage.first_line,
                last_line: passage.last_line,
                text: passage_text.to_string(),
                halves_found,
                word_count,
            });
        }
        if self.found.len() > 2 * KEPT_PASSAGES {
            self.sort_found();
            self.found.truncate(KEPT_PASSAGES);
        }
        Ok(())
    }

    /// The found passages, the best first.
    pub(crate) fn finish(mut self) -> Vec<FoundPassage> {
        self.sort_found();
        self.found
    }

    fn sort_found(&mut self) {
        let mut scored: Vec<(f64, FoundPassage)> = std::mem::take(&mut self.found)
            .into_iter()
            .map(|passage| (self.score(&passage), passage))
            .collect();
        scored.sort_by(|(left_score, left), (right_score, right)| {
            right_score
                .total_cmp(left_score)
                .then_with(|| place_of(left).cmp(&place_of(right)))
        });
        self.found = scored.into_iter().map(|(_, passage)| passage).collect();
    }

    fn score(&self, passage: &FoundPassage) -> f64 {
        let passage_count = self.passage_count as f64;
        let mean_length = (self.word_count as f64 / passage_count).max(1.0);
        let length = passage.word_count as f64 / mean_length;
        let length_factor = 1.0 - LENGTH_WEIGHT + LENGTH_WEIGHT * length;
        passage
            .halves_found
            .iter()
            .zip(&self.passages_with_word)
            .map(|(halves, passages_with_word)| {
                let count = f64::from(*halves) / f64::from(HALVES_IN_A_WORD);
                let with_word = *passages_with_word as f64;
                let rarity = (1.0 + (passage_count - with_word + 0.5) / (with_word + 0.5)).ln();
                rarity * count * (REPEATED_WORD_SATURATION + 1.0)
                    / (count + REPEATED_WORD_SATURATION * length_factor)
            })
            .sum()
    }
}

fn place_of(passage: &FoundPassage) -> (&str, usize) {
    (&passage.file, passage.first_line)
}

#[derive(Debug, PartialEq, Eq)]
struct PassagePlace {
    bytes: Range<usize>,
    first_line: usize,
    last_line: usize,
}

/// Splits a text at its blank lines, and what is still too long after a line,
/// or inside one where the line alone is too long.
fn passages_of(text: &str) -> Vec<PassagePlace> {
    let mut passages = Vec::new();
    let mut open: Option<PassagePlace> = None;
    let mut line_start = 0;
    for (index, line) in text.split_inclusive('\n').enumerate() {
        let line_number = index + 1;
        let line_end = line_start + line.trim_end().len();
        let is_blank = line_end == line_start;
        let is_full = open
            .as_ref()
            .is_some_and(|passage| line_end - passage.bytes.start > MAX_PASSAGE_BYTES);
        if is_blank || is_full {
            passages.extend(open.take());
        }
        if !is_blank {
            match &mut open {
                Some(passage) => {
                    passage.bytes.end = line_end;
                    passage.last_line = line_number;
                }
                None => {
                    let mut start = line_start;
                    while line_end - start > MAX_PASSAGE_BYTES {
                        let end = cut_between_words(text, start);
                        passages.push(PassagePlace {
                            bytes: start..end,
                            first_line: line_number,
                            last_line: line_number,
                        });
                        start = end;
                    }
                    open = Some(PassagePlace {
                        bytes: start..line_end,
                        first_line: line_number,
                        last_line: line_number,
                    });
                }
            }
        }
        line_start += line.len();
    }
    passages.extend(open);
    passages
}

/// Where a passage that starts at `start` in a long line ends: after the last
/// space that fits, or between two characters where there is none.
fn cut_between_words(text: &str, start: usize) -> usize {
    let limit = text.floor_char_boundary(start + MAX_PASSAGE_BYTES);
    text[start..limit]
        .rfind(' ')
        .map_or(limit, |space| start + space + 1)
}

#[cfg(test)]
#[path = "passages_tests.rs"]
mod tests;
