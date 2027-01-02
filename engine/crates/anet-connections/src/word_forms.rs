//! Whether a word of a file answers a word of a search, as it is or in another form, in any
//! language and with no guess which one it is (specs/0207).

use crate::words::{as_compared, finds, parts_of_name};
use rust_stemmers::{Algorithm, Stemmer};
use std::borrow::Cow;
use std::cell::OnceCell;
use std::collections::HashMap;
use unicode_normalization::UnicodeNormalization;

/// What an occurrence of the searched word itself counts, in halves of a word.
pub(crate) const HALVES_IN_A_WORD: u32 = 2;
const HALVES_IN_A_FORM: u32 = 1;

/// A word longer than this is no word of a language, and its forms are not looked for.
const MOST_CHARACTERS_WITH_FORMS: usize = 64;
const MOST_REMEMBERED_WORDS: usize = 262_144;
/// A shorter common stem says too little: the Turkish rules cut `oda`, a room, to `o`.
const LEAST_STEM_CHARACTERS: usize = 3;
/// A stem of this length is believed where it is the whole other word, as `ev` is of `evim`.
const SHORT_STEM_CHARACTERS: usize = 2;

const LANGUAGES: [Algorithm; 14] = [
    Algorithm::English,
    Algorithm::Turkish,
    Algorithm::German,
    Algorithm::French,
    Algorithm::Spanish,
    Algorithm::Italian,
    Algorithm::Portuguese,
    Algorithm::Dutch,
    Algorithm::Swedish,
    Algorithm::Danish,
    Algorithm::Norwegian,
    Algorithm::Finnish,
    Algorithm::Romanian,
    Algorithm::Hungarian,
];

/// The words of one search, and what it has learnt about the words of the files.
pub(crate) struct SearchedWords {
    words: Vec<SearchedWord>,
    stemmers: Vec<Stemmer>,
    remembered: HashMap<Box<str>, WordAnswer>,
}

enum SearchedWord {
    /// Two characters that stand side by side in a script without spaces.
    Pair([char; 2]),
    /// One character of such a script.
    Character(char),
    Spaced(SpacedWord),
}

struct SpacedWord {
    compared: String,
    plain: String,
    /// For each language, the stems of the word as typed and without its marks. Empty where
    /// its forms are not looked for.
    stems: Vec<[String; 2]>,
}

/// What a written word, with the parts of its name, adds to a passage.
#[derive(Clone, Default)]
struct WordAnswer {
    word_count: u64,
    /// The place of a searched word and the halves it is found with.
    found: Vec<(usize, u32)>,
}

impl SearchedWords {
    /// The first `most_words` different words of `query`.
    pub(crate) fn of(query: &str, most_words: usize) -> Self {
        let stemmers: Vec<Stemmer> = LANGUAGES.into_iter().map(Stemmer::create).collect();
        let query = composed(query);
        let mut words: Vec<SearchedWord> = Vec::new();
        let mut add = |word: SearchedWord| {
            if words.len() < most_words && !words.iter().any(|known| known.is(&word)) {
                words.push(word);
            }
        };
        for run in runs_of(&query) {
            match run {
                Run::Paired(run) => {
                    let characters: Vec<char> = run.chars().collect();
                    if let [character] = characters[..] {
                        add(SearchedWord::Character(character));
                    }
                    for pair in characters.windows(2) {
                        add(SearchedWord::Pair([pair[0], pair[1]]));
                    }
                }
                Run::Spaced(run) => {
                    for word in std::iter::once(run).chain(parts_of_name(run)) {
                        add(SearchedWord::Spaced(SpacedWord::of(word, &stemmers)));
                    }
                }
            }
        }
        Self {
            words,
            stemmers,
            remembered: HashMap::new(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.words.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Adds to `halves` how often each searched word is found in `text`, and returns how many
    /// words the text has.
    pub(crate) fn count_in(&mut self, text: &str, halves: &mut [u32]) -> u64 {
        runs_of(&composed(text))
            .map(|run| match run {
                Run::Paired(run) => self.count_characters(run, halves),
                Run::Spaced(run) => self.count_word(run, halves),
            })
            .sum()
    }

    fn count_characters(&self, run: &str, halves: &mut [u32]) -> u64 {
        let mut pair_count = 0;
        let mut before: Option<char> = None;
        for character in run.chars() {
            for (halves, searched) in halves.iter_mut().zip(&self.words) {
                let is_found = match searched {
                    SearchedWord::Pair([first, second]) => {
                        before == Some(*first) && character == *second
                    }
                    SearchedWord::Character(searched) => character == *searched,
                    SearchedWord::Spaced(_) => false,
                };
                *halves += u32::from(is_found) * HALVES_IN_A_WORD;
            }
            pair_count += u64::from(before.is_some());
            before = Some(character);
        }
        pair_count.max(1)
    }

    fn count_word(&mut self, word: &str, halves: &mut [u32]) -> u64 {
        if let Some(answer) = self.remembered.get(word) {
            return answer.add_to(halves);
        }
        let answer = self.answer_of(word);
        let word_count = answer.add_to(halves);
        if self.remembered.len() < MOST_REMEMBERED_WORDS && !is_too_long(word) {
            self.remembered.insert(word.into(), answer);
        }
        word_count
    }

    fn answer_of(&self, word: &str) -> WordAnswer {
        let mut answer = WordAnswer::default();
        for written in std::iter::once(word).chain(parts_of_name(word)) {
            answer.word_count += 1;
            let written = WrittenWord::of(written);
            for (place, searched) in self.words.iter().enumerate() {
                let SearchedWord::Spaced(searched) = searched else {
                    continue;
                };
                let halves = searched.halves_in(&written, &self.stemmers);
                if halves > 0 {
                    answer.found.push((place, halves));
                }
            }
        }
        answer
    }
}

impl WordAnswer {
    fn add_to(&self, halves: &mut [u32]) -> u64 {
        for (place, found) in &self.found {
            halves[*place] += found;
        }
        self.word_count
    }
}

impl SearchedWord {
    fn is(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Pair(one), Self::Pair(other)) => one == other,
            (Self::Character(one), Self::Character(other)) => one == other,
            (Self::Spaced(one), Self::Spaced(other)) => one.compared == other.compared,
            _ => false,
        }
    }
}

struct WrittenWord {
    compared: String,
    plain: String,
    has_forms: bool,
    stems: OnceCell<Vec<String>>,
}

impl WrittenWord {
    fn of(word: &str) -> Self {
        let compared = as_compared(word);
        let plain = without_marks(&compared);
        Self {
            has_forms: has_forms(&compared, &plain),
            compared,
            plain,
            stems: OnceCell::new(),
        }
    }
}

impl SpacedWord {
    fn of(word: &str, stemmers: &[Stemmer]) -> Self {
        let compared = as_compared(word);
        let plain = without_marks(&compared);
        let stems = if has_forms(&compared, &plain) {
            stemmers
                .iter()
                .map(|stemmer| [&compared, &plain].map(|word| stem_of(stemmer, word)))
                .collect()
        } else {
            Vec::new()
        };
        Self {
            compared,
            plain,
            stems,
        }
    }

    fn halves_in(&self, written: &WrittenWord, stemmers: &[Stemmer]) -> u32 {
        if self.compared == written.compared {
            HALVES_IN_A_WORD
        } else if finds(&self.compared, &written.compared)
            || self.is_another_form_of(written, stemmers)
        {
            HALVES_IN_A_FORM
        } else {
            0
        }
    }

    fn is_another_form_of(&self, written: &WrittenWord, stemmers: &[Stemmer]) -> bool {
        if self.stems.is_empty()
            || !written.has_forms
            || !self.plain.chars().take(2).eq(written.plain.chars().take(2))
        {
            return false;
        }
        if finds(&self.plain, &written.plain) {
            return true;
        }
        let written_stems = written.stems.get_or_init(|| {
            stemmers
                .iter()
                .map(|stemmer| stem_of(stemmer, &written.compared))
                .collect()
        });
        self.stems
            .iter()
            .zip(written_stems)
            .any(|(stems, written_stem)| {
                let length = written_stem.chars().count();
                (length >= LEAST_STEM_CHARACTERS && stems.contains(written_stem))
                    || (length == SHORT_STEM_CHARACTERS && *written_stem == self.plain)
                    || (written.plain.chars().count() == SHORT_STEM_CHARACTERS
                        && stems.contains(&written.plain))
            })
    }
}

fn stem_of(stemmer: &Stemmer, word: &str) -> String {
    without_marks(&as_compared(&stemmer.stem(word)))
}

/// The rules are those of languages in Latin letters, and a number has no other form.
fn has_forms(compared: &str, plain: &str) -> bool {
    !is_too_long(compared)
        && plain.starts_with(|character: char| character.is_ascii_alphabetic())
        && !compared.contains(char::is_numeric)
}

fn is_too_long(word: &str) -> bool {
    word.chars().nth(MOST_CHARACTERS_WITH_FORMS).is_some()
}

/// A Latin letter without its marks. Other scripts keep theirs, which there make another
/// letter.
fn without_marks(compared: &str) -> String {
    if compared.is_ascii() {
        return compared.to_string();
    }
    let mut plain = String::with_capacity(compared.len());
    for character in compared.chars() {
        let letter = character.nfd().next().unwrap_or(character);
        match letter {
            'ß' => plain.push_str("ss"),
            'æ' => plain.push_str("ae"),
            'œ' => plain.push_str("oe"),
            'ø' => plain.push('o'),
            'đ' => plain.push('d'),
            'ł' => plain.push('l'),
            letter if letter.is_ascii_alphabetic() => plain.push(letter),
            _ => plain.push(character),
        }
    }
    plain
}

/// `text` with each letter and its marks as one character where there is one.
fn composed(text: &str) -> Cow<'_, str> {
    if text.is_ascii() || unicode_normalization::is_nfc(text) {
        Cow::Borrowed(text)
    } else {
        Cow::Owned(text.nfc().collect())
    }
}

/// A stretch of letters and digits in one way of writing.
enum Run<'text> {
    /// In characters that put no spaces between words, or join endings to them.
    Paired(&'text str),
    Spaced(&'text str),
}

fn runs_of(text: &str) -> impl Iterator<Item = Run<'_>> {
    text.split(|character: char| !character.is_alphanumeric())
        .filter(|stretch| !stretch.is_empty())
        .flat_map(|stretch| {
            let mut rest = stretch;
            std::iter::from_fn(move || {
                let is_first_paired = is_paired(rest.chars().next()?);
                let end = rest
                    .find(|character| is_paired(character) != is_first_paired)
                    .unwrap_or(rest.len());
                let (run, after) = rest.split_at(end);
                rest = after;
                Some(if is_first_paired {
                    Run::Paired(run)
                } else {
                    Run::Spaced(run)
                })
            })
        })
}

/// Whether a character belongs to Chinese, Japanese or Korean, whose words are searched as
/// pairs of characters.
fn is_paired(character: char) -> bool {
    matches!(
        character,
        '\u{3005}'..='\u{3007}'
            | '\u{3040}'..='\u{30ff}'
            | '\u{31f0}'..='\u{31ff}'
            | '\u{3400}'..='\u{4dbf}'
            | '\u{4e00}'..='\u{9fff}'
            | '\u{ac00}'..='\u{d7a3}'
            | '\u{f900}'..='\u{faff}'
            | '\u{ff66}'..='\u{ff9f}'
            | '\u{20000}'..='\u{3ffff}'
    )
}

/// The halves each word of `query` is found with in `text`.
#[cfg(any(test, fuzzing))]
pub fn halves_found(query: &str, text: &str) -> Vec<u32> {
    let mut searched = SearchedWords::of(query, usize::MAX);
    let mut halves = vec![0; searched.len()];
    searched.count_in(text, &mut halves);
    halves
}

#[cfg(test)]
#[path = "word_forms_tests.rs"]
mod tests;
