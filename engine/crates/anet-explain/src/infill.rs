//! Which models can fill in the middle and how each writes such a prompt
//! (specs/0172, FIM-13 to FIM-17, FIM-20 to FIM-22 and FIM-30).
//!
//! The order of a model's marks stands in no file, and a prompt in the wrong
//! order gives poor text and no error. So the order is kept here for each
//! family, and a family enters only with a test of its exact tokens.

use std::collections::HashSet;

use anet_gguf::{GgufHeader, MetadataArray, MetadataValue};
use serde::{Deserialize, Serialize};

const TOKENS_KEY: &str = "tokenizer.ggml.tokens";
const NAME_KEYS: [&str; 2] = ["general.name", "general.basename"];
const TAGS_KEY: &str = "general.tags";
const BASE_MODEL_PREFIX: &str = "general.base_model.";
const BASE_MODEL_NAME_SUFFIX: &str = ".name";

/// One mark by its exact text in the vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Mark {
    pub(crate) text: &'static str,
    /// How editors write it, where that differs from the vocabulary.
    pub(crate) editors_text: Option<&'static str>,
}

const fn mark(text: &'static str) -> Mark {
    Mark {
        text,
        editors_text: None,
    }
}

const fn mark_written_as(text: &'static str, editors_text: &'static str) -> Mark {
    Mark {
        text,
        editors_text: Some(editors_text),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Order {
    PrefixFirst,
    /// Taken only in a prompt whose sender wrote the marks.
    SuffixFirst,
}

#[derive(Debug)]
struct Family {
    /// What a site's settings and the catalog call it.
    name: &'static str,
    /// What a file's own names and tags hold, in the form of
    /// [`words_of`].
    stated_by: &'static [&'static str],
    order: Order,
    prefix: Mark,
    suffix: Mark,
    middle: Option<Mark>,
    /// Marks for padding, repositories and further files, which a prompt may
    /// hold and an answer may not.
    further: &'static [Mark],
}

impl Family {
    fn position_marks(&self) -> impl Iterator<Item = Mark> {
        [Some(self.prefix), Some(self.suffix), self.middle]
            .into_iter()
            .flatten()
    }

    fn every_mark(&self) -> impl Iterator<Item = Mark> {
        self.position_marks().chain(self.further.iter().copied())
    }

    fn is_held_by(&self, holds: &impl Fn(&str) -> bool) -> bool {
        self.position_marks().all(|mark| holds(mark.text))
    }

    fn is_stated_in(&self, names: &[String]) -> bool {
        names
            .iter()
            .any(|name| self.stated_by.iter().any(|family| name.contains(family)))
    }
}

const BAR_PREFIX: Mark = mark("<|fim_prefix|>");
const BAR_SUFFIX: Mark = mark("<|fim_suffix|>");
const BAR_MIDDLE: Mark = mark("<|fim_middle|>");
const ANGLE_PREFIX: Mark = mark("<fim_prefix>");
const ANGLE_SUFFIX: Mark = mark("<fim_suffix>");
const ANGLE_MIDDLE: Mark = mark("<fim_middle>");

static FAMILIES: [Family; 10] = [
    Family {
        name: "qwen-coder",
        stated_by: &["-qwen2-5-coder-", "-qwen3-coder-", "-qwen-coder-"],
        order: Order::PrefixFirst,
        prefix: BAR_PREFIX,
        suffix: BAR_SUFFIX,
        middle: Some(BAR_MIDDLE),
        further: &[
            mark("<|fim_pad|>"),
            mark("<|repo_name|>"),
            mark("<|file_sep|>"),
        ],
    },
    Family {
        name: "granite-4",
        stated_by: &["-granite-4-"],
        order: Order::PrefixFirst,
        prefix: BAR_PREFIX,
        suffix: BAR_SUFFIX,
        middle: Some(BAR_MIDDLE),
        further: &[
            mark("<|fim_pad|>"),
            mark("<|reponame|>"),
            mark("<|filename|>"),
        ],
    },
    Family {
        name: "codegemma",
        stated_by: &["-codegemma-"],
        order: Order::PrefixFirst,
        prefix: BAR_PREFIX,
        suffix: BAR_SUFFIX,
        middle: Some(BAR_MIDDLE),
        further: &[mark("<|file_separator|>")],
    },
    Family {
        name: "starcoder2",
        stated_by: &["-starcoder2-"],
        order: Order::PrefixFirst,
        prefix: ANGLE_PREFIX,
        suffix: ANGLE_SUFFIX,
        middle: Some(ANGLE_MIDDLE),
        further: &[
            mark("<fim_pad>"),
            mark("<repo_name>"),
            mark("<file_sep>"),
        ],
    },
    Family {
        name: "granite-3.3",
        stated_by: &["-granite-3-3-"],
        order: Order::PrefixFirst,
        prefix: ANGLE_PREFIX,
        suffix: ANGLE_SUFFIX,
        middle: Some(ANGLE_MIDDLE),
        further: &[mark("<fim_pad>"), mark("<reponame>"), mark("<filename>")],
    },
    Family {
        name: "deepseek-coder",
        stated_by: &["-deepseek-coder-"],
        order: Order::PrefixFirst,
        prefix: mark("<\u{ff5c}fim\u{2581}begin\u{ff5c}>"),
        suffix: mark("<\u{ff5c}fim\u{2581}hole\u{ff5c}>"),
        middle: Some(mark("<\u{ff5c}fim\u{2581}end\u{ff5c}>")),
        further: &[],
    },
    Family {
        name: "code-llama",
        stated_by: &["-codellama-", "-code-llama-"],
        order: Order::PrefixFirst,
        prefix: mark_written_as("\u{2581}<PRE>", "<PRE> "),
        suffix: mark_written_as("\u{2581}<SUF>", " <SUF>"),
        middle: Some(mark_written_as("\u{2581}<MID>", " <MID>")),
        further: &[mark_written_as("\u{2581}<EOT>", " <EOT>")],
    },
    Family {
        name: "codestral",
        stated_by: &["-codestral-"],
        order: Order::SuffixFirst,
        prefix: mark("[PREFIX]"),
        suffix: mark("[SUFFIX]"),
        middle: None,
        further: &[mark("[MIDDLE]")],
    },
    Family {
        name: "seed-coder",
        stated_by: &["-seed-coder-"],
        order: Order::SuffixFirst,
        prefix: mark("<[fim-prefix]>"),
        suffix: mark("<[fim-suffix]>"),
        middle: Some(mark("<[fim-middle]>")),
        further: &[],
    },
    Family {
        name: "mellum",
        stated_by: &["-mellum-"],
        order: Order::SuffixFirst,
        prefix: ANGLE_PREFIX,
        suffix: ANGLE_SUFFIX,
        middle: Some(ANGLE_MIDDLE),
        further: &[mark("<filename>")],
    },
];

/// The prompt a model was trained to fill in, by the name of its family.
/// Every one of them takes the text before the cursor first (FIM-20).
#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct InfillFormat(&'static Family);

impl InfillFormat {
    pub fn named(name: &str) -> Option<Self> {
        prefix_first_families()
            .find(|family| family.name == name)
            .map(Self)
    }

    pub fn name(self) -> &'static str {
        self.0.name
    }

    pub fn names() -> Vec<&'static str> {
        prefix_first_families().map(|family| family.name).collect()
    }

    pub(crate) fn prefix(self) -> Mark {
        self.0.prefix
    }

    pub(crate) fn suffix(self) -> Mark {
        self.0.suffix
    }

    pub(crate) fn middle(self) -> Option<Mark> {
        self.0.middle
    }
}

impl PartialEq for InfillFormat {
    fn eq(&self, other: &Self) -> bool {
        self.name() == other.name()
    }
}

impl Eq for InfillFormat {}

impl std::fmt::Debug for InfillFormat {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "InfillFormat({})", self.name())
    }
}

impl From<InfillFormat> for String {
    fn from(format: InfillFormat) -> Self {
        format.name().to_string()
    }
}

#[derive(Debug, thiserror::Error)]
#[error("{name:?} is not a fill-in-the-middle format; anet has {}", InfillFormat::names().join(", "))]
pub struct UnknownInfillFormat {
    name: String,
}

impl TryFrom<String> for InfillFormat {
    type Error = UnknownInfillFormat;

    fn try_from(name: String) -> Result<Self, Self::Error> {
        Self::named(&name).ok_or(UnknownInfillFormat { name })
    }
}

fn prefix_first_families() -> impl Iterator<Item = &'static Family> {
    FAMILIES
        .iter()
        .filter(|family| family.order == Order::PrefixFirst)
}

/// Every mark of the table, once.
pub(crate) fn every_mark() -> Vec<Mark> {
    let mut marks: Vec<Mark> = Vec::new();
    for mark in FAMILIES.iter().flat_map(Family::every_mark) {
        if !marks.contains(&mark) {
            marks.push(mark);
        }
    }
    marks
}

/// Why a model is given no infill format (FIM-21).
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CannotFillIn {
    #[error("its vocabulary does not hold the marks that go around the text before and after the cursor")]
    MarksMissing,
    #[error("its vocabulary holds the marks, but nothing states that the model was trained to use them")]
    NotStated,
    #[error("the format it is said to use is none that this release has")]
    UnknownFormat,
    #[error("it was trained to read the text after the cursor first, which anet takes only in a prompt that holds the marks")]
    SuffixFirst,
}

/// What a model file says about filling in the middle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InfillFacts {
    /// Whether an editor that writes the marks itself can use the model, in
    /// whichever order (FIM-30).
    pub holds_marks: bool,
    pub format: Result<InfillFormat, CannotFillIn>,
}

/// The facts of a file whose `header` was read. `stated` is the format the
/// site or the catalog gives the model, which goes before the file's own
/// names (FIM-20).
pub fn infill_facts(header: &GgufHeader, stated: Option<InfillFormat>) -> InfillFacts {
    let held = marks_held_by(header);
    let holds = |text: &str| held.contains(text);
    InfillFacts {
        holds_marks: holds_a_format(&holds),
        format: format_of(stated, &stated_names(header), &holds),
    }
}

/// [`InfillFacts::holds_marks`] alone.
pub(crate) fn holds_infill_marks(header: &GgufHeader) -> bool {
    let held = marks_held_by(header);
    holds_a_format(&|text: &str| held.contains(text))
}

fn holds_a_format(holds: &impl Fn(&str) -> bool) -> bool {
    FAMILIES.iter().any(|family| family.is_held_by(holds))
}

fn marks_held_by(header: &GgufHeader) -> HashSet<&str> {
    let marks = every_mark();
    texts(header, TOKENS_KEY)
        .iter()
        .map(String::as_str)
        .filter(|token| marks.iter().any(|mark| mark.text == *token))
        .collect()
}

fn format_of(
    stated: Option<InfillFormat>,
    names: &[String],
    holds: &impl Fn(&str) -> bool,
) -> Result<InfillFormat, CannotFillIn> {
    if let Some(format) = stated {
        return if format.0.is_held_by(holds) {
            Ok(format)
        } else {
            Err(CannotFillIn::MarksMissing)
        };
    }
    let held: Vec<&'static Family> = FAMILIES
        .iter()
        .filter(|family| family.is_held_by(holds))
        .collect();
    if held.is_empty() {
        return Err(CannotFillIn::MarksMissing);
    }
    let named = || held.iter().filter(|family| family.is_stated_in(names));
    // A model whose names hold a suffix-first family beside another, as a
    // later model trained from it may, is not guessed about.
    if named().any(|family| family.order == Order::SuffixFirst) {
        return Err(CannotFillIn::SuffixFirst);
    }
    named()
        .next()
        .map(|family| InfillFormat(family))
        .ok_or(CannotFillIn::NotStated)
}

fn texts<'header>(header: &'header GgufHeader, key: &str) -> &'header [String] {
    match header.get(key) {
        Some(MetadataValue::Array(MetadataArray::String(texts))) => texts,
        _ => &[],
    }
}

fn stated_names(header: &GgufHeader) -> Vec<String> {
    let is_name = |key: &str| {
        NAME_KEYS.contains(&key)
            || (key.starts_with(BASE_MODEL_PREFIX) && key.ends_with(BASE_MODEL_NAME_SUFFIX))
    };
    header
        .metadata
        .iter()
        .filter(|(key, _)| is_name(key))
        .filter_map(|(_, value)| match value {
            MetadataValue::String(name) => Some(name),
            _ => None,
        })
        .chain(texts(header, TAGS_KEY))
        .map(|name| words_of(name))
        .collect()
}

/// `name` in lower case with every run of other characters as one dash, and
/// a dash at both ends, so a family's name is found as whole words only.
fn words_of(name: &str) -> String {
    let mut words = String::from("-");
    for character in name.chars() {
        if character.is_ascii_alphanumeric() {
            words.push(character.to_ascii_lowercase());
        } else if !words.ends_with('-') {
            words.push('-');
        }
    }
    if !words.ends_with('-') {
        words.push('-');
    }
    words
}

#[cfg(test)]
#[path = "infill_tests.rs"]
mod tests;
