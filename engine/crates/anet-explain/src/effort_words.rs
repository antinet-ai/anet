//! Which effort word a chat template is given for a request's (specs/0190,
//! THK-21 and THK-22). Templates know different words, ignore some and refuse
//! others with an error, so each is tried once on a short conversation.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use anet_lm::model::LmModel;
use anet_lm::tool_format::ToolFormat;
use serde::Deserialize;

use crate::chat::Message;
use crate::sampler_config::ReasoningEffort;
use crate::template::{ChatTemplate, TemplateSettings};

/// A word no template knows.
const MADE_UP_WORD: &str = "anet-no-such-effort";
/// Stands for the word itself where two prompts are compared.
const ANY_WORD: &str = "\u{E002}";

/// How many settings the words are kept for, since a request brings settings
/// of its own choice.
const MOST_SETTINGS_KEPT: usize = 32;

/// What the runtime's library says about a template.
#[derive(Debug, Default, Deserialize)]
struct NamedByTheLibrary {
    levels: Vec<String>,
    refused: Vec<String>,
}

/// What a template does with each word under one setting.
#[derive(Debug, Default, PartialEq, Eq)]
struct WordsOfATemplate {
    known: Vec<ReasoningEffort>,
    refused: Vec<ReasoningEffort>,
}

/// The efforts of a template that reads one.
#[derive(Debug)]
pub(crate) struct EffortWords {
    named: NamedByTheLibrary,
    learned: RefCell<BTreeMap<BTreeMap<String, bool>, Rc<WordsOfATemplate>>>,
}

/// The word a template is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GivenEffort {
    pub(crate) word: Option<ReasoningEffort>,
    /// Whether the template tells its model that word, which the model then
    /// follows by itself.
    pub(crate) is_known: bool,
}

impl GivenEffort {
    pub(crate) const NONE: Self = Self {
        word: None,
        is_known: false,
    };
}

impl EffortWords {
    /// `None` where the template reads no effort.
    pub(crate) fn of(model: &LmModel, template: &ChatTemplate) -> Option<Self> {
        if !template.reads_an_effort() {
            return None;
        }
        // What the library cannot read is told by the template alone.
        let named = ToolFormat::new(
            template.source(),
            template.bos_token(),
            template.eos_token(),
            Some(model),
        )
        .and_then(|format| format.efforts())
        .ok()
        .and_then(|efforts| serde_json::from_str(&efforts).ok())
        .unwrap_or_default();
        Some(Self {
            named,
            learned: RefCell::new(BTreeMap::new()),
        })
    }

    /// The word for `asked` under the request's variables. `needs_no_word`
    /// says whether the prompt without a word leaves no thinking open or to be
    /// opened, and is asked for `none` alone.
    pub(crate) fn given_for(
        &self,
        template: &ChatTemplate,
        variables: Option<&HashMap<String, bool>>,
        asked: ReasoningEffort,
        needs_no_word: impl FnOnce() -> bool,
    ) -> GivenEffort {
        let words = self.words(template, variables);
        let given = |word: ReasoningEffort| GivenEffort {
            word: Some(word),
            is_known: words.known.contains(&word),
        };
        if asked == ReasoningEffort::None {
            if words.known.contains(&asked) {
                return given(asked);
            }
            if needs_no_word() {
                return GivenEffort::NONE;
            }
        }
        words
            .in_place_of(asked.max(ReasoningEffort::Minimal))
            .map_or(GivenEffort::NONE, given)
    }

    fn words(
        &self,
        template: &ChatTemplate,
        variables: Option<&HashMap<String, bool>>,
    ) -> Rc<WordsOfATemplate> {
        let key: BTreeMap<String, bool> = variables
            .into_iter()
            .flatten()
            .map(|(name, value)| (name.clone(), *value))
            .collect();
        if let Some(words) = self.learned.borrow().get(&key) {
            return Rc::clone(words);
        }
        let words = Rc::new(self.learn(template, variables));
        let mut learned = self.learned.borrow_mut();
        if learned.len() >= MOST_SETTINGS_KEPT {
            learned.clear();
        }
        learned.insert(key, Rc::clone(&words));
        words
    }

    fn learn(
        &self,
        template: &ChatTemplate,
        variables: Option<&HashMap<String, bool>>,
    ) -> WordsOfATemplate {
        let prompt_with = |word: Option<&str>| {
            let settings = TemplateSettings {
                variables,
                reasoning_effort: word,
                ..TemplateSettings::none()
            };
            template
                .render(&[Message::new_user("trial".to_string())], &settings)
                .ok()
        };
        let (without_a_word, with_a_made_up_one) =
            (prompt_with(None), prompt_with(Some(MADE_UP_WORD)));
        let mut words = WordsOfATemplate::default();
        for effort in ReasoningEffort::ALL {
            let word = effort.word();
            let prompt = prompt_with(Some(word));
            if prompt.is_none() || self.named.refused.iter().any(|refused| refused == word) {
                words.refused.push(effort);
                continue;
            }
            // Some templates write whatever word they are given.
            let apart_from_the_word = |prompt: &Option<String>, written: &str| {
                prompt
                    .as_ref()
                    .map(|text| text.replace(written, ANY_WORD).replace(word, ANY_WORD))
            };
            let is_told_apart = apart_from_the_word(&prompt, word)
                != apart_from_the_word(&with_a_made_up_one, MADE_UP_WORD);
            let is_the_usual_one = prompt == without_a_word && prompt != with_a_made_up_one;
            let is_named = self.named.levels.iter().any(|level| level == word);
            if is_told_apart || is_the_usual_one || is_named {
                words.known.push(effort);
            }
        }
        words
    }
}

impl WordsOfATemplate {
    /// `asked`, or the word that stands closest to it where the template
    /// refuses it, or does not know the highest ones.
    fn in_place_of(&self, asked: ReasoningEffort) -> Option<ReasoningEffort> {
        let mut words = ReasoningEffort::ALL
            .into_iter()
            .filter(|word| *word != ReasoningEffort::None && !self.refused.contains(word));
        let accepted = words
            .clone()
            .find(|word| *word >= asked)
            .or_else(|| words.next_back())?;
        if accepted <= ReasoningEffort::High || self.known.contains(&accepted) {
            return Some(accepted);
        }
        let known_below = self
            .known
            .iter()
            .copied()
            .filter(|word| (ReasoningEffort::High..accepted).contains(word))
            .max();
        Some(known_below.unwrap_or(accepted))
    }
}

#[cfg(test)]
#[path = "effort_words_tests.rs"]
mod tests;
