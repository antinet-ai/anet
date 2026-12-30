//! The thinking of models that mark it neither with `<think>` nor in channel
//! messages (specs/0190, THK-1): the marks are learned from the chat template
//! through the runtime's chat library, and its reader is tried on an answer
//! made of them before any answer is read with it.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use anet_lm::model::{AddBos, LmModel};
use anet_lm::token::LmToken;
use anet_lm::tool_format::{ToolAnswerReader, ToolFormat};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::own_tool_format::{
    render_by_the_library, trial_tools, Asked, Choice, RenderedConversation, THINKING_VARIABLE,
};
use crate::reasoning_split::ReasoningFormat;
use crate::template::TemplateSettings;
use crate::thinking_marks::ThinkingMarks;

pub(crate) const THINK_START: &str = "<think>";

/// A trial's thinking and answer. Both hold signs that marks begin with.
pub(crate) const TRIAL_THOUGHT: &str = "First I add.\nThen I check < and [ twice.";
pub(crate) const TRIAL_ANSWER: &str = "It is 42.\n\nSo {\"total\": 42} holds.";

/// How many settings the marks are kept for. A request brings settings of its
/// own choice, so what is kept has to have an end.
const MOST_SETTINGS_KEPT: usize = 32;

/// Room for the text of any token.
const TOKEN_BYTES: usize = 256;

/// The tokens at the end of a prompt in which the opening of an answer is
/// looked for.
const PROMPT_END_TOKENS: usize = 256;

/// How the answers of a model are read under one opening of its prompt.
#[derive(Debug, Clone)]
pub(crate) struct FramedThinking {
    pub(crate) marks: Rc<ThinkingMarks>,
    pub(crate) reader: Rc<ToolAnswerReader>,
    /// How the prompt that this reads the answers to ends, as the tokens of
    /// the vocabulary spell it.
    prompt_opening: Rc<str>,
}

/// What the engine found out about a model's thinking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThinkingKind {
    None,
    ThinkBlocks,
    ChannelMessages,
    MarksOfItsOwn,
    /// The model thinks and the library's reader does not take it apart.
    CannotBeRead,
}

impl ThinkingKind {
    /// As the start log says it.
    pub(crate) fn description(self) -> &'static str {
        match self {
            Self::None => "the model marks no thinking",
            Self::ThinkBlocks => "in <think> blocks",
            Self::ChannelMessages => "in channel messages",
            Self::MarksOfItsOwn => "between marks of the model's own",
            Self::CannotBeRead => {
                "between marks the engine cannot read, so it stays in the answer's text"
            }
        }
    }
}

/// The settings that can change a template's marks.
type SettingsKey = (BTreeMap<String, bool>, Option<String>);

/// The openings a prompt can have under one setting, each with its reader.
type LearnedOpenings = Rc<Vec<FramedThinking>>;

/// A chat template read for its model's thinking.
pub(crate) struct ThinkingFormat {
    format: ToolFormat,
    learned: RefCell<BTreeMap<SettingsKey, LearnedOpenings>>,
}

/// An answer as the library's reader returns it.
#[derive(Debug, Deserialize)]
struct ReadTrial {
    content: String,
    reasoning_content: String,
    tool_calls: Vec<Value>,
}

impl ThinkingFormat {
    /// The format of `template`, whose model already has `known` as one of the
    /// two ways the engine reads itself. `None` where the engine needs no
    /// other or cannot have one; the kind says which.
    pub(crate) fn of(
        model: &LmModel,
        template: &str,
        bos_token: &str,
        eos_token: &str,
        known: Option<ReasoningFormat>,
    ) -> (Option<Self>, ThinkingKind) {
        let kind_already_read = match known {
            Some(ReasoningFormat::Channel(_)) => return (None, ThinkingKind::ChannelMessages),
            Some(ReasoningFormat::Think(_)) => ThinkingKind::ThinkBlocks,
            None => ThinkingKind::None,
        };
        let Ok(format) = ToolFormat::new(template, bos_token, eos_token, Some(model)) else {
            return (None, kind_already_read);
        };
        let this = Self::from(format);
        let Some(start) = this.start_of_thinking() else {
            return (None, kind_already_read);
        };
        // A vocabulary can hold `<think>` from an earlier model of its family
        // while its template marks thinking in another way.
        if start.contains(THINK_START) && kind_already_read == ThinkingKind::ThinkBlocks {
            return (None, ThinkingKind::ThinkBlocks);
        }
        if this.openings(model, &TemplateSettings::none()).is_empty() {
            return (None, ThinkingKind::CannotBeRead);
        }
        (Some(this), ThinkingKind::MarksOfItsOwn)
    }

    /// The marks of a model that thinks in channel messages, whose answers the
    /// engine reads itself: they say how to end its thinking (THK-11). `None`
    /// where the library gives none.
    pub(crate) fn of_channel_messages(
        model: &LmModel,
        template: &str,
        bos_token: &str,
        eos_token: &str,
    ) -> Option<Self> {
        let this = Self::from(ToolFormat::new(template, bos_token, eos_token, Some(model)).ok()?);
        this.reads_answers(model, &TemplateSettings::none())
            .then_some(this)
    }

    fn start_of_thinking(&self) -> Option<String> {
        let (rendered, _) = self.rendered(&[question()], &[], false, &TemplateSettings::none())?;
        let start = rendered.thinking_start.trim();
        (rendered.thinks && !start.is_empty()).then(|| start.to_string())
    }

    /// The way to read an answer to a prompt rendered with `settings` that ends
    /// with `prompt_tail`; `None` where the prompt ends with no opening the
    /// library knows.
    pub(crate) fn for_prompt(
        &self,
        model: &LmModel,
        settings: &TemplateSettings<'_>,
        prompt_tail: &[LmToken],
    ) -> Option<FramedThinking> {
        let first = prompt_tail.len().saturating_sub(PROMPT_END_TOKENS);
        let prompt_end = written_text(model, &prompt_tail[first..])?;
        self.openings(model, settings)
            .iter()
            .filter(|framed| prompt_end.ends_with(framed.prompt_opening.as_ref()))
            .max_by_key(|framed| framed.prompt_opening.len())
            .cloned()
    }

    /// Whether answers under `settings` can be read apart at all. Under a
    /// setting the library's reader fails for, they are given as before it was
    /// asked (THK-1).
    pub(crate) fn reads_answers(&self, model: &LmModel, settings: &TemplateSettings<'_>) -> bool {
        !self.openings(model, settings).is_empty()
    }

    pub(crate) fn first_opening(
        &self,
        model: &LmModel,
        settings: &TemplateSettings<'_>,
    ) -> Option<FramedThinking> {
        self.openings(model, settings).first().cloned()
    }

    /// The thinking and the text of an earlier answer whose content still
    /// holds the marks (THK-5).
    pub(crate) fn split_earlier_answer(
        &self,
        model: &LmModel,
        settings: &TemplateSettings<'_>,
        content: &str,
    ) -> Option<(String, String)> {
        self.openings(model, settings)
            .iter()
            .find_map(|framed| framed.marks.split(content))
    }

    /// Every opening the library gives a prompt with `settings` and whose
    /// reader passed its trial. A template can tell a switch that is not set
    /// from one that is on, which the library cannot, so both openings are
    /// kept and the prompt decides.
    fn openings(&self, model: &LmModel, settings: &TemplateSettings<'_>) -> LearnedOpenings {
        let key = settings_key(settings);
        if let Some(known) = self.learned.borrow().get(&key) {
            return Rc::clone(known);
        }
        let openings: LearnedOpenings = Rc::new(
            [true, false]
                .into_iter()
                .filter_map(|thinks| self.learn(model, settings, thinks))
                .collect(),
        );
        let mut learned = self.learned.borrow_mut();
        if learned.len() >= MOST_SETTINGS_KEPT {
            learned.clear();
        }
        learned.insert(key, Rc::clone(&openings));
        openings
    }

    fn learn(
        &self,
        model: &LmModel,
        settings: &TemplateSettings<'_>,
        thinks: bool,
    ) -> Option<FramedThinking> {
        let mut variables = settings.variables.cloned().unwrap_or_default();
        variables.insert(THINKING_VARIABLE.to_string(), thinks);
        let settings = TemplateSettings {
            variables: Some(&variables),
            reasoning_effort: settings.reasoning_effort,
            clock: settings.clock.clone(),
        };
        let (asked, reader) = self.rendered(&[question()], &[], false, &settings)?;
        let (answered, _) = self.rendered(&[question(), trial_answer()], &[], true, &settings)?;
        let call_starts = self.call_starts(&settings);
        let marks = ThinkingMarks::of(&asked, &answered.generation_prompt, call_starts)?
            .in_the_tokens_of(model);
        let opening = model
            .str_to_token(&marks.prompt_opening, AddBos::Never)
            .ok()?;
        let spelled = written_text(model, &opening)?;
        let framed = FramedThinking {
            prompt_opening: Rc::from(spelled.trim_start_matches(' ')),
            marks: Rc::new(marks),
            reader: Rc::new(reader),
        };
        framed.passes_its_trial(model).then_some(framed)
    }

    /// The words that start a call, none where the model has no tool format.
    fn call_starts(&self, settings: &TemplateSettings<'_>) -> Vec<String> {
        self.rendered(&[question()], &trial_tools(), false, settings)
            .map(|(rendered, _)| rendered.call_words())
            .unwrap_or_default()
    }

    fn rendered(
        &self,
        messages: &[Value],
        tools: &[Value],
        continues_the_last_message: bool,
        settings: &TemplateSettings<'_>,
    ) -> Option<(RenderedConversation, ToolAnswerReader)> {
        let asked = Asked {
            messages,
            tools,
            choice: Choice::Free,
            several_calls: false,
            continues_the_last_message,
        };
        render_by_the_library(&self.format, &asked, settings).ok()
    }
}

impl From<ToolFormat> for ThinkingFormat {
    fn from(format: ToolFormat) -> Self {
        Self {
            format,
            learned: RefCell::new(BTreeMap::new()),
        }
    }
}

impl FramedThinking {
    /// Whether the reader gives an answer made of the marks back as it was
    /// made, whole and from every beginning, with thinking and without.
    fn passes_its_trial(&self, model: &LmModel) -> bool {
        let without = self.reads(model, &self.marks.trial_without_thinking(), "");
        // Where the prompt closed the thinking, the model goes on to its answer.
        without
            && (self.marks.prompt_closes_thinking
                || self.reads(model, &self.marks.trial_with_thinking(), TRIAL_THOUGHT))
    }

    fn reads(&self, model: &LmModel, answer: &str, thought: &str) -> bool {
        let Some((written, tokens, ends)) = as_a_model_writes_it(model, answer) else {
            return false;
        };
        let read = |count: usize, is_partial: bool| {
            let end = count.checked_sub(1).map_or(0, |last| ends[last]);
            self.reader
                .read(
                    &written[..end],
                    &tokens[..count],
                    &ends[..count],
                    is_partial,
                )
                .ok()
                .and_then(|read| serde_json::from_str::<ReadTrial>(&read).ok())
        };
        let mut so_far = (String::new(), String::new());
        for count in 1..=tokens.len() {
            if !written.is_char_boundary(ends[count - 1]) {
                continue;
            }
            let Some(part) = read(count, true) else {
                return false;
            };
            if !part.reasoning_content.starts_with(&so_far.0)
                || !part.content.starts_with(&so_far.1)
            {
                return false;
            }
            so_far = (part.reasoning_content, part.content);
        }
        read(tokens.len(), false).is_some_and(|whole| {
            whole.reasoning_content.trim() == thought
                && whole.content.trim() == TRIAL_ANSWER
                && whole.tool_calls.is_empty()
        })
    }
}

fn question() -> Value {
    json!({ "role": "user", "content": "trial" })
}

fn trial_answer() -> Value {
    json!({
        "role": "assistant",
        "content": TRIAL_ANSWER,
        "reasoning_content": TRIAL_THOUGHT
    })
}

fn settings_key(settings: &TemplateSettings<'_>) -> SettingsKey {
    let variables = settings
        .variables
        .into_iter()
        .flatten()
        .map(|(name, value)| (name.clone(), *value))
        .collect();
    (variables, settings.reasoning_effort.map(str::to_string))
}

fn token_text(model: &LmModel, token: LmToken) -> Option<Vec<u8>> {
    model
        .token_to_piece_bytes(token, TOKEN_BYTES, true, None)
        .ok()
}

/// The text of `tokens`, control tokens included, from the first whole
/// character on.
fn written_text(model: &LmModel, tokens: &[LmToken]) -> Option<String> {
    let mut bytes = Vec::new();
    for token in tokens {
        bytes.extend(token_text(model, *token)?);
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

/// `answer` as text, tokens and where each token ends. Some vocabularies put a
/// space that stands for none before the text after a mark.
pub(crate) fn as_a_model_writes_it(
    model: &LmModel,
    answer: &str,
) -> Option<(String, Vec<LmToken>, Vec<usize>)> {
    let tokens = model.str_to_token(answer, AddBos::Never).ok()?;
    let mut end = 0;
    let mut ends = Vec::with_capacity(tokens.len());
    for token in &tokens {
        let text = token_text(model, *token)?;
        let rest = answer.as_bytes().get(end..)?;
        end += if rest.starts_with(&text) {
            text.len()
        } else {
            let without_the_space = text.strip_prefix(b" ")?;
            rest.starts_with(without_the_space)
                .then_some(without_the_space.len())?
        };
        ends.push(end);
    }
    (end == answer.len()).then(|| (answer.to_string(), tokens, ends))
}

#[cfg(test)]
#[path = "framed_thinking_tests.rs"]
pub(crate) mod tests;
