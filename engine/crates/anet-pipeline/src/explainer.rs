//! The explainer on the explanation runtime (specs/0012, EXP-5 to EXP-8):
//! a chat on the explanation model with the engine's system prompt, greedy
//! sampling under a grammar of one to three plain sentences, thinking off,
//! and a response cap, which refuses a prompt that would not fit and a text
//! that reached the cap, and reads every case from an empty cache.

use crate::{ExplainError, Explainer, ExplainerIdentity, ExplanationRequest, GenerationFacts};
use anet_explain::chat::{ChatBuilder, ChatHandle};
use anet_explain::errors::InitWorkerError;
use anet_explain::llm::Model;
use anet_explain::sampler_config::{SampleStep, SamplerPresets};
use anet_trust::Session;
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex, PoisonError};

/// One to three sentences, each a first character that is neither space,
/// control nor punctuation, up to 239 more characters that are neither
/// control nor markup characters, and a terminator, in the grammar format
/// the engine compiles (specs/0063, GRD-7). No terminator inside a sentence
/// is followed by a space, so "0.55" stays in a sentence and "! 20%" cannot
/// start a fourth one (specs/0012, EXP-13).
pub const EXPLANATION_GRAMMAR: &str = r##"start: SENTENCE (" " SENTENCE){0,2}
SENTENCE: /[^\x00-\x20\x7F.!?*#`<>|][^\x00-\x1F\x7F*#`<>|]{0,239}[.!?]/ & ~/.*[.!?] .*/"##;

const THINKING_VARIABLE: &str = "enable_thinking";

/// What the product chooses for the explainer: the language the site
/// reads, the context the chat may use and the most tokens one explanation
/// may take, both within the engine budget (specs/0004).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExplainerConfig {
    pub language: String,
    pub context_tokens: u32,
    pub max_explanation_tokens: NonZeroU32,
}

#[derive(Debug, thiserror::Error)]
pub enum ExplainerSetupError {
    #[error("The explainer needs the language the site reads; none was given")]
    EmptyLanguage,
    #[error(
        "The explanation cap of {cap} tokens leaves no room in a context of {context} tokens for the prompt"
    )]
    CapFillsContext { cap: u32, context: u32 },
    #[error("The explanation chat could not start: {0}")]
    Worker(#[from] InitWorkerError),
}

pub struct ModelExplainer {
    /// One explanation at a time, so the history reset of one request can
    /// never interleave with another request's ask (EXP-8).
    chat: Mutex<ChatHandle>,
    sampler_seed: u32,
    system_prompt: String,
    identity: ExplainerIdentity,
    context_tokens: u32,
    cap: NonZeroU32,
}

impl std::fmt::Debug for ModelExplainer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ModelExplainer")
            .field("identity", &self.identity)
            .field("context_tokens", &self.context_tokens)
            .field("cap", &self.cap)
            .finish_non_exhaustive()
    }
}

impl ModelExplainer {
    /// Starts the chat worker on the model and returns its error, not an
    /// explainer whose worker is gone (EXP-5).
    pub fn new(model: Arc<Model>, config: ExplainerConfig) -> Result<Self, ExplainerSetupError> {
        if config.language.trim().is_empty() {
            return Err(ExplainerSetupError::EmptyLanguage);
        }
        if config.max_explanation_tokens.get() >= config.context_tokens {
            return Err(ExplainerSetupError::CapFillsContext {
                cap: config.max_explanation_tokens.get(),
                context: config.context_tokens,
            });
        }
        let identity = ExplainerIdentity {
            digest: model.digest(),
            version: model.version(),
        };
        let system_prompt = explanation_system_prompt(&config.language);
        let sampler =
            SamplerPresets::grammar(EXPLANATION_GRAMMAR.to_string()).sample(SampleStep::Greedy);
        let sampler_seed = sampler.seed();
        let chat = ChatBuilder::new(model)
            .with_context_size(config.context_tokens)
            .with_system_prompt(Some(system_prompt.clone()))
            .with_template_variable(THINKING_VARIABLE.to_string(), false)
            .with_sampler(sampler)
            .with_max_response_tokens(config.max_explanation_tokens)
            .try_build()?;
        Ok(Self {
            chat: Mutex::new(chat),
            sampler_seed,
            system_prompt,
            identity,
            context_tokens: config.context_tokens,
            cap: config.max_explanation_tokens,
        })
    }
}

impl Explainer for ModelExplainer {
    fn identity(&self) -> ExplainerIdentity {
        self.identity
    }

    /// Every explanation is read into a cleared context (EXP-8) and
    /// decoded one token at a time.
    fn generation(&self) -> GenerationFacts {
        GenerationFacts {
            seed: self.sampler_seed,
            cached_prefix_used: false,
            speculation_used: false,
        }
    }

    fn explain(
        &self,
        _session: &Session,
        request: &ExplanationRequest,
    ) -> Result<String, ExplainError> {
        // The handle carries no state of its own, so a request that
        // panicked while holding it leaves it usable.
        let chat = self.chat.lock().unwrap_or_else(PoisonError::into_inner);
        let message = explanation_user_message(request);
        let prompt_tokens = chat
            .tokenize(message.clone())
            .map_err(|error| ExplainError(error.to_string()))?
            .len();
        let prompt_tokens = u32::try_from(prompt_tokens)
            .map_err(|_| ExplainError(format!("The prompt has {prompt_tokens} tokens")))?;
        let cap = self.cap.get();
        if prompt_tokens.saturating_add(cap) > self.context_tokens {
            return Err(ExplainError(format!(
                "The prompt of {prompt_tokens} tokens plus the cap of {cap} tokens exceeds the context of {} tokens",
                self.context_tokens
            )));
        }
        let mut stream = chat.ask(message);
        let mut tokens_generated: u32 = 0;
        while stream.next_token().is_some() {
            tokens_generated += 1;
        }
        let text = stream
            .completed()
            .map_err(|error| ExplainError(error.to_string()));
        // The cache is cleared, not trimmed to the system prompt: a prefix
        // computed in an earlier batch gives slightly different logits than
        // the same tokens read fresh, and greedy sampling then picks other
        // words, so only a request read from an empty cache repeats (EXP-8).
        chat.reset_chat(Some(self.system_prompt.clone()))
            .map_err(|error| ExplainError(error.to_string()))?;
        let text = text?;
        if tokens_generated >= cap {
            return Err(ExplainError(format!(
                "The explanation reached the cap of {cap} tokens and was discarded"
            )));
        }
        if text.is_empty() {
            return Err(ExplainError(
                "The explanation model wrote nothing".to_string(),
            ));
        }
        Ok(text)
    }
}

/// The system prompt of every explanation (EXP-12): the model is told the
/// operator decides. Public so the service's engine explainer writes the
/// same prompt (specs/0023, VEN-7).
pub fn explanation_system_prompt(language: &str) -> String {
    format!(
        "You write a short explanation for a factory operator. The decision system has looked at a case and is not sure of its answer. In {language}, in one to three plain sentences, say what the system's answer was, how sure it was against the site's threshold, and what in the case could explain the doubt. Do not tell the operator what to do: the operator decides. Do not use lists, headings, markup or line breaks."
    )
}

/// The user message of one explanation: the case, the answer and the
/// confidence against the threshold.
pub fn explanation_user_message(request: &ExplanationRequest) -> String {
    let answer = &request.verdict.answer;
    let mut answer_parts = vec![answer.label.clone()];
    answer_parts.extend(
        answer
            .attributes
            .iter()
            .map(|(name, value)| format!("{name} {value}")),
    );
    answer_parts.push(format!(
        "assignee {}",
        answer.assignee.as_deref().unwrap_or("none")
    ));
    format!(
        "Case: {}\nSystem answer: {}.\nConfidence: {:.2}; the site's threshold is {:.2}.",
        request.summary,
        answer_parts.join("; "),
        request.verdict.confidence,
        request.threshold,
    )
}
