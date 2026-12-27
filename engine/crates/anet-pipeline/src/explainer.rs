//! The explainer on the explanation runtime (specs/0012, EXP-5 to EXP-8):
//! the explanation model's engine with the explainer's system prompt,
//! greedy sampling under a grammar of one to three plain sentences,
//! thinking off, and a response cap, which refuses a prompt that would not
//! fit and a text that reached the cap. Every case runs alone and is read
//! from an empty context (specs/0063 REP-1, specs/0077 EFM-6).

use crate::{
    ExplainError, Explainer, ExplainerIdentity, ExplanationRequest, GenerationFacts,
    WrittenExplanation,
};
use anet_explain::chat::CompletionRequest;
use anet_explain::engine_loop::{EngineSettings, ModelEngine, RequestClass};
use anet_explain::errors::InitWorkerError;
use anet_explain::grammar_engine::GrammarSource;
use anet_explain::llm::Model;
use anet_explain::sampler_config::SamplerConfig;
use anet_trust::Session;
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;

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
    #[error("The explanation engine could not start: {0}")]
    Worker(#[from] InitWorkerError),
}

/// How many explanations may wait while one is written; more are refused
/// as a full queue.
const WAITING_EXPLANATIONS: u32 = 16;
/// How long an explanation may wait before it goes before every later one.
const EXPLANATION_WAITING_LIMIT: Duration = Duration::from_secs(30);
/// The prompt tokens read in one step while nothing else runs.
const PROMPT_CHUNK: u32 = 256;
/// Who the engine's cache would be kept for; the explainer keeps none.
const EXPLAINER_OWNER: &str = "explainer";

pub struct ModelExplainer {
    /// One sequence, no stored prefixes and no drafts, so every
    /// explanation is read alone from an empty context (EXP-8).
    engine: ModelEngine,
    sampler: SamplerConfig,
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
    /// Starts the engine on the model and returns its error, not an
    /// explainer whose engine is gone (EXP-5).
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
        let sampler = SamplerConfig::greedy()
            .with_grammar(GrammarSource::Lark(EXPLANATION_GRAMMAR.to_string()))
            .keeping_room_to_answer();
        let sampler_seed = sampler.seed;
        let engine = ModelEngine::start(
            model,
            EngineSettings {
                context_cells: config.context_tokens,
                sequence_count: NonZeroU32::MIN,
                stored_prefixes: 0,
                prefix_store_bytes: 0,
                max_waiting: WAITING_EXPLANATIONS,
                waiting_limit: EXPLANATION_WAITING_LIMIT,
                output_reserve_cells: config.max_explanation_tokens.get(),
                prompt_chunk_beside_answers: PROMPT_CHUNK,
                max_draft_tokens: 0,
                cache: anet_explain::memory::CacheChoice::FULL,
                completion_only: false,
            },
        )?;
        Ok(Self {
            engine,
            sampler,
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
            cache_precision: None,
        }
    }

    fn explain(
        &self,
        _session: &Session,
        request: &ExplanationRequest,
    ) -> Result<WrittenExplanation, ExplainError> {
        let completion_request = CompletionRequest {
            system_prompt: Some(self.system_prompt.clone()),
            history: Vec::new(),
            user_message: explanation_user_message(request),
            tools: None,
            media: Vec::new(),
            sampler_config: self.sampler.clone(),
            max_response_tokens: Some(self.cap),
            template_variables: Some(HashMap::from([(THINKING_VARIABLE.to_string(), false)])),
            fresh_context: true,
            refuse_without_room_for: None,
            owner: EXPLAINER_OWNER.to_string(),
        };
        let prompt_tokens = self
            .engine
            .count(completion_request.clone())
            .blocking_recv()
            .map_err(|_| ExplainError("the explanation engine went away".to_string()))?
            .map_err(|error| ExplainError(error.to_string()))?;
        let prompt_tokens = u32::try_from(prompt_tokens)
            .map_err(|_| ExplainError(format!("The prompt has {prompt_tokens} tokens")))?;
        let cap = self.cap.get();
        if prompt_tokens.saturating_add(cap) > self.context_tokens {
            return Err(ExplainError(format!(
                "The prompt of {prompt_tokens} tokens plus the cap of {cap} tokens exceeds the context of {} tokens",
                self.context_tokens
            )));
        }
        // Class Exact runs alone, and a fresh context starts from no stored
        // prefix: a prefix computed in an earlier batch gives slightly
        // different logits than the same tokens read fresh, and greedy
        // sampling then picks other words, so only a request read from an
        // empty context repeats (EXP-8).
        let mut completion = self
            .engine
            .complete(completion_request, RequestClass::Exact)
            .completion;
        completion
            .started
            .blocking_recv()
            .map_err(|_| ExplainError("the explanation engine went away".to_string()))?
            .map_err(|error| ExplainError(error.to_string()))?;
        let mut tokens_generated: u32 = 0;
        while completion.stream.blocking_next_token().is_some() {
            tokens_generated += 1;
        }
        let text = completion
            .stream
            .blocking_completed()
            .map_err(|error| ExplainError(error.to_string()))?;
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
        Ok(WrittenExplanation {
            text,
            cache_precision: Some(self.engine.cache().precision),
        })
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
