//! How an answer's tokens are chosen: the steps that shape the model's
//! scores, applied in one fixed order, the draw that ends them and what the
//! answer must follow (specs/0063, specs/0183 CCO-7).

use anet_lm::model::LmModel;
use anet_lm::sampling::LmSampler;
use serde::{Deserialize, Serialize};

use crate::call_constraint::CallConstraint;
use crate::errors::GrammarEngineError;
use crate::grammar_engine::{GrammarSource, TokenConstraint};
use crate::llm::Model;
use crate::token_selection::{
    BudgetedThinking, GrammarOrder, GrammarScope, ThinkingBudget, ThinkingGate, TokenSelector,
};

const DEFAULT_SEED: u32 = 1234;
const DEFAULT_TEMPERATURE: f32 = 0.6;
const DEFAULT_TOP_P: f32 = 0.95;
const DEFAULT_TOP_K: i32 = 20;

/// A step that removes candidates always leaves at least this many.
const FEWEST_CANDIDATES: usize = 1;

/// How the token is taken from the scores the steps left.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum TokenDraw {
    Likeliest,
    Random,
    /// Keeps the surprise of the answer near `surprise`.
    Mirostat {
        surprise: f32,
        learning_rate: f32,
        candidates: i32,
    },
    MirostatV2 {
        surprise: f32,
        learning_rate: f32,
    },
}

/// Makes tokens the answer already has less likely.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepetitionPenalties {
    pub last_tokens: i32,
    pub repeat: f32,
    pub frequency: f32,
    pub presence: f32,
}

/// Makes a token less likely that would continue a repeated sequence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DryPenalty {
    pub multiplier: f32,
    pub base: f32,
    pub allowed_length: i32,
    /// How far back it looks; -1 for the whole context.
    pub last_tokens: i32,
    pub sequence_breakers: Vec<String>,
}

/// Leaves out the likeliest candidates at times.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct XtcExclusion {
    pub probability: f32,
    pub threshold: f32,
}

/// How hard a request asks the model to think before it answers, from the
/// least to the most (specs/0190, THK-21).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl ReasoningEffort {
    pub const ALL: [Self; 7] = [
        Self::None,
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::Xhigh,
        Self::Max,
    ];

    /// The word a request and a chat template name it by.
    pub fn word(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }

    pub fn of_word(word: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|effort| effort.word() == word)
    }
}

/// The most an answer with room for `answer_room` tokens may think, so that
/// a quarter stays for the answer itself (specs/0184, RTA-1; specs/0180,
/// CAR-7).
pub fn most_thinking_tokens(answer_room: u32) -> u32 {
    let quarters_kept = 3;
    let most = (answer_room / 4) * quarters_kept + (answer_room % 4) * quarters_kept / 4;
    most.max(1)
}

/// The settings of one answer. A step left out is not applied; the steps
/// stand in the order they are applied in.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SamplerConfig {
    pub penalties: Option<RepetitionPenalties>,
    pub dry: Option<DryPenalty>,
    pub top_k: Option<i32>,
    pub typical_p: Option<f32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub xtc: Option<XtcExclusion>,
    pub temperature: Option<f32>,
    pub draw: TokenDraw,
    /// Lets a caller repeat a drawn answer (specs/0015, SRV-10).
    pub seed: u32,
    /// What the answer must follow. The selector asks it about the chain's
    /// choice (specs/0063, GRD-1).
    pub grammar: Option<GrammarSource>,
    /// The most tokens the answer may spend inside its thinking block
    /// before the engine closes it (specs/0136, TBG-1); `None` sets no
    /// limit.
    pub thinking_budget: Option<u32>,
    /// Whether the engine closes the thinking block in time to leave room
    /// for the answer (specs/0184, RTA-1). A runtime that cannot answers as
    /// without it.
    pub keeps_room_to_answer: bool,
    /// The effort the request asks for. The chat template is given the word it
    /// has for it (specs/0190, THK-21); `None` gives it none.
    pub reasoning_effort: Option<ReasoningEffort>,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            top_k: Some(DEFAULT_TOP_K),
            top_p: Some(DEFAULT_TOP_P),
            temperature: Some(DEFAULT_TEMPERATURE),
            ..Self::without_steps(TokenDraw::Random)
        }
    }
}

impl SamplerConfig {
    /// Takes the token from the model's own scores.
    pub fn without_steps(draw: TokenDraw) -> Self {
        Self {
            penalties: None,
            dry: None,
            top_k: None,
            typical_p: None,
            top_p: None,
            min_p: None,
            xtc: None,
            temperature: None,
            draw,
            seed: DEFAULT_SEED,
            grammar: None,
            thinking_budget: None,
            keeps_room_to_answer: false,
            reasoning_effort: None,
        }
    }

    /// Always the likeliest token.
    pub fn greedy() -> Self {
        Self::without_steps(TokenDraw::Likeliest)
    }

    pub fn at_temperature(temperature: f32) -> Self {
        Self {
            temperature: Some(temperature),
            ..Self::without_steps(TokenDraw::Random)
        }
    }

    pub fn with_seed(self, seed: u32) -> Self {
        Self { seed, ..self }
    }

    pub fn with_grammar(self, grammar: GrammarSource) -> Self {
        Self {
            grammar: Some(grammar),
            ..self
        }
    }

    pub fn with_thinking_budget(self, tokens: u32) -> Self {
        Self {
            thinking_budget: Some(tokens),
            ..self
        }
    }

    pub fn keeping_room_to_answer(self) -> Self {
        Self {
            keeps_room_to_answer: true,
            ..self
        }
    }

    pub fn with_reasoning_effort(self, effort: ReasoningEffort) -> Self {
        Self {
            reasoning_effort: Some(effort),
            ..self
        }
    }

    /// The limit on the thinking of an answer that has room for
    /// `answer_room` tokens.
    fn thinking_limit(&self, answer_room: u32) -> Option<ThinkingBudget> {
        let bound = self
            .keeps_room_to_answer
            .then(|| most_thinking_tokens(answer_room));
        match (self.thinking_budget, bound) {
            (Some(budget), Some(bound)) => Some(ThinkingBudget::new(budget.min(bound))),
            (Some(budget), None) => Some(ThinkingBudget::new(budget)),
            (None, Some(bound)) => Some(ThinkingBudget::keeping_room_to_answer(bound)),
            (None, None) => None,
        }
    }

    /// The most tokens an answer with room for `answer_room` tokens may think
    /// between marks of its model's own or in channel messages (specs/0190,
    /// THK-10). `follows_its_effort` says that the template tells the model the
    /// effort, whose number then sets no limit.
    pub(crate) fn marked_thinking_limit(
        &self,
        answer_room: u32,
        follows_its_effort: bool,
    ) -> Option<u32> {
        let bound = self
            .keeps_room_to_answer
            .then(|| most_thinking_tokens(answer_room));
        match (self.thinking_budget, bound) {
            (Some(0), _) => Some(0),
            (Some(_), Some(bound)) if follows_its_effort => Some(bound),
            (Some(named), Some(bound)) => Some(named.min(bound)),
            (Some(named), None) => Some(named),
            (None, bound) => bound,
        }
    }

    /// The settings a runtime without the engine's sampler chain can apply,
    /// such as the NPU card's (specs/0094 CCR-3), and the names of those it
    /// cannot, which the caller refuses (CCR-5) rather than ignores.
    pub fn plain_settings(&self) -> PlainSamplerSettings {
        let mirostat = matches!(
            self.draw,
            TokenDraw::Mirostat { .. } | TokenDraw::MirostatV2 { .. }
        );
        let beyond_plain = [
            ("grammar", self.grammar.is_some()),
            ("penalties", self.penalties.is_some()),
            ("dry", self.dry.is_some()),
            ("typical_p", self.typical_p.is_some()),
            ("min_p", self.min_p.is_some()),
            ("xtc", self.xtc.is_some()),
            ("mirostat", mirostat),
            ("thinking_budget", self.thinking_budget.is_some()),
        ];
        PlainSamplerSettings {
            greedy: self.draw == TokenDraw::Likeliest,
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            seed: self.seed,
            json_schema: match &self.grammar {
                Some(GrammarSource::JsonSchema(schema)) => Some(schema.clone()),
                Some(GrammarSource::Lark(_)) | None => None,
            },
            unsupported: beyond_plain
                .into_iter()
                .filter_map(|(name, is_set)| is_set.then_some(name))
                .collect(),
        }
    }

    /// Whether asking the grammar about the chain's choice first gives the
    /// same answers as masking the vocabulary before the chain: always for
    /// the likeliest token over steps that keep it, and for a random draw
    /// only when no step removes candidates (specs/0063, GRD-1 and GRD-11).
    pub(crate) fn grammar_order(&self) -> GrammarOrder {
        let may_remove_the_likeliest_token = self.xtc.is_some() || self.typical_p.is_some();
        let removes_candidates = may_remove_the_likeliest_token
            || self.top_k.is_some_and(|top_k| top_k > 0)
            || self.top_p.is_some_and(|top_p| top_p < 1.0)
            || self.min_p.is_some_and(|min_p| min_p > 0.0);
        let same_either_way = match self.draw {
            TokenDraw::Likeliest => !may_remove_the_likeliest_token,
            TokenDraw::Random => !removes_candidates,
            TokenDraw::Mirostat { .. } | TokenDraw::MirostatV2 { .. } => false,
        };
        if same_either_way {
            GrammarOrder::CheckFirst
        } else {
            GrammarOrder::MaskFirst
        }
    }

    /// The selector of one answer, under the grammar where there is one.
    pub(crate) fn to_token_selector(
        &self,
        model: &Model,
        thinking_gate: ThinkingGate,
        answer_room: u32,
    ) -> Result<TokenSelector, GrammarEngineError> {
        self.to_token_selector_in_order(model, thinking_gate, answer_room, self.grammar_order())
    }

    pub(crate) fn to_token_selector_in_order(
        &self,
        model: &Model,
        thinking_gate: ThinkingGate,
        answer_room: u32,
        grammar_order: GrammarOrder,
    ) -> Result<TokenSelector, GrammarEngineError> {
        let constraint = match &self.grammar {
            Some(source) => {
                let constraint = model.grammar_engine()?.constraint(source)?;
                Some((
                    Box::new(constraint) as Box<dyn TokenConstraint>,
                    GrammarScope::WholeAnswer,
                    grammar_order,
                ))
            }
            None => None,
        };
        Ok(self.selector(
            &model.language_model,
            constraint,
            thinking_gate,
            answer_room,
        ))
    }

    /// The selector of an answer that may or must hold tool calls in the
    /// model's own format, whose grammar takes the place of the settings'
    /// (specs/0170, TCL-3). The grammar is asked about the chain's choice
    /// first: before a call starts it accepts every token, so text is chosen
    /// as without tools.
    pub(crate) fn to_tool_call_selector(
        &self,
        model: &LmModel,
        constraint: Option<CallConstraint>,
        covers_the_turn: bool,
        thinking_gate: ThinkingGate,
        answer_room: u32,
    ) -> TokenSelector {
        let scope = if covers_the_turn {
            GrammarScope::TurnWithCalls
        } else {
            GrammarScope::CallsAfterThinking
        };
        let constraint = constraint.map(|constraint| {
            (
                Box::new(constraint) as Box<dyn TokenConstraint>,
                scope,
                GrammarOrder::CheckFirst,
            )
        });
        self.selector(model, constraint, thinking_gate, answer_room)
    }

    fn selector(
        &self,
        model: &LmModel,
        constraint: Option<(Box<dyn TokenConstraint>, GrammarScope, GrammarOrder)>,
        thinking_gate: ThinkingGate,
        answer_room: u32,
    ) -> TokenSelector {
        let chain = self.sampling_chain(model);
        let budget = self.thinking_limit(answer_room);
        match constraint {
            Some((constraint, scope, order)) => {
                TokenSelector::constrained(chain, constraint, scope, order, thinking_gate, budget)
            }
            None => TokenSelector::unconstrained(
                chain,
                budget.map(|budget| BudgetedThinking::new(thinking_gate, budget)),
            ),
        }
    }

    fn sampling_chain(&self, model: &LmModel) -> LmSampler {
        let steps = self.steps(model).into_iter().map(|(_, sampler)| sampler);
        LmSampler::chain(steps, true)
    }

    /// The steps that are set and the draw, by name, in the runtime's own
    /// order.
    fn steps(&self, model: &LmModel) -> Vec<(&'static str, LmSampler)> {
        let penalties = self.penalties.map(|penalties| {
            LmSampler::penalties(
                model,
                penalties.last_tokens,
                penalties.repeat,
                penalties.frequency,
                penalties.presence,
            )
        });
        let dry = self.dry.as_ref().map(|penalty| {
            LmSampler::dry(
                model,
                penalty.multiplier,
                penalty.base,
                penalty.allowed_length,
                penalty.last_tokens,
                &penalty.sequence_breakers,
            )
        });
        let typical = |p| LmSampler::typical(p, FEWEST_CANDIDATES);
        let top_p = |p| LmSampler::top_p(p, FEWEST_CANDIDATES);
        let min_p = |p| LmSampler::min_p(p, FEWEST_CANDIDATES);
        let xtc = self.xtc.map(|xtc| {
            LmSampler::xtc(xtc.probability, xtc.threshold, FEWEST_CANDIDATES, self.seed)
        });
        [
            ("penalties", penalties),
            ("dry", dry),
            ("top_k", self.top_k.map(LmSampler::top_k)),
            ("typical_p", self.typical_p.map(typical)),
            ("top_p", self.top_p.map(top_p)),
            ("min_p", self.min_p.map(min_p)),
            ("xtc", xtc),
            ("temperature", self.temperature.map(LmSampler::temp)),
            ("draw", Some(self.drawing_step(model))),
        ]
        .into_iter()
        .filter_map(|(name, sampler)| Some((name, sampler?)))
        .collect()
    }

    fn drawing_step(&self, model: &LmModel) -> LmSampler {
        match self.draw {
            TokenDraw::Likeliest => LmSampler::greedy(),
            TokenDraw::Random => LmSampler::dist(self.seed),
            TokenDraw::Mirostat {
                surprise,
                learning_rate,
                candidates,
            } => LmSampler::mirostat(
                model.n_vocab(),
                self.seed,
                surprise,
                learning_rate,
                candidates,
            ),
            TokenDraw::MirostatV2 {
                surprise,
                learning_rate,
            } => LmSampler::mirostat_v2(self.seed, surprise, learning_rate),
        }
    }
}

/// What `SamplerConfig::plain_settings` reads from the settings.
#[derive(Clone, Debug, PartialEq)]
pub struct PlainSamplerSettings {
    pub greedy: bool,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub seed: u32,
    /// The grammar's JSON schema, where it is one: a runtime that holds
    /// answers to a schema takes it in place of the grammar (specs/0108
    /// INP-3).
    pub json_schema: Option<serde_json::Value>,
    /// The settings a plain runtime cannot apply.
    pub unsupported: Vec<&'static str>,
}

#[cfg(test)]
#[path = "sampler_config_tests.rs"]
pub(crate) mod tests;
