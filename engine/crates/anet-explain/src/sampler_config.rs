use anet_lm::model::LmModel;
use anet_lm::sampling::LmSampler;
use serde::{Deserialize, Serialize};

use crate::call_constraint::CallConstraint;
use crate::errors::SamplerError;
use crate::grammar_engine::{GrammarSource, TokenConstraint};
use crate::llm::Model;
use crate::token_selection::{
    BudgetedThinking, GrammarOrder, GrammarScope, ThinkingBudget, ThinkingGate, TokenSelector,
};

/// Some simple presets, that can be useful for basic sampling.
pub struct SamplerPresets;

impl SamplerPresets {
    pub fn top_k(k: i32) -> SamplerConfig {
        SamplerConfig::new()
            .shift(ShiftStep::TopK { top_k: k })
            .sample(SampleStep::Dist)
    }

    pub fn top_p(p: f32) -> SamplerConfig {
        SamplerConfig::new()
            .shift(ShiftStep::TopP {
                min_keep: 0,
                top_p: p,
            })
            .sample(SampleStep::Dist)
    }

    pub fn greedy() -> SamplerConfig {
        SamplerConfig::new().sample(SampleStep::Greedy)
    }

    pub fn temperature(temperature: f32) -> SamplerConfig {
        SamplerConfig::new()
            .shift(ShiftStep::Temperature { temperature })
            .sample(SampleStep::Dist)
    }

    pub fn dry() -> SamplerConfig {
        SamplerConfig::new()
            .shift(ShiftStep::DRY {
                multiplier: 0.0,
                base: 1.75,
                allowed_length: 2,
                penalty_last_n: -1,
                seq_breakers: vec![
                    "\n".to_string(),
                    ":".to_string(),
                    "\"".to_string(),
                    "*".to_string(),
                ],
            })
            .sample(SampleStep::Dist)
    }

    /// Any JSON object.
    pub fn json() -> SamplerConfig {
        SamplerConfig::default().shift(ShiftStep::Grammar {
            source: GrammarSource::any_json_object(),
        })
    }

    /// An answer that validates against `schema`.
    pub fn json_schema(schema: serde_json::Value) -> SamplerConfig {
        SamplerConfig::default().shift(ShiftStep::Grammar {
            source: GrammarSource::JsonSchema(schema),
        })
    }

    /// An answer that follows `grammar`, written in llguidance's grammar
    /// format with the rule `start`.
    pub fn grammar(grammar: String) -> SamplerConfig {
        SamplerConfig::default().shift(ShiftStep::Grammar {
            source: GrammarSource::Lark(grammar),
        })
    }
}

/// Underlying sampler configuration API, with much more control and details.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplerConfig {
    steps: Vec<ShiftStep>,
    sample_step: Option<SampleStep>,
    #[serde(skip, default = "default_seed")]
    seed: u32,
    /// The most tokens the answer may spend inside its thinking block
    /// before the engine closes it (specs/0136, TBG-1); `None` sets no
    /// limit.
    #[serde(default)]
    thinking_budget: Option<u32>,
    /// The effort given to a chat template that reads `reasoning_effort`
    /// (specs/0139, RSN-9); `None` gives it none.
    #[serde(default)]
    reasoning_effort: Option<ReasoningEffort>,
}

/// How hard a model whose chat template reads `reasoning_effort` reasons
/// before it answers (specs/0139, RSN-9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Low,
    Medium,
    High,
}

impl ReasoningEffort {
    /// The value the chat template reads.
    pub fn template_value(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

fn default_seed() -> u32 {
    1234
}

impl SamplerConfig {
    pub fn new() -> Self {
        Self {
            steps: vec![],
            seed: 1234,
            sample_step: None,
            thinking_budget: None,
            reasoning_effort: None,
        }
    }

    /// Gives the chat template `effort` as its `reasoning_effort`, where the
    /// template reads one (specs/0139, RSN-9).
    pub fn with_reasoning_effort(mut self, effort: ReasoningEffort) -> Self {
        self.reasoning_effort = Some(effort);
        self
    }

    pub fn reasoning_effort(&self) -> Option<ReasoningEffort> {
        self.reasoning_effort
    }

    /// Limits the answer's thinking block to `tokens` tokens, after which
    /// the engine writes the model's close marker (specs/0136, TBG-1).
    pub fn with_thinking_budget(mut self, tokens: u32) -> Self {
        self.thinking_budget = Some(tokens);
        self
    }

    pub fn thinking_budget(&self) -> Option<u32> {
        self.thinking_budget
    }

    /// The seed of the distribution samplers, so a caller can repeat a
    /// sampled answer (specs/0015, SRV-10).
    pub fn with_seed(mut self, seed: u32) -> Self {
        self.seed = seed;
        self
    }

    pub fn seed(&self) -> u32 {
        self.seed
    }

    /// Appends a shift step to the end of the sampler chain.
    pub fn shift(mut self, step: ShiftStep) -> Self {
        self.steps.push(step);
        self
    }

    /// Prepends a shift step to the beginning of the sampler chain.
    /// This ensures the step is applied before any other shift steps.
    pub fn prepend(mut self, step: ShiftStep) -> Self {
        self.steps.insert(0, step);
        self
    }

    pub fn sample(mut self, step: SampleStep) -> Self {
        self.sample_step = Some(step);
        self
    }

    /// The settings a runtime without the engine's sampler chain can apply, such as the NPU card's
    /// (specs/0094 CCR-3), and the names of the steps it cannot, which the caller refuses
    /// (CCR-5) rather than ignores.
    pub fn plain_settings(&self) -> PlainSamplerSettings {
        let mut settings = PlainSamplerSettings {
            greedy: matches!(self.sample_step, Some(SampleStep::Greedy)),
            temperature: None,
            top_p: None,
            top_k: None,
            seed: self.seed,
            json_schema: None,
            unsupported: Vec::new(),
        };
        for step in &self.steps {
            match step {
                ShiftStep::TopK { top_k } => settings.top_k = Some(*top_k),
                ShiftStep::TopP { top_p, .. } => settings.top_p = Some(*top_p),
                ShiftStep::Temperature { temperature } => settings.temperature = Some(*temperature),
                ShiftStep::Grammar { source } => {
                    if let GrammarSource::JsonSchema(schema) = source {
                        settings.json_schema = Some(schema.clone());
                    }
                    settings.unsupported.push("grammar");
                }
                ShiftStep::MinP { .. } => settings.unsupported.push("min_p"),
                ShiftStep::XTC { .. } => settings.unsupported.push("xtc"),
                ShiftStep::TypicalP { .. } => settings.unsupported.push("typical_p"),
                ShiftStep::DRY { .. } => settings.unsupported.push("dry"),
                ShiftStep::Penalties { .. } => settings.unsupported.push("penalties"),
            }
        }
        match self.sample_step {
            Some(SampleStep::MirostatV1 { .. }) | Some(SampleStep::MirostatV2 { .. }) => {
                settings.unsupported.push("mirostat")
            }
            Some(SampleStep::Dist) | Some(SampleStep::Greedy) | None => {}
        }
        if self.thinking_budget.is_some() {
            settings.unsupported.push("thinking_budget");
        }
        settings
    }

    /// Whether asking the grammar about the chain's choice first gives the
    /// same answers as masking the vocabulary before the chain: always for
    /// a greedy choice over steps that only rescale logits, and for a
    /// random draw only when no step removes candidates (specs/0063, GRD-1
    /// and GRD-11).
    pub(crate) fn grammar_order(&self) -> GrammarOrder {
        let may_remove_the_likeliest_token = self
            .steps
            .iter()
            .any(|step| matches!(step, ShiftStep::XTC { .. } | ShiftStep::TypicalP { .. }));
        let truncates = self.steps.iter().any(ShiftStep::truncates);
        match self.sample_step {
            Some(SampleStep::Greedy) if !may_remove_the_likeliest_token => GrammarOrder::CheckFirst,
            Some(SampleStep::Dist) if !truncates => GrammarOrder::CheckFirst,
            _ => GrammarOrder::MaskFirst,
        }
    }

    /// The selector of one answer. The grammar step, wherever it stands in
    /// the configuration, is taken out of the chain and constrains the
    /// chain's choice in the order `grammar_order` gives.
    pub(crate) fn to_token_selector(
        &self,
        model: &Model,
        thinking_gate: ThinkingGate,
    ) -> Result<TokenSelector, SamplerError> {
        self.to_token_selector_in_order(model, thinking_gate, self.grammar_order())
    }

    /// The grammar of the configuration, where it has one.
    pub(crate) fn grammar_source(&self) -> Result<Option<&GrammarSource>, SamplerError> {
        let mut sources = self.steps.iter().filter_map(|step| match step {
            ShiftStep::Grammar { source } => Some(source),
            _ => None,
        });
        let first = sources.next();
        let further = sources.count();
        if further > 0 {
            return Err(SamplerError::SeveralGrammars { count: further + 1 });
        }
        Ok(first)
    }

    pub(crate) fn to_token_selector_in_order(
        &self,
        model: &Model,
        thinking_gate: ThinkingGate,
        grammar_order: GrammarOrder,
    ) -> Result<TokenSelector, SamplerError> {
        let constraint: Option<Box<dyn TokenConstraint>> = match self.grammar_source()? {
            Some(source) => Some(Box::new(model.grammar_engine()?.constraint(source)?)),
            None => None,
        };
        let chain = self.sampling_chain(&model.language_model)?;
        let budget = self.thinking_budget.map(ThinkingBudget::new);
        Ok(match constraint {
            Some(constraint) => TokenSelector::constrained(
                chain,
                constraint,
                GrammarScope::WholeAnswer,
                grammar_order,
                thinking_gate,
                budget,
            ),
            None => TokenSelector::unconstrained(
                chain,
                budget.map(|budget| BudgetedThinking::new(thinking_gate, budget)),
            ),
        })
    }

    /// The selector of an answer that may or must hold tool calls in the
    /// model's own format, whose grammar takes the place of the
    /// configuration's (specs/0170, TCL-3). The grammar is asked about the
    /// chain's choice first: before a call starts it accepts every token, so
    /// text is chosen as without tools.
    pub(crate) fn to_tool_call_selector(
        &self,
        model: &LmModel,
        constraint: Option<CallConstraint>,
        must_call: bool,
        thinking_gate: ThinkingGate,
    ) -> Result<TokenSelector, SamplerError> {
        let chain = self.sampling_chain(model)?;
        let budget = self.thinking_budget.map(ThinkingBudget::new);
        let scope = if must_call {
            GrammarScope::TurnWithCalls
        } else {
            GrammarScope::CallsAfterThinking
        };
        Ok(match constraint {
            Some(constraint) => TokenSelector::constrained(
                chain,
                Box::new(constraint),
                scope,
                GrammarOrder::CheckFirst,
                thinking_gate,
                budget,
            ),
            None => TokenSelector::unconstrained(
                chain,
                budget.map(|budget| BudgetedThinking::new(thinking_gate, budget)),
            ),
        })
    }

    /// The chain of every step but the grammar, ending in the step that
    /// selects a token.
    pub(crate) fn sampling_chain(&self, model: &LmModel) -> Result<LmSampler, SamplerError> {
        let sample_step = self
            .sample_step
            .clone()
            .ok_or(SamplerError::MissingSampleStep)?;

        let mut shift_steps = self
            .steps
            .iter()
            .filter(|step| !matches!(step, ShiftStep::Grammar { .. }))
            .map(|step| self.build_step(model, step.clone()))
            .collect::<Result<Vec<_>, SamplerError>>()?;

        let final_sampler = match sample_step {
            SampleStep::Dist => LmSampler::dist(self.seed),
            SampleStep::Greedy => LmSampler::greedy(),
            SampleStep::MirostatV1 { tau, eta, m } => {
                LmSampler::mirostat(model.n_vocab(), self.seed, tau, eta, m)
            }
            SampleStep::MirostatV2 { tau, eta } => LmSampler::mirostat_v2(self.seed, tau, eta),
        };

        shift_steps.push(final_sampler);
        Ok(LmSampler::chain(shift_steps, true))
    }

    fn build_step(
        &self,
        model: &LmModel,
        step: ShiftStep,
    ) -> Result<LmSampler, SamplerError> {
        match step {
            ShiftStep::TopK { top_k } => Ok(LmSampler::top_k(top_k)),
            ShiftStep::TopP { min_keep, top_p } => {
                Ok(LmSampler::top_p(top_p, min_keep as usize))
            }
            ShiftStep::XTC {
                xtc_probability,
                xtc_threshold,
                min_keep,
            } => Ok(LmSampler::xtc(
                xtc_probability,
                xtc_threshold,
                min_keep as usize,
                self.seed,
            )),
            ShiftStep::TypicalP { typ_p, min_keep } => {
                Ok(LmSampler::typical(typ_p, min_keep as usize))
            }
            ShiftStep::MinP { min_keep, min_p } => {
                Ok(LmSampler::min_p(min_p, min_keep as usize))
            }
            ShiftStep::Grammar { .. } => Err(SamplerError::GrammarInChain),
            ShiftStep::DRY {
                multiplier,
                base,
                allowed_length,
                penalty_last_n,
                seq_breakers,
            } => Ok(LmSampler::dry(
                model,
                multiplier,
                base,
                allowed_length,
                penalty_last_n,
                seq_breakers,
            )),
            ShiftStep::Penalties {
                penalty_last_n,
                penalty_repeat,
                penalty_freq,
                penalty_present,
            } => Ok(LmSampler::penalties(
                penalty_last_n,
                penalty_repeat,
                penalty_freq,
                penalty_present,
            )),
            ShiftStep::Temperature { temperature } => Ok(LmSampler::temp(temperature)),
        }
    }
}

impl Default for SamplerConfig {
    fn default() -> SamplerConfig {
        SamplerConfig::new()
            .shift(ShiftStep::TopK { top_k: 20 })
            .shift(ShiftStep::TopP {
                top_p: 0.95,
                min_keep: 1,
            })
            .shift(ShiftStep::Temperature { temperature: 0.6 })
            .sample(SampleStep::Dist)
    }
}

/// What `SamplerConfig::plain_settings` reads from a chain.
#[derive(Clone, Debug, PartialEq)]
pub struct PlainSamplerSettings {
    pub greedy: bool,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub seed: u32,
    /// The JSON schema of the grammar step, when it is one: a runtime that holds answers to a
    /// schema takes it in place of the step (specs/0108 INP-3).
    pub json_schema: Option<serde_json::Value>,
    /// The steps of the chain a plain runtime cannot apply.
    pub unsupported: Vec<&'static str>,
}

/// ----- Sampler Methods -----

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum ShiftStep {
    TopK {
        top_k: i32,
    },
    TopP {
        min_keep: u32,
        top_p: f32,
    },
    MinP {
        min_keep: u32,
        min_p: f32,
    },
    #[serde(rename = "xtc")]
    XTC {
        xtc_probability: f32,
        xtc_threshold: f32,
        min_keep: u32,
    },
    TypicalP {
        typ_p: f32,
        min_keep: u32,
    },
    /// What the answer must follow. It is not a step of the chain: the
    /// selector asks it about the chain's choice (specs/0063, GRD-1).
    Grammar {
        source: GrammarSource,
    },
    #[serde(rename = "dry")]
    DRY {
        multiplier: f32,
        base: f32,
        allowed_length: i32,
        penalty_last_n: i32,
        seq_breakers: Vec<String>,
    },
    Penalties {
        penalty_last_n: i32,
        penalty_repeat: f32,
        penalty_freq: f32,
        penalty_present: f32,
    },
    Temperature {
        temperature: f32,
    },
}
impl ShiftStep {
    /// Whether the step removes candidates, so that what it keeps depends
    /// on which tokens it was given.
    fn truncates(&self) -> bool {
        match self {
            ShiftStep::TopK { top_k } => *top_k > 0,
            ShiftStep::TopP { top_p, .. } => *top_p < 1.0,
            ShiftStep::MinP { min_p, .. } => *min_p > 0.0,
            ShiftStep::XTC { .. } | ShiftStep::TypicalP { .. } => true,
            ShiftStep::Grammar { .. }
            | ShiftStep::DRY { .. }
            | ShiftStep::Penalties { .. }
            | ShiftStep::Temperature { .. } => false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum SampleStep {
    Dist,
    Greedy,
    MirostatV1 { tau: f32, eta: f32, m: i32 },
    MirostatV2 { tau: f32, eta: f32 },
}

#[cfg(test)]
mod plain_settings_tests {
    use super::*;

    /// specs/0094 CCR-3 and CCR-5.
    #[test]
    fn a_chain_is_read_as_plain_settings_and_its_other_steps_named() {
        let sampled = SamplerConfig::new()
            .shift(ShiftStep::TopK { top_k: 40 })
            .shift(ShiftStep::TopP {
                min_keep: 1,
                top_p: 0.9,
            })
            .shift(ShiftStep::Temperature { temperature: 0.7 })
            .with_seed(7)
            .sample(SampleStep::Dist);
        let settings = sampled.plain_settings();
        assert!(!settings.greedy);
        assert_eq!(settings.top_k, Some(40));
        assert_eq!(settings.top_p, Some(0.9));
        assert_eq!(settings.temperature, Some(0.7));
        assert_eq!(settings.seed, 7);
        assert!(settings.unsupported.is_empty());
        assert!(SamplerPresets::greedy().plain_settings().greedy);
        let constrained = SamplerPresets::json().sample(SampleStep::Greedy);
        assert_eq!(constrained.plain_settings().unsupported, vec!["grammar"]);
        assert_eq!(
            constrained.plain_settings().json_schema,
            Some(serde_json::json!({ "type": "object" }))
        );
        assert_eq!(settings.json_schema, None);
    }

    /// specs/0108 INP-3: a grammar in the engine's grammar language has no schema to hand on.
    #[test]
    fn a_grammar_without_a_schema_has_none_to_hand_on() {
        let lark = SamplerPresets::grammar("start: \"yes\" | \"no\"".to_string());
        let settings = lark.plain_settings();
        assert_eq!(settings.json_schema, None);
        assert_eq!(settings.unsupported, vec!["grammar"]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shift_appends_to_end() {
        let config = SamplerConfig::new()
            .shift(ShiftStep::TopK { top_k: 40 })
            .shift(ShiftStep::Temperature { temperature: 0.8 });

        assert_eq!(config.steps.len(), 2);
        // Verify order: TopK first, Temperature second
        assert!(matches!(config.steps[0], ShiftStep::TopK { .. }));
        assert!(matches!(config.steps[1], ShiftStep::Temperature { .. }));
    }

    #[test]
    fn test_prepend_adds_to_beginning() {
        let config = SamplerConfig::new()
            .shift(ShiftStep::TopK { top_k: 40 })
            .prepend(ShiftStep::Temperature { temperature: 0.8 });

        assert_eq!(config.steps.len(), 2);
        // Verify order: Temperature first (prepended), TopK second
        assert!(matches!(config.steps[0], ShiftStep::Temperature { .. }));
        assert!(matches!(config.steps[1], ShiftStep::TopK { .. }));
    }

    #[test]
    fn test_serialize_deserialize_round_trip() {
        let config = SamplerConfig::default();
        let json = serde_json::to_string(&config).unwrap();
        let deserialized: SamplerConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(format!("{:?}", config), format!("{:?}", deserialized));
    }

    #[test]
    fn test_grammar_prepend_with_custom_sampler() {
        let config = SamplerConfig::new()
            .shift(ShiftStep::TopK { top_k: 64 })
            .shift(ShiftStep::TopP {
                top_p: 0.95,
                min_keep: 2,
            })
            .shift(ShiftStep::Temperature { temperature: 0.8 })
            .prepend(ShiftStep::Grammar {
                source: GrammarSource::Lark("start: /[a-z]+/".to_string()),
            });

        assert_eq!(config.steps.len(), 4);
        // Verify grammar is at the beginning
        assert!(matches!(config.steps[0], ShiftStep::Grammar { .. }));
        // Verify custom sampler steps follow
        assert!(matches!(config.steps[1], ShiftStep::TopK { .. }));
        assert!(matches!(config.steps[2], ShiftStep::TopP { .. }));
        assert!(matches!(config.steps[3], ShiftStep::Temperature { .. }));
    }
}
