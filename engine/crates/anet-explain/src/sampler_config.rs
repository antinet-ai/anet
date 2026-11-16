use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use serde::{Deserialize, Serialize};

use crate::errors::SamplerError;
use crate::token_selection::{GrammarOrder, ThinkingGate, TokenSelector};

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

    pub fn json() -> SamplerConfig {
        SamplerConfig::default().shift(ShiftStep::Grammar {
            root: "root".into(),
            grammar: JSON_GRAMMAR.into(),
        })
    }

    pub fn grammar(grammar: String) -> SamplerConfig {
        SamplerConfig::default().shift(ShiftStep::Grammar {
            root: "root".into(),
            grammar,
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
        }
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
        model: &LlamaModel,
        thinking_gate: ThinkingGate,
    ) -> Result<TokenSelector, SamplerError> {
        self.to_token_selector_in_order(model, thinking_gate, self.grammar_order())
    }

    pub(crate) fn to_token_selector_in_order(
        &self,
        model: &LlamaModel,
        thinking_gate: ThinkingGate,
        grammar_order: GrammarOrder,
    ) -> Result<TokenSelector, SamplerError> {
        let sample_step = self
            .sample_step
            .clone()
            .ok_or(SamplerError::MissingSampleStep)?;

        let grammar_steps: Vec<&ShiftStep> = self
            .steps
            .iter()
            .filter(|step| matches!(step, ShiftStep::Grammar { .. }))
            .collect();
        if grammar_steps.len() > 1 {
            return Err(SamplerError::SeveralGrammars {
                count: grammar_steps.len(),
            });
        }
        let grammar = grammar_steps
            .first()
            .map(|step| self.build_step(model, (*step).clone()))
            .transpose()?;

        let mut shift_steps = self
            .steps
            .iter()
            .filter(|step| !matches!(step, ShiftStep::Grammar { .. }))
            .map(|step| self.build_step(model, step.clone()))
            .collect::<Result<Vec<_>, SamplerError>>()?;

        let final_sampler = match sample_step {
            SampleStep::Dist => LlamaSampler::dist(self.seed),
            SampleStep::Greedy => LlamaSampler::greedy(),
            SampleStep::MirostatV1 { tau, eta, m } => {
                LlamaSampler::mirostat(model.n_vocab(), self.seed, tau, eta, m)
            }
            SampleStep::MirostatV2 { tau, eta } => LlamaSampler::mirostat_v2(self.seed, tau, eta),
        };

        shift_steps.push(final_sampler);
        let chain = LlamaSampler::chain(shift_steps, true);

        Ok(match grammar {
            Some(grammar) => {
                TokenSelector::constrained(chain, grammar, grammar_order, thinking_gate)
            }
            None => TokenSelector::unconstrained(chain),
        })
    }

    fn build_step(
        &self,
        model: &LlamaModel,
        step: ShiftStep,
    ) -> Result<LlamaSampler, SamplerError> {
        match step {
            ShiftStep::TopK { top_k } => Ok(LlamaSampler::top_k(top_k)),
            ShiftStep::TopP { min_keep, top_p } => {
                Ok(LlamaSampler::top_p(top_p, min_keep as usize))
            }
            ShiftStep::XTC {
                xtc_probability,
                xtc_threshold,
                min_keep,
            } => Ok(LlamaSampler::xtc(
                xtc_probability,
                xtc_threshold,
                min_keep as usize,
                self.seed,
            )),
            ShiftStep::TypicalP { typ_p, min_keep } => {
                Ok(LlamaSampler::typical(typ_p, min_keep as usize))
            }
            ShiftStep::MinP { min_keep, min_p } => {
                Ok(LlamaSampler::min_p(min_p, min_keep as usize))
            }
            ShiftStep::Grammar { grammar, root } => {
                Ok(LlamaSampler::grammar(model, &grammar, &root)?)
            }
            ShiftStep::DRY {
                multiplier,
                base,
                allowed_length,
                penalty_last_n,
                seq_breakers,
            } => Ok(LlamaSampler::dry(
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
            } => Ok(LlamaSampler::penalties(
                penalty_last_n,
                penalty_repeat,
                penalty_freq,
                penalty_present,
            )),
            ShiftStep::Temperature { temperature } => Ok(LlamaSampler::temp(temperature)),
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

const JSON_GRAMMAR: &str = r#"# this default gbnf grammar forces valid json output
root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null") ws

object ::=
"{" ws (
            string ":" ws value
    ("," ws string ":" ws value)*
)? "}" ws

array  ::=
"[" ws (
            value
    ("," ws value)*
)? "]" ws

string ::=
"\"" (
    [^"\\\x7F\x00-\x1F] |
    "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4}) # escapes
)* "\"" ws

number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9] [1-9]{0,15})? ws

# Optional space: by convention, applied in this grammar after literal chars when allowed
ws ::= | " " | "\n" [ \t]{0,20}"#;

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
    Grammar {
        root: String,
        grammar: String,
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
                root: "superroot".into(),
                grammar: "...".into(),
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
