//! Chooses each token of an answer from the sampling chain and, when the
//! request has one, its grammar (specs/0063, GRD-1 to GRD-6 and GRD-11 to
//! GRD-13).

use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::model::{AddBos, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::data_array::LlamaTokenDataArray;
use llama_cpp_2::token::LlamaToken;

use crate::errors::{GenerationFailure, TokenSelectionError};
use crate::grammar_engine::TokenConstraint;
use crate::tokenizer::is_control_token;

const THINKING_OPEN_TEXT: &str = "<think>";
const THINKING_CLOSE_TEXT: &str = "</think>";

/// Which logits a token is chosen from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LogitsAt {
    /// The batch index of one of the rows of the last decode.
    Row(i32),
}

impl LogitsAt {
    fn sampler_index(self) -> i32 {
        match self {
            Self::Row(row) => row,
        }
    }
}

/// Whether the grammar is asked about the chain's choice first, or masks
/// the whole vocabulary before the chain on every token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GrammarOrder {
    CheckFirst,
    MaskFirst,
}

/// The two vocabulary tokens that open and close a model's thinking block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ThinkingMarkers {
    open: LlamaToken,
    close: LlamaToken,
}

impl ThinkingMarkers {
    /// The markers of `model`, or `None` when its vocabulary does not hold
    /// each of them as one token.
    pub(crate) fn of(model: &LlamaModel) -> Result<Option<Self>, TokenSelectionError> {
        let open = single_token(model, THINKING_OPEN_TEXT)?;
        let close = single_token(model, THINKING_CLOSE_TEXT)?;
        Ok(open.zip(close).map(|(open, close)| Self { open, close }))
    }

    #[cfg(test)]
    pub(crate) fn from_tokens(open: LlamaToken, close: LlamaToken) -> Self {
        Self { open, close }
    }

    pub(crate) fn open(&self) -> LlamaToken {
        self.open
    }

    pub(crate) fn close(&self) -> LlamaToken {
        self.close
    }
}

fn single_token(model: &LlamaModel, text: &str) -> Result<Option<LlamaToken>, TokenSelectionError> {
    let tokens = model.str_to_token(text, AddBos::Never)?;
    match tokens.as_slice() {
        [token] => Ok(Some(*token)),
        _ => Ok(None),
    }
}

/// Where an answer stands relative to the thinking block when its first
/// token is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThinkingGate {
    /// The grammar applies from the first token.
    Closed,
    /// The answer may open a thinking block with its first token.
    MayOpen(ThinkingMarkers),
    /// The prompt already opened a thinking block.
    Open(ThinkingMarkers),
}

impl ThinkingGate {
    /// The gate for an answer to a prompt that ends with `prompt_tail`.
    /// Only the generation prompt is looked at, the tokens after the last
    /// control token, so marker text inside a message cannot move the gate.
    pub(crate) fn for_prompt(
        model: &LlamaModel,
        markers: Option<ThinkingMarkers>,
        thinking_disabled: bool,
        prompt_tail: &[LlamaToken],
    ) -> Self {
        let Some(markers) = markers else {
            return Self::Closed;
        };
        if thinking_disabled {
            return Self::Closed;
        }
        for token in prompt_tail.iter().rev() {
            if *token == markers.open {
                return Self::Open(markers);
            }
            if *token == markers.close {
                return Self::Closed;
            }
            if is_control_token(model, *token) {
                break;
            }
        }
        Self::MayOpen(markers)
    }
}

/// How many tokens an answer may spend inside its thinking block, and how
/// many it has spent; the markers themselves are not counted (specs/0136,
/// TBG-1 and TBG-2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ThinkingBudget {
    limit: u32,
    spent: u32,
}

impl ThinkingBudget {
    pub(crate) fn new(limit: u32) -> Self {
        Self { limit, spent: 0 }
    }

    fn is_spent(&self) -> bool {
        self.spent >= self.limit
    }

    fn count_thinking_token(&mut self) {
        self.spent = self.spent.saturating_add(1);
    }
}

/// The thinking state of an answer without a grammar, kept only when the
/// request set a thinking budget, so an answer without one is chosen
/// exactly as before (specs/0136, TBG-3).
pub(crate) struct BudgetedThinking {
    gate: ThinkingGate,
    budget: ThinkingBudget,
    /// The markers of a thinking block that is over or was never opened:
    /// a second block would think outside the budget, so its open marker
    /// is never chosen again (specs/0140, TBR-1).
    block_over: Option<ThinkingMarkers>,
    candidates: LlamaTokenDataArray,
}

impl BudgetedThinking {
    pub(crate) fn new(gate: ThinkingGate, budget: ThinkingBudget) -> Self {
        Self {
            gate,
            budget,
            block_over: None,
            candidates: LlamaTokenDataArray::new(Vec::new(), false),
        }
    }
}

/// A chosen token, and whether it belongs to a thinking block the grammar
/// was held back for, which is kept out of the answer's content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SelectedToken {
    pub(crate) token: LlamaToken,
    pub(crate) withheld: bool,
}

impl SelectedToken {
    /// What it means that this token is the model's end of answer: an
    /// answer that ends while its thinking block is open never reached
    /// the request's grammar, so it is a failure, not an empty answer
    /// (specs/0063, GRD-13).
    pub(crate) fn as_end_of_answer(&self) -> Result<(), GenerationFailure> {
        if self.withheld {
            return Err(GenerationFailure::AnswerEndedInsideThinking);
        }
        Ok(())
    }
}

/// What the selector did over one answer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SelectionCounts {
    pub(crate) kept_tokens: u64,
    pub(crate) grammar_advances: u64,
    pub(crate) full_vocabulary_masks: u64,
}

pub(crate) enum TokenSelector {
    Unconstrained {
        chain: LlamaSampler,
        counts: SelectionCounts,
        thinking: Option<BudgetedThinking>,
    },
    Constrained(ConstrainedSelector),
}

impl TokenSelector {
    pub(crate) fn unconstrained(chain: LlamaSampler, thinking: Option<BudgetedThinking>) -> Self {
        Self::Unconstrained {
            chain,
            counts: SelectionCounts::default(),
            thinking,
        }
    }

    pub(crate) fn constrained(
        chain: LlamaSampler,
        grammar: Box<dyn TokenConstraint>,
        order: GrammarOrder,
        gate: ThinkingGate,
        budget: Option<ThinkingBudget>,
    ) -> Self {
        Self::Constrained(ConstrainedSelector {
            chain,
            grammar,
            order,
            gate,
            budget,
            candidates: LlamaTokenDataArray::new(Vec::new(), false),
            counts: SelectionCounts::default(),
        })
    }

    #[cfg(test)]
    pub(crate) fn counts(&self) -> SelectionCounts {
        match self {
            Self::Unconstrained { counts, .. } => *counts,
            Self::Constrained(selector) => selector.counts,
        }
    }

    /// Chooses the next token from the logits of the last decoded position
    /// and advances the chain and the grammar by it.
    pub(crate) fn select(
        &mut self,
        ctx: &LlamaContext,
        logits_at: LogitsAt,
    ) -> Result<SelectedToken, TokenSelectionError> {
        match self {
            Self::Unconstrained {
                chain,
                counts,
                thinking,
            } => {
                let token = match thinking {
                    Some(thinking) => thinking.select(chain, ctx, logits_at)?,
                    None => chain.sample(ctx, logits_at.sampler_index()),
                };
                counts.kept_tokens += 1;
                Ok(SelectedToken {
                    token,
                    withheld: false,
                })
            }
            Self::Constrained(selector) => selector.select(ctx, logits_at),
        }
    }
}

impl BudgetedThinking {
    /// The next token of an answer without a grammar: the chain's choice,
    /// except that a spent budget inside the thinking block gives the
    /// close marker, and a block that is over is never opened again. The
    /// thinking text stays in the answer's content as it does without a
    /// budget.
    fn select(
        &mut self,
        chain: &mut LlamaSampler,
        ctx: &LlamaContext,
        logits_at: LogitsAt,
    ) -> Result<LlamaToken, TokenSelectionError> {
        match self.gate {
            ThinkingGate::Open(markers) => {
                if self.budget.is_spent() {
                    chain.accept(markers.close);
                    self.close_block(markers);
                    return Ok(markers.close);
                }
                let token = chain.sample(ctx, logits_at.sampler_index());
                if token == markers.close {
                    self.close_block(markers);
                } else {
                    self.budget.count_thinking_token();
                }
                Ok(token)
            }
            ThinkingGate::MayOpen(markers) => {
                let token = chain.sample(ctx, logits_at.sampler_index());
                if token == markers.open {
                    self.gate = ThinkingGate::Open(markers);
                } else {
                    self.close_block(markers);
                }
                Ok(token)
            }
            ThinkingGate::Closed => match self.block_over {
                Some(markers) => self.select_without(chain, ctx, logits_at, markers.open),
                None => Ok(chain.sample(ctx, logits_at.sampler_index())),
            },
        }
    }

    fn close_block(&mut self, markers: ThinkingMarkers) {
        self.gate = ThinkingGate::Closed;
        self.block_over = Some(markers);
    }

    /// The chain's choice with `banned` taken out of the vocabulary, then
    /// accepted by the chain, as `LlamaSampler::sample` does for its own
    /// choice.
    fn select_without(
        &mut self,
        chain: &mut LlamaSampler,
        ctx: &LlamaContext,
        logits_at: LogitsAt,
        banned: LlamaToken,
    ) -> Result<LlamaToken, TokenSelectionError> {
        self.candidates.data.clear();
        match logits_at {
            LogitsAt::Row(row) => self.candidates.data.extend(ctx.candidates_ith(row)),
        }
        self.candidates.selected = None;
        self.candidates.sorted = false;
        for candidate in self.candidates.data.iter_mut() {
            if candidate.id() == banned {
                candidate.set_logit(f32::NEG_INFINITY);
            }
        }
        chain.apply(&mut self.candidates);
        let token = self
            .candidates
            .selected_token()
            .ok_or(TokenSelectionError::ChainSelectedNothing)?;
        chain.accept(token);
        Ok(token)
    }
}

pub(crate) struct ConstrainedSelector {
    chain: LlamaSampler,
    grammar: Box<dyn TokenConstraint>,
    order: GrammarOrder,
    gate: ThinkingGate,
    budget: Option<ThinkingBudget>,
    candidates: LlamaTokenDataArray,
    counts: SelectionCounts,
}

impl ConstrainedSelector {
    fn select(
        &mut self,
        ctx: &LlamaContext,
        logits_at: LogitsAt,
    ) -> Result<SelectedToken, TokenSelectionError> {
        match self.gate {
            ThinkingGate::Open(markers) => {
                let budget_spent = self.budget.is_some_and(|budget| budget.is_spent());
                let token = if budget_spent {
                    self.chain.accept(markers.close);
                    markers.close
                } else {
                    self.chain.sample(ctx, logits_at.sampler_index())
                };
                if token == markers.close {
                    self.gate = ThinkingGate::Closed;
                } else if let Some(budget) = self.budget.as_mut() {
                    budget.count_thinking_token();
                }
                self.counts.kept_tokens += 1;
                Ok(SelectedToken {
                    token,
                    withheld: true,
                })
            }
            ThinkingGate::MayOpen(markers) => {
                let chain_choice = self.chain_choice(ctx, logits_at)?;
                if chain_choice == markers.open {
                    self.chain.accept(chain_choice);
                    self.gate = ThinkingGate::Open(markers);
                    self.counts.kept_tokens += 1;
                    return Ok(SelectedToken {
                        token: chain_choice,
                        withheld: true,
                    });
                }
                self.gate = ThinkingGate::Closed;
                self.select_under_grammar(ctx, logits_at, Some(chain_choice))
            }
            ThinkingGate::Closed => self.select_under_grammar(ctx, logits_at, None),
        }
    }

    fn refill_candidates(&mut self, ctx: &LlamaContext, logits_at: LogitsAt) {
        self.candidates.data.clear();
        match logits_at {
            LogitsAt::Row(row) => self.candidates.data.extend(ctx.candidates_ith(row)),
        }
        self.candidates.selected = None;
        self.candidates.sorted = false;
    }

    /// The chain's choice over the full logits, without advancing the chain.
    fn chain_choice(
        &mut self,
        ctx: &LlamaContext,
        logits_at: LogitsAt,
    ) -> Result<LlamaToken, TokenSelectionError> {
        self.refill_candidates(ctx, logits_at);
        self.chain.apply(&mut self.candidates);
        self.candidates
            .selected_token()
            .ok_or(TokenSelectionError::ChainSelectedNothing)
    }

    fn select_under_grammar(
        &mut self,
        ctx: &LlamaContext,
        logits_at: LogitsAt,
        chain_choice_already_made: Option<LlamaToken>,
    ) -> Result<SelectedToken, TokenSelectionError> {
        let token = match self.order {
            GrammarOrder::CheckFirst => {
                let chain_choice = match chain_choice_already_made {
                    Some(token) => token,
                    None => self.chain_choice(ctx, logits_at)?,
                };
                if self.grammar.accepts(chain_choice)? {
                    chain_choice
                } else {
                    self.masked_choice(ctx, logits_at)?
                }
            }
            GrammarOrder::MaskFirst => self.masked_choice(ctx, logits_at)?,
        };

        self.grammar.advance(token)?;
        self.counts.grammar_advances += 1;
        self.chain.accept(token);
        self.counts.kept_tokens += 1;
        Ok(SelectedToken {
            token,
            withheld: false,
        })
    }

    /// The chain's choice among the tokens the grammar accepts.
    fn masked_choice(
        &mut self,
        ctx: &LlamaContext,
        logits_at: LogitsAt,
    ) -> Result<LlamaToken, TokenSelectionError> {
        self.refill_candidates(ctx, logits_at);
        self.grammar.mask(&mut self.candidates)?;
        self.counts.full_vocabulary_masks += 1;
        let grammar_accepts_nothing = self
            .candidates
            .data
            .iter()
            .all(|candidate| candidate.logit() == f32::NEG_INFINITY);
        if grammar_accepts_nothing {
            return Err(GenerationFailure::GrammarAcceptsNothing.into());
        }
        self.chain.apply(&mut self.candidates);
        self.candidates
            .selected_token()
            .ok_or(TokenSelectionError::ChainSelectedNothing)
    }
}
