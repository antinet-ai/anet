//! Chooses each token of an answer from the sampling chain and, when the
//! request has one, its grammar (specs/0063, GRD-1 to GRD-6 and GRD-11 to
//! GRD-13).

use std::collections::VecDeque;
use std::rc::Rc;

use anet_lm::context::LmContext;
use anet_lm::model::{AddBos, LmModel};
use anet_lm::sampling::LmSampler;
use anet_lm::token::data_array::LmTokenDataArray;
use anet_lm::token::LmToken;

use crate::calls_in_thinking::{CallStartWatch, CallsInThinking};
use crate::errors::{GenerationFailure, TokenSelectionError, ToolCallError};
use crate::grammar_engine::TokenConstraint;
use crate::marked_thinking::{FormStep, MarkedPlace, MarkedStep, MarkedThinking};
use crate::owed_text::TextOwedAfterThinking;
use crate::refused_calls::{RefusedCalls, Verdict};
use crate::tokenizer::is_control_token;

#[path = "draft_limits.rs"]
mod draft_limits;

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
    open: LmToken,
    close: LmToken,
}

impl ThinkingMarkers {
    /// The markers of `model`, or `None` when its vocabulary does not hold
    /// each of them as one token.
    pub(crate) fn of(model: &LmModel) -> Result<Option<Self>, TokenSelectionError> {
        let open = single_token(model, THINKING_OPEN_TEXT)?;
        let close = single_token(model, THINKING_CLOSE_TEXT)?;
        Ok(open.zip(close).map(|(open, close)| Self { open, close }))
    }

    #[cfg(test)]
    pub(crate) fn from_tokens(open: LmToken, close: LmToken) -> Self {
        Self { open, close }
    }

    pub(crate) fn open(&self) -> LmToken {
        self.open
    }

    pub(crate) fn close(&self) -> LmToken {
        self.close
    }
}

fn single_token(model: &LmModel, text: &str) -> Result<Option<LmToken>, TokenSelectionError> {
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
    /// A block the prompt opened is open whatever the request switched off,
    /// since some templates ignore the switch (specs/0136, TBG-14).
    pub(crate) fn for_prompt(
        model: &LmModel,
        markers: Option<ThinkingMarkers>,
        thinking_disabled: bool,
        prompt_tail: &[LmToken],
    ) -> Self {
        let Some(markers) = markers else {
            return Self::Closed;
        };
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
        if thinking_disabled {
            return Self::Closed;
        }
        Self::MayOpen(markers)
    }

    /// The markers of a thinking block the prompt itself closed.
    pub(crate) fn block_closed_by_prompt(
        model: &LmModel,
        markers: Option<ThinkingMarkers>,
        prompt_tail: &[LmToken],
    ) -> Option<ThinkingMarkers> {
        let gate = Self::for_prompt(model, markers, false, prompt_tail);
        markers.filter(|_| gate == Self::Closed)
    }
}

fn is_white_space(model: &LmModel, token: LmToken) -> Result<bool, TokenSelectionError> {
    if model.is_eog_token(token) {
        return Ok(false);
    }
    let text = model
        .token_to_piece_bytes(token, 64, true, None)
        .map_err(|_| TokenSelectionError::ToolCalls(ToolCallError::Tokens))?;
    Ok(text.iter().all(u8::is_ascii_whitespace))
}

/// Which part of an answer its grammar speaks of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GrammarScope {
    /// The answer after the thinking block, which the answer must reach
    /// (specs/0063, GRD-13).
    WholeAnswer,
    /// The tool calls the answer may hold after the thinking block; an
    /// answer without one is complete (specs/0170, TCL-3).
    CallsAfterThinking,
    /// The whole turn, its thinking block included, up to the tool call it
    /// must end in (specs/0170, TCL-3).
    TurnWithCalls,
}

/// How many tokens an answer may spend inside its thinking block, and how
/// many it has spent; the markers themselves are not counted (specs/0136,
/// TBG-1 and TBG-2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ThinkingBudget {
    limit: u32,
    spent: u32,
    /// Whether the request asked for it. A bound the engine set by itself
    /// changes nothing in an answer that stays within it (specs/0184,
    /// RTA-4).
    asked_for: bool,
}

impl ThinkingBudget {
    pub(crate) fn new(limit: u32) -> Self {
        Self {
            limit,
            spent: 0,
            asked_for: true,
        }
    }

    /// The bound that keeps room for the answer of a request that asked for
    /// no budget (specs/0184, RTA-1).
    pub(crate) fn keeping_room_to_answer(limit: u32) -> Self {
        Self {
            asked_for: false,
            ..Self::new(limit)
        }
    }

    /// Whether the block that is now over was the answer's last.
    fn allows_no_other_block(&self) -> bool {
        self.asked_for || self.is_spent()
    }

    fn is_spent(&self) -> bool {
        self.spent >= self.limit
    }

    fn tokens_left(&self) -> u32 {
        self.limit.saturating_sub(self.spent)
    }

    fn count_thinking_token(&mut self) {
        self.spent = self.spent.saturating_add(1);
    }
}

/// The thinking state of an answer without a grammar, kept only where its
/// thinking has a limit, so an answer without one is chosen exactly as
/// before (specs/0136, TBG-3).
pub(crate) struct BudgetedThinking {
    gate: ThinkingGate,
    budget: ThinkingBudget,
    /// The markers of a thinking block that is over or was never opened:
    /// a second block would think outside the budget, so its open marker
    /// is never chosen again (specs/0140, TBR-1).
    block_over: Option<ThinkingMarkers>,
}

impl BudgetedThinking {
    pub(crate) fn new(gate: ThinkingGate, budget: ThinkingBudget) -> Self {
        Self {
            gate,
            budget,
            block_over: None,
        }
    }
}

/// A chosen token, and whether it belongs to a thinking block the grammar
/// was held back for, which is kept out of the answer's content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SelectedToken {
    pub(crate) token: LmToken,
    pub(crate) withheld: bool,
    /// Whether the engine wrote it to close the message a refused call began
    /// in and to open the final one, so the caller is shown nothing of it
    /// (specs/0170, TCL-18).
    pub(crate) closes_a_refused_call: bool,
    /// Where it completes the start of a call inside a thinking block, which
    /// ends there: how many tokens before it belong to that start
    /// (specs/0190, THK-7).
    pub(crate) starts_a_call_in_thinking: Option<u32>,
}

impl SelectedToken {
    pub(crate) fn plain(token: LmToken) -> Self {
        Self {
            token,
            withheld: false,
            closes_a_refused_call: false,
            starts_a_call_in_thinking: None,
        }
    }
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
    Unconstrained(Box<UnconstrainedSelector>),
    Constrained(Box<ConstrainedSelector>),
}

impl TokenSelector {
    pub(crate) fn unconstrained(chain: LmSampler, thinking: Option<BudgetedThinking>) -> Self {
        Self::Unconstrained(Box::new(UnconstrainedSelector {
            chain,
            counts: SelectionCounts::default(),
            thinking,
            refused_calls: None,
            owed_text: None,
            marked: None,
            candidates: LmTokenDataArray::new(Vec::new(), false),
        }))
    }

    /// Adds the rule against calls to an answer without a grammar; one with
    /// a grammar holds what its grammar says.
    pub(crate) fn refusing_calls(mut self, rule: Option<RefusedCalls>) -> Self {
        if let Self::Unconstrained(selector) = &mut self {
            selector.refused_calls = rule;
        }
        self
    }

    /// Takes a block the prompt closed for one the answer closed, so a
    /// budget bars another (specs/0136, TBG-15).
    pub(crate) fn after_block_closed_by_prompt(mut self, block: Option<ThinkingMarkers>) -> Self {
        if let Some(markers) = block {
            match &mut self {
                Self::Unconstrained(selector) => {
                    if let Some(thinking) = &mut selector.thinking {
                        thinking.close_block(markers);
                    }
                }
                Self::Constrained(selector) => selector.close_block(markers),
            }
        }
        self
    }

    #[cfg(test)]
    pub(crate) fn sampling_chain_mut(&mut self) -> &mut LmSampler {
        match self {
            Self::Unconstrained(selector) => &mut selector.chain,
            Self::Constrained(selector) => &mut selector.chain,
        }
    }

    /// How many calls the answer tried to make where it may make none
    /// (specs/0170, TCL-22).
    pub(crate) fn refused_calls(&self) -> u32 {
        match self {
            Self::Unconstrained(selector) => selector
                .refused_calls
                .as_ref()
                .map_or(0, RefusedCalls::refused),
            Self::Constrained(_) => 0,
        }
    }

    pub(crate) fn constrained(
        chain: LmSampler,
        grammar: Box<dyn TokenConstraint>,
        scope: GrammarScope,
        order: GrammarOrder,
        gate: ThinkingGate,
        budget: Option<ThinkingBudget>,
    ) -> Self {
        Self::Constrained(Box::new(ConstrainedSelector {
            chain,
            grammar,
            scope,
            settled: VecDeque::new(),
            call_started: false,
            space_written: false,
            order,
            gate,
            budget,
            banned_token: None,
            owed_text: None,
            calls_in_thinking: CallsInThinking::AreThoughts,
            call_start: None,
            marked: None,
            candidates: LmTokenDataArray::new(Vec::new(), false),
            counts: SelectionCounts::default(),
        }))
    }

    /// Says what the start of a call means inside the answer's thinking block
    /// (specs/0190, THK-7 and THK-26).
    pub(crate) fn with_calls_in_thinking(mut self, calls: CallsInThinking) -> Self {
        if let Self::Constrained(selector) = &mut self {
            selector.call_start = match &calls {
                CallsInThinking::EndIt(words) => Some(CallStartWatch::new(Rc::clone(words))),
                CallsInThinking::AreThoughts | CallsInThinking::AreBarred => None,
            };
            selector.calls_in_thinking = calls;
        }
        self
    }

    /// Follows thinking between marks of the model's own or in channel
    /// messages (specs/0190, parts B to D), whose limit then takes the place
    /// of the budget of a `<think>` block.
    pub(crate) fn following_marks(mut self, marked: Option<MarkedThinking>) -> Self {
        if marked.is_some() {
            match &mut self {
                Self::Unconstrained(selector) => {
                    selector.thinking = None;
                    selector.marked = marked;
                }
                Self::Constrained(selector) => {
                    selector.budget = None;
                    selector.marked = marked;
                }
            }
        }
        self
    }

    /// Lets a test decide what the model prefers for the next token.
    #[cfg(test)]
    pub(crate) fn replace_chain(&mut self, chain: LmSampler) {
        match self {
            Self::Unconstrained(selector) => selector.chain = chain,
            Self::Constrained(selector) => selector.chain = chain,
        }
    }

    #[cfg(test)]
    pub(crate) fn counts(&self) -> SelectionCounts {
        match self {
            Self::Unconstrained(selector) => selector.counts,
            Self::Constrained(selector) => selector.counts,
        }
    }

    /// Chooses the next token from the logits of the last decoded position
    /// and advances the chain and the grammar by it.
    pub(crate) fn select(
        &mut self,
        ctx: &LmContext,
        logits_at: LogitsAt,
    ) -> Result<SelectedToken, TokenSelectionError> {
        match self {
            Self::Unconstrained(selector) => selector.select(ctx, logits_at),
            Self::Constrained(selector) => selector.select(ctx, logits_at),
        }
    }
}

impl BudgetedThinking {
    /// The close marker, where a spent budget gives it whatever the model
    /// prefers.
    fn required_token(&self) -> Option<LmToken> {
        match self.gate {
            ThinkingGate::Open(markers) if self.budget.is_spent() => Some(markers.close),
            _ => None,
        }
    }

    /// The markers of the block the answer is in.
    fn open_block(&self) -> Option<ThinkingMarkers> {
        match self.gate {
            ThinkingGate::Open(markers) => Some(markers),
            ThinkingGate::MayOpen(_) | ThinkingGate::Closed => None,
        }
    }

    /// The open marker, once the block is over.
    fn banned_token(&self) -> Option<LmToken> {
        self.block_over.map(|markers| markers.open)
    }

    fn note(&mut self, token: LmToken) {
        match self.gate {
            ThinkingGate::Open(markers) if token == markers.close => self.close_block(markers),
            ThinkingGate::Open(_) => self.budget.count_thinking_token(),
            ThinkingGate::MayOpen(markers) if token == markers.open => {
                self.gate = ThinkingGate::Open(markers);
            }
            ThinkingGate::MayOpen(markers) => self.close_block(markers),
            ThinkingGate::Closed => {}
        }
    }

    fn close_block(&mut self, markers: ThinkingMarkers) {
        self.gate = ThinkingGate::Closed;
        if self.budget.allows_no_other_block() {
            self.block_over = Some(markers);
        }
    }
}

/// The token the engine writes next to end thinking that nothing but its limit
/// binds, `None` where the model chooses.
fn token_by_the_marks(marked: &mut MarkedThinking) -> Option<LmToken> {
    if marked.limit_is_reached() {
        let [whole, _] = marked.ways_to_end();
        marked.end_with(whole);
    }
    marked.next_settled_token()
}

fn refill(candidates: &mut LmTokenDataArray, ctx: &LmContext, logits_at: LogitsAt) {
    candidates.data.clear();
    match logits_at {
        LogitsAt::Row(row) => candidates.data.extend(ctx.candidates_ith(row)),
    }
    candidates.selected = None;
    candidates.sorted = false;
}

fn rule_out(candidates: &mut LmTokenDataArray, banned: LmToken) {
    for candidate in &mut candidates.data {
        if candidate.id() == banned {
            candidate.set_logit(f32::NEG_INFINITY);
        }
    }
}

/// The chain's choice over the full logits, without advancing the chain.
fn chain_choice(
    chain: &LmSampler,
    candidates: &mut LmTokenDataArray,
    ctx: &LmContext,
    logits_at: LogitsAt,
) -> Result<LmToken, TokenSelectionError> {
    refill(candidates, ctx, logits_at);
    chain.apply(candidates);
    candidates
        .selected_token()
        .ok_or(TokenSelectionError::ChainSelectedNothing)
}

/// As [`chain_choice`], with `banned` taken out of the vocabulary.
fn choice_without(
    chain: &LmSampler,
    candidates: &mut LmTokenDataArray,
    ctx: &LmContext,
    logits_at: LogitsAt,
    banned: LmToken,
) -> Result<LmToken, TokenSelectionError> {
    refill(candidates, ctx, logits_at);
    rule_out(candidates, banned);
    chain.apply(candidates);
    candidates
        .selected_token()
        .ok_or(TokenSelectionError::ChainSelectedNothing)
}

/// As [`chain_choice`], among the tokens that are `allowed`. The others are
/// left out rather than given no chance, because typical sampling cannot
/// compute with a chance of nothing.
fn choice_among(
    chain: &LmSampler,
    candidates: &mut LmTokenDataArray,
    ctx: &LmContext,
    logits_at: LogitsAt,
    allowed: impl Fn(LmToken) -> bool,
) -> Result<LmToken, TokenSelectionError> {
    refill(candidates, ctx, logits_at);
    apply_to_allowed(chain, candidates, allowed)
}

fn apply_to_allowed(
    chain: &LmSampler,
    candidates: &mut LmTokenDataArray,
    allowed: impl Fn(LmToken) -> bool,
) -> Result<LmToken, TokenSelectionError> {
    candidates.data.retain(|candidate| allowed(candidate.id()));
    if candidates.data.is_empty() {
        return Err(TokenSelectionError::ChainSelectedNothing);
    }
    chain.apply(candidates);
    candidates
        .selected_token()
        .ok_or(TokenSelectionError::ChainSelectedNothing)
}

/// Chooses the tokens of an answer without a grammar. The thinking text
/// stays in the answer's content whether or not it has a budget.
pub(crate) struct UnconstrainedSelector {
    chain: LmSampler,
    counts: SelectionCounts,
    thinking: Option<BudgetedThinking>,
    refused_calls: Option<RefusedCalls>,
    /// Set once the block is closed, until the answer has text (specs/0186,
    /// TQA-18).
    owed_text: Option<TextOwedAfterThinking>,
    /// Follows thinking that is no `<think>` block.
    marked: Option<MarkedThinking>,
    candidates: LmTokenDataArray,
}

impl UnconstrainedSelector {
    fn select(
        &mut self,
        ctx: &LmContext,
        logits_at: LogitsAt,
    ) -> Result<SelectedToken, TokenSelectionError> {
        let closing_token = self
            .refused_calls
            .as_mut()
            .and_then(RefusedCalls::next_closing_token);
        if let Some(token) = closing_token {
            self.chain.accept(token);
            return Ok(self.keep(ctx.model, token, true));
        }
        if let Some(token) = self.marked.as_mut().and_then(token_by_the_marks) {
            self.chain.accept(token);
            self.follow(ctx.model, token);
            return Ok(self.keep(ctx.model, token, false));
        }
        let (required, banned, open_block) = match &self.thinking {
            Some(thinking) => (
                thinking.required_token(),
                thinking.banned_token(),
                thinking.open_block(),
            ),
            None => (None, None, None),
        };
        if let Some(token) = required {
            self.chain.accept(token);
            self.follow(ctx.model, token);
            return Ok(self.keep(ctx.model, token, false));
        }
        let no_rule_applies = self.refused_calls.is_none()
            && self.marked.is_none()
            && banned.is_none()
            && open_block.is_none()
            && self.owed_text.is_none();
        if no_rule_applies {
            let token = self.chain.sample(ctx, logits_at.sampler_index());
            return Ok(self.keep(ctx.model, token, false));
        }
        self.select_by_the_rules(ctx, logits_at, banned, open_block)
    }

    /// The chain's choice, unless it starts a call the answer may not hold
    /// or would leave the answer empty after its thinking. The choice is made
    /// before the rules are asked, so an answer that does neither is chosen
    /// as without them (specs/0170, TCL-20; specs/0186, TQA-18).
    fn select_by_the_rules(
        &mut self,
        ctx: &LmContext,
        logits_at: LogitsAt,
        banned: Option<LmToken>,
        open_block: Option<ThinkingMarkers>,
    ) -> Result<SelectedToken, TokenSelectionError> {
        let (chain, candidates) = (&self.chain, &mut self.candidates);
        let mut token = match banned {
            Some(banned) => choice_without(chain, candidates, ctx, logits_at, banned)?,
            None => chain_choice(chain, candidates, ctx, logits_at)?,
        };
        let mut closes_a_refused_call = false;
        let owed_text = self.owed_text;
        let marked = self.marked.as_ref();
        let gives_what_is_owed = |token| {
            owed_text.is_none_or(|owed_text| owed_text.allows(ctx.model, token))
                && marked.is_none_or(|marked| marked.allows(ctx.model, token))
        };
        loop {
            let verdict = match &mut self.refused_calls {
                Some(rule) => rule.judge(ctx.model, token),
                None => Verdict::Stands,
            };
            match verdict {
                Verdict::Stands if gives_what_is_owed(token) => break,
                Verdict::Stands | Verdict::ChooseAgain => {
                    let refused_calls = self.refused_calls.as_ref();
                    token = choice_among(chain, candidates, ctx, logits_at, |token| {
                        Some(token) != banned
                            && gives_what_is_owed(token)
                            && refused_calls.is_none_or(|rule| rule.allows(ctx.model, token))
                    })?;
                }
                Verdict::Replaced(replacement) => {
                    token = replacement;
                    break;
                }
                Verdict::MessageClosed(first) => {
                    token = first;
                    closes_a_refused_call = true;
                    break;
                }
            }
        }
        if let Some(markers) = open_block.filter(|_| ctx.model.is_eog_token(token)) {
            token = markers.close;
        }
        if let Some(marked) = &mut self.marked {
            if ctx.model.is_eog_token(token) && marked.reach_the_limit() {
                token = token_by_the_marks(marked).unwrap_or(token);
            }
        }
        self.owed_text = owed_text.and_then(|owed_text| owed_text.after(ctx.model, token));
        self.chain.accept(token);
        if !closes_a_refused_call {
            self.follow(ctx.model, token);
        }
        Ok(self.keep(ctx.model, token, closes_a_refused_call))
    }

    fn follow(&mut self, model: &LmModel, token: LmToken) {
        if let Some(rule) = &mut self.refused_calls {
            rule.note(model, token);
        }
    }

    fn keep(
        &mut self,
        model: &LmModel,
        token: LmToken,
        closes_a_refused_call: bool,
    ) -> SelectedToken {
        if let Some(marked) = &mut self.marked {
            marked.note(model, token);
        }
        if let Some(thinking) = &mut self.thinking {
            let closed_block = thinking
                .open_block()
                .filter(|markers| token == markers.close);
            if let Some(markers) = closed_block {
                self.owed_text = Some(TextOwedAfterThinking::new(markers));
            }
            thinking.note(token);
        }
        self.counts.kept_tokens += 1;
        SelectedToken {
            closes_a_refused_call,
            ..SelectedToken::plain(token)
        }
    }
}

pub(crate) struct ConstrainedSelector {
    chain: LmSampler,
    grammar: Box<dyn TokenConstraint>,
    scope: GrammarScope,
    /// Tokens the answer goes on with whatever the model prefers.
    settled: VecDeque<LmToken>,
    call_started: bool,
    space_written: bool,
    order: GrammarOrder,
    gate: ThinkingGate,
    budget: Option<ThinkingBudget>,
    /// The open marker, once the block is over in an answer whose grammar
    /// would let it open another (specs/0184, RTA-7; specs/0136, TBG-15).
    banned_token: Option<LmToken>,
    /// As in [`UnconstrainedSelector`]. A turn that must hold a call owes
    /// more than text and does not need it.
    owed_text: Option<TextOwedAfterThinking>,
    calls_in_thinking: CallsInThinking,
    /// Looks for the start of a call while the thinking block is open.
    call_start: Option<CallStartWatch>,
    /// Follows thinking that is no `<think>` block.
    marked: Option<MarkedThinking>,
    candidates: LmTokenDataArray,
    counts: SelectionCounts,
}

impl ConstrainedSelector {
    fn select(
        &mut self,
        ctx: &LmContext,
        logits_at: LogitsAt,
    ) -> Result<SelectedToken, TokenSelectionError> {
        if self.scope == GrammarScope::TurnWithCalls {
            return self.select_in_turn(ctx, logits_at);
        }
        if self.scope == GrammarScope::WholeAnswer && self.marked.is_some() {
            return self.select_held_to_a_form(ctx, logits_at);
        }
        if let Some(token) = self.token_by_the_marks()? {
            return self.keep_under_grammar(ctx.model, token);
        }
        let withheld = self.scope == GrammarScope::WholeAnswer;
        match self.gate {
            ThinkingGate::Open(markers) => {
                let budget_spent = self.budget.is_some_and(|budget| budget.is_spent());
                let mut token = if budget_spent {
                    markers.close
                } else {
                    self.choice_in_thinking(ctx, logits_at)?
                };
                let owes_text_after_its_block = self.budget.is_some();
                if owes_text_after_its_block && !withheld && ctx.model.is_eog_token(token) {
                    token = markers.close;
                }
                self.chain.accept(token);
                if let Some(earlier_tokens) = self.call_started_with(ctx.model, token)? {
                    self.close_block(markers);
                    self.counts.kept_tokens += 1;
                    return Ok(SelectedToken {
                        starts_a_call_in_thinking: Some(earlier_tokens),
                        ..SelectedToken::plain(token)
                    });
                }
                if token == markers.close {
                    self.close_block(markers);
                    self.owed_text =
                        owes_text_after_its_block.then(|| TextOwedAfterThinking::new(markers));
                } else if let Some(budget) = self.budget.as_mut() {
                    budget.count_thinking_token();
                }
                self.counts.kept_tokens += 1;
                Ok(SelectedToken {
                    withheld,
                    ..SelectedToken::plain(token)
                })
            }
            ThinkingGate::MayOpen(markers) => {
                let chain_choice = self.chain_choice(ctx, logits_at)?;
                if chain_choice == markers.open {
                    self.chain.accept(chain_choice);
                    self.gate = ThinkingGate::Open(markers);
                    self.counts.kept_tokens += 1;
                    return Ok(SelectedToken {
                        withheld,
                        ..SelectedToken::plain(chain_choice)
                    });
                }
                self.close_block(markers);
                self.select_under_grammar(ctx, logits_at, Some(chain_choice))
            }
            ThinkingGate::Closed => self.select_under_grammar(ctx, logits_at, None),
        }
    }

    fn close_block(&mut self, markers: ThinkingMarkers) {
        self.gate = ThinkingGate::Closed;
        let was_the_last = self
            .budget
            .is_some_and(|budget| budget.allows_no_other_block());
        if was_the_last && self.scope == GrammarScope::CallsAfterThinking {
            self.banned_token = Some(markers.open);
        }
    }

    /// The chain's choice inside the thinking block, or another where that
    /// would start a call the answer may not hold.
    fn choice_in_thinking(
        &mut self,
        ctx: &LmContext,
        logits_at: LogitsAt,
    ) -> Result<LmToken, TokenSelectionError> {
        let choice = self.chain_choice(ctx, logits_at)?;
        let is_barred = matches!(self.calls_in_thinking, CallsInThinking::AreBarred)
            && !self.grammar.accepts(choice)?;
        if is_barred {
            self.masked_choice(ctx, logits_at)
        } else {
            Ok(choice)
        }
    }

    /// Where `token` completes the start of a call inside the thinking block:
    /// gives the grammar, which has read nothing of the block, the tokens of
    /// that start, and returns how many came before `token`. A start the
    /// grammar does not take is thinking like the rest.
    fn call_started_with(
        &mut self,
        model: &LmModel,
        token: LmToken,
    ) -> Result<Option<u32>, TokenSelectionError> {
        let Some(tokens) = self
            .call_start
            .as_mut()
            .and_then(|watch| watch.note(model, token))
        else {
            return Ok(None);
        };
        if !self.grammar.takes_all(&tokens)? {
            return Ok(None);
        }
        self.counts.grammar_advances += tokens.len() as u64;
        Ok(Some(tokens.len() as u32 - 1))
    }

    /// The next token of a turn the grammar covers from its first token: the
    /// thinking block is under the grammar like the rest, and its budget
    /// closes it as it does without a grammar.
    fn select_in_turn(
        &mut self,
        ctx: &LmContext,
        logits_at: LogitsAt,
    ) -> Result<SelectedToken, TokenSelectionError> {
        if let Some(token) = self.settled.pop_front() {
            return self.keep_under_grammar(ctx.model, token);
        }
        if let Some(token) = self.token_by_the_marks()? {
            return self.keep_under_grammar(ctx.model, token);
        }
        if let Some(place) = self.marked.as_ref().map(MarkedThinking::place) {
            return self.select_beside_marked_thinking(ctx, logits_at, place);
        }
        match self.gate {
            ThinkingGate::Open(markers) if self.budget.is_some_and(|budget| budget.is_spent()) => {
                self.gate = ThinkingGate::Closed;
                self.keep_under_grammar(ctx.model, markers.close)
            }
            ThinkingGate::Open(markers) => {
                let selected = self.select_under_grammar(ctx, logits_at, None)?;
                if selected.token == markers.close {
                    self.gate = ThinkingGate::Closed;
                    return Ok(selected);
                }
                let started_with = self
                    .call_start
                    .as_mut()
                    .and_then(|watch| watch.note(ctx.model, selected.token));
                if let Some(tokens) = started_with {
                    self.gate = ThinkingGate::Closed;
                    self.call_started = true;
                    return Ok(SelectedToken {
                        starts_a_call_in_thinking: Some(tokens.len() as u32 - 1),
                        ..selected
                    });
                }
                if let Some(budget) = self.budget.as_mut() {
                    budget.count_thinking_token();
                }
                Ok(selected)
            }
            ThinkingGate::MayOpen(markers) => {
                let choice = self.chain_choice(ctx, logits_at)?;
                if choice == markers.open && self.grammar.accepts(choice)? {
                    self.gate = ThinkingGate::Open(markers);
                    return self.select_under_grammar(ctx, logits_at, Some(choice));
                }
                self.gate = ThinkingGate::Closed;
                self.select_owed_call(ctx, logits_at, Some(choice))
            }
            ThinkingGate::Closed => self.select_owed_call(ctx, logits_at, None),
        }
    }

    /// As [`Self::select_in_turn`], for a model that thinks between marks of
    /// its own or in channel messages.
    fn select_beside_marked_thinking(
        &mut self,
        ctx: &LmContext,
        logits_at: LogitsAt,
        place: MarkedPlace,
    ) -> Result<SelectedToken, TokenSelectionError> {
        match place {
            MarkedPlace::AfterThinking | MarkedPlace::PastAllThinking => {
                self.select_owed_call(ctx, logits_at, None)
            }
            MarkedPlace::BeforeThinking => {
                let choice = self.chain_choice(ctx, logits_at)?;
                let may_open = self
                    .marked
                    .as_ref()
                    .is_some_and(|marked| marked.may_open_with(ctx.model, choice));
                if may_open && self.grammar.accepts(choice)? {
                    self.keep_under_grammar(ctx.model, choice)
                } else {
                    self.select_owed_call(ctx, logits_at, Some(choice))
                }
            }
            MarkedPlace::Thinking => self.select_under_grammar(ctx, logits_at, None),
        }
    }

    /// The next token of an answer whose form begins after its thinking, which
    /// stands between marks of the model's own or in channel messages. The
    /// grammar moves through the tokens of the form and no other (specs/0190,
    /// THK-14 to THK-18).
    fn select_held_to_a_form(
        &mut self,
        ctx: &LmContext,
        logits_at: LogitsAt,
    ) -> Result<SelectedToken, TokenSelectionError> {
        let (chain, candidates) = (&self.chain, &mut self.candidates);
        let Some(marked) = &mut self.marked else {
            return self.select_under_grammar(ctx, logits_at, None);
        };
        if let Some(token) = token_by_the_marks(marked) {
            return Ok(self.keep_outside_the_form(ctx.model, token));
        }
        let token = match marked.form_step() {
            Some(FormStep::ChooseBetween { thinks, answers }) => {
                let is_either = |token| token == thinks || token == answers;
                let choice = choice_among(chain, candidates, ctx, logits_at, is_either)?;
                marked.open_with(choice);
                marked.next_settled_token().unwrap_or(choice)
            }
            Some(FormStep::ThinksWith(opening)) => {
                let choice = chain_choice(chain, candidates, ctx, logits_at)?;
                marked.open_with(choice);
                if choice != opening {
                    return self.select_under_grammar(ctx, logits_at, Some(choice));
                }
                marked.next_settled_token().unwrap_or(choice)
            }
            Some(FormStep::Thinks) => {
                let choice = chain_choice(chain, candidates, ctx, logits_at)?;
                let ends_here =
                    marked.has_no_place_in_thinking(ctx.model, choice) && marked.reach_the_limit();
                if ends_here {
                    token_by_the_marks(marked).unwrap_or(choice)
                } else {
                    choice
                }
            }
            Some(FormStep::FormApplies) | None => {
                return self.select_under_grammar(ctx, logits_at, None);
            }
        };
        Ok(self.keep_outside_the_form(ctx.model, token))
    }

    fn keep_outside_the_form(&mut self, model: &LmModel, token: LmToken) -> SelectedToken {
        self.chain.accept(token);
        self.counts.kept_tokens += 1;
        if let Some(marked) = &mut self.marked {
            marked.note(model, token);
        }
        SelectedToken::plain(token)
    }

    /// The token the engine writes next to end the thinking, `None` where the
    /// model chooses.
    fn token_by_the_marks(&mut self) -> Result<Option<LmToken>, TokenSelectionError> {
        let Some(marked) = &mut self.marked else {
            return Ok(None);
        };
        if marked.limit_is_reached() {
            for tokens in marked.ways_to_end() {
                if self.grammar.accepted_run(&tokens)? == tokens.len() {
                    marked.end_with(tokens);
                    break;
                }
            }
        }
        Ok(marked.next_settled_token())
    }

    fn chain_choice(
        &mut self,
        ctx: &LmContext,
        logits_at: LogitsAt,
    ) -> Result<LmToken, TokenSelectionError> {
        match self.banned_token {
            Some(banned) => {
                choice_without(&self.chain, &mut self.candidates, ctx, logits_at, banned)
            }
            None => chain_choice(&self.chain, &mut self.candidates, ctx, logits_at),
        }
    }

    fn select_under_grammar(
        &mut self,
        ctx: &LmContext,
        logits_at: LogitsAt,
        chain_choice_already_made: Option<LmToken>,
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
        let token = match self.owed_text {
            Some(owed_text) => self.choice_that_gives_text(ctx, logits_at, token, owed_text)?,
            None => token,
        };
        let token = self.choice_beside_the_marks(ctx, logits_at, token)?;
        self.keep_under_grammar(ctx.model, token)
    }

    /// `choice`, or another where it would end the answer inside its thinking,
    /// end it without text, or begin another thinking after the last. It
    /// stands where the grammar accepts nothing else.
    fn choice_beside_the_marks(
        &mut self,
        ctx: &LmContext,
        logits_at: LogitsAt,
        choice: LmToken,
    ) -> Result<LmToken, TokenSelectionError> {
        let Some(marked) = &mut self.marked else {
            return Ok(choice);
        };
        if ctx.model.is_eog_token(choice) && marked.reach_the_limit() {
            return Ok(self.token_by_the_marks()?.unwrap_or(choice));
        }
        if marked.allows(ctx.model, choice) {
            return Ok(choice);
        }
        refill(&mut self.candidates, ctx, logits_at);
        self.grammar.mask(&mut self.candidates)?;
        self.counts.full_vocabulary_masks += 1;
        self.candidates.data.retain(|candidate| {
            candidate.logit() != f32::NEG_INFINITY && marked.allows(ctx.model, candidate.id())
        });
        if self.candidates.data.is_empty() {
            return Ok(choice);
        }
        self.chain.apply(&mut self.candidates);
        self.candidates
            .selected_token()
            .ok_or(TokenSelectionError::ChainSelectedNothing)
    }

    /// `choice`, or another where the answer still owes text and `choice`
    /// would leave it empty. It stands where the grammar accepts nothing
    /// else.
    fn choice_that_gives_text(
        &mut self,
        ctx: &LmContext,
        logits_at: LogitsAt,
        choice: LmToken,
        owed_text: TextOwedAfterThinking,
    ) -> Result<LmToken, TokenSelectionError> {
        let call_start = self.grammar.required_start().first().copied();
        let banned = self.banned_token;
        let is_allowed = |token| {
            Some(token) != banned
                && (Some(token) == call_start || owed_text.allows(ctx.model, token))
        };
        let token = if is_allowed(choice) {
            choice
        } else {
            refill(&mut self.candidates, ctx, logits_at);
            self.grammar.mask(&mut self.candidates)?;
            self.counts.full_vocabulary_masks += 1;
            self.candidates.data.retain(|candidate| {
                candidate.logit() != f32::NEG_INFINITY && is_allowed(candidate.id())
            });
            if self.candidates.data.is_empty() {
                choice
            } else {
                self.chain.apply(&mut self.candidates);
                self.candidates
                    .selected_token()
                    .ok_or(TokenSelectionError::ChainSelectedNothing)?
            }
        };
        self.owed_text = if Some(token) == call_start {
            None
        } else {
            owed_text.after(ctx.model, token)
        };
        Ok(token)
    }

    /// The next token of a turn that must hold a tool call and whose thinking
    /// is over. The call is started here and not left to the model: a small
    /// model that would rather answer first invents what the tool was to
    /// tell it, and one that then ends its answer never calls at all
    /// (specs/0170, TCL-3). `choice` is the chain's, where it is known.
    fn select_owed_call(
        &mut self,
        ctx: &LmContext,
        logits_at: LogitsAt,
        choice: Option<LmToken>,
    ) -> Result<SelectedToken, TokenSelectionError> {
        let start = self.grammar.required_start().to_vec();
        let Some((first, rest)) = start.split_first().filter(|_| !self.call_started) else {
            return self.select_under_grammar(ctx, logits_at, choice);
        };
        let choice = match choice {
            Some(choice) => choice,
            None => self.chain_choice(ctx, logits_at)?,
        };
        if choice == *first {
            self.call_started = true;
            return self.select_under_grammar(ctx, logits_at, Some(choice));
        }
        // Many templates put a line break before a call.
        let is_space_before_the_call = !self.space_written && is_white_space(ctx.model, choice)?;
        if is_space_before_the_call || !self.grammar.accepts(*first)? {
            self.space_written = true;
            return self.select_under_grammar(ctx, logits_at, Some(choice));
        }
        self.call_started = true;
        self.settled.extend(rest);
        self.keep_under_grammar(ctx.model, *first)
    }

    fn keep_under_grammar(
        &mut self,
        model: &LmModel,
        token: LmToken,
    ) -> Result<SelectedToken, TokenSelectionError> {
        self.grammar.advance(token)?;
        self.counts.grammar_advances += 1;
        self.chain.accept(token);
        self.counts.kept_tokens += 1;
        if let Some(marked) = &mut self.marked {
            if self.call_started {
                marked.note_a_call();
            } else if marked.note(model, token) == MarkedStep::StartsACall {
                self.call_started = true;
            }
        }
        Ok(SelectedToken::plain(token))
    }

    /// The chain's choice among the tokens the grammar accepts.
    fn masked_choice(
        &mut self,
        ctx: &LmContext,
        logits_at: LogitsAt,
    ) -> Result<LmToken, TokenSelectionError> {
        refill(&mut self.candidates, ctx, logits_at);
        self.grammar.mask(&mut self.candidates)?;
        if let Some(banned) = self.banned_token {
            rule_out(&mut self.candidates, banned);
        }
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

#[cfg(test)]
#[path = "token_choice_tests.rs"]
mod choice_tests;
