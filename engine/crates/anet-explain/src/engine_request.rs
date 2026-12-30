//! One request while the engine thread serves it (specs/0063, SCH-3): its
//! prompt, the answer so far, its token selector and where its output goes.

use anet_engine::ConversationMark;
use anet_lm::model::LmModel;
use anet_lm::token::LmToken;

use crate::call_reader::{CallReader, NewlyRead};
use crate::chat::{generated_token_bytes, CompletionStart};
use crate::drafting_report::DraftedTokens;
use crate::errors::{EmitError, GenerationFailure, RequestError};
use crate::llm::WriteOutput;
use crate::mark::is_special;
use crate::prompt_tokens::{PositionKey, PromptPiece, PromptTokens};
use crate::reasoning_split::{ReasoningReader, TokenPlace};
use crate::stops_on_the_way::StopsOnTheWay;
use crate::token_selection::{SelectedToken, TokenSelector};
use crate::tokenizer::is_control_token;

/// What a position of a medium holds in a request's token history.
const NO_TOKEN: i32 = i32::MIN;

/// What closes an answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AnswerClose {
    /// The model ended it, or it reached its length.
    AtItsEnd,
    AtFullContext,
    /// Its caller has all it wants of it, so what the model was writing is
    /// cut and no fault of the answer (specs/0180, CAR-9).
    ByItsCaller,
}

/// A decode was planned for a request that holds no chosen token to decode,
/// a state no step leads to; the request fails rather than be planned
/// again for ever (specs/0144, LCF-27).
#[derive(Debug, thiserror::Error)]
#[error("A decode step was planned for a request that has no chosen token to decode")]
pub(crate) struct NoChosenTokenToDecode;

/// Whose stored prefixes a request may start from, and where else its
/// state is stored on the way.
pub(crate) struct CacheUse {
    pub(crate) owner: String,
    pub(crate) reads_from_cache: bool,
    pub(crate) shared_head_end: Option<u32>,
    /// Where its save point is taken (specs/0176, RDO-2).
    pub(crate) save_point_at: Option<u32>,
    /// Kept with the state it leaves (specs/0176, RDO-7).
    pub(crate) conversation: Option<ConversationMark>,
    /// The day the conversation was rendered with, where it is not the
    /// present one (specs/0176, RDO-10).
    pub(crate) earlier_day: Option<String>,
}

/// What tells the tokens of an answer apart.
pub(crate) struct AnswerReaders {
    pub(crate) reasoning: ReasoningReader,
    /// Where tools are in effect and the model has a format of its own for
    /// them (specs/0170, TCL-5).
    pub(crate) calls: Option<CallReader>,
}

pub(crate) struct ActiveRequest {
    /// The principal whose request this is; its cached prefixes are found
    /// by this principal alone (PCH-2).
    pub(crate) owner: String,
    /// False for a request that asked for a fresh context, which starts
    /// from no cached prefix (specs/0023, VEN-8).
    pub(crate) reads_from_cache: bool,
    /// Whether what the request reads may be kept for a later one.
    may_be_kept: bool,
    /// The prompt positions its sequence held when it first took one.
    cached_positions: Option<u32>,
    /// Where the sequence stops on the way through the prompt for a later
    /// request to start from.
    pub(crate) stops: StopsOnTheWay,
    /// Where the conversation before the user message ends, with the user
    /// turn's opening, where the model's stored states continue only at
    /// their end: a later request with the same system prompt and history
    /// starts there (specs/0077, EFM-11).
    pub(crate) shared_head_end: Option<u32>,
    pub(crate) save_point_at: Option<u32>,
    pub(crate) conversation: Option<ConversationMark>,
    pub(crate) earlier_day: Option<String>,
    /// Whether the prompt held the answer before it as the engine had
    /// computed it, judged when the request first took a sequence
    /// (specs/0176, RDO-4).
    last_answer_came_back: bool,
    prompt: PromptTokens,
    /// The answer's tokens already decoded into the sequence. A suspended
    /// request reads them again after its prompt.
    decoded_answer: Vec<i32>,
    /// Every position of the prompt and the decoded answer as a token,
    /// which drafts are looked up in (SPD-1). A position of a medium holds
    /// a value no token has, so nothing is drafted across it.
    history: Vec<i32>,
    /// How many more tokens the answer may have.
    pub(crate) answer_tokens_left: u32,
    pub(crate) token_selector: TokenSelector,
    /// The token chosen from the last logits and not decoded yet.
    pub(crate) chosen_token: Option<SelectedToken>,
    started_tx: Option<tokio::sync::oneshot::Sender<Result<CompletionStart, RequestError>>>,
    output_tx: tokio::sync::mpsc::UnboundedSender<WriteOutput>,
    text_decoder: encoding_rs::Decoder,
    /// The answer's text, without its reasoning.
    response: String,
    /// Tells each token of the answer apart as reasoning, answer or
    /// marker (specs/0139).
    reasoning: ReasoningReader,
    /// Reads the tool calls out of the answer, where tools are in effect
    /// and the model has a format of its own for them (specs/0170, TCL-5).
    calls: Option<CallReader>,
    /// The tokens of the answer's thinking, where `calls` read it.
    thinking_tokens: Option<u32>,
    /// The tokens the answer may have in all, and those it has so far.
    answer_token_limit: u32,
    answer_tokens: u32,
    /// Whether the model's drafter failed for this answer, which then goes
    /// on without it, after a suspension too (specs/0174, DRM-5).
    pub(crate) drafter_failed: bool,
    /// Whether the rules of the answer failed to judge a draft, so nothing
    /// more is drafted for it.
    pub(crate) drafts_cannot_be_judged: bool,
    pub(crate) drafts: DraftedTokens,
    /// Where the last token's text went, which is where bytes of a
    /// character it left unfinished go when the answer ends.
    last_token_place: Option<TokenPlace>,
}

impl ActiveRequest {
    pub(crate) fn new(
        cache_use: CacheUse,
        prompt: PromptTokens,
        answer_token_limit: u32,
        token_selector: TokenSelector,
        readers: AnswerReaders,
        started_tx: tokio::sync::oneshot::Sender<Result<CompletionStart, RequestError>>,
        output_tx: tokio::sync::mpsc::UnboundedSender<WriteOutput>,
    ) -> Self {
        let history = prompt
            .token_ids()
            .into_iter()
            .map(|token| token.unwrap_or(NO_TOKEN))
            .collect();
        let CacheUse {
            owner,
            reads_from_cache,
            shared_head_end,
            save_point_at,
            conversation,
            earlier_day,
        } = cache_use;
        Self {
            owner,
            reads_from_cache,
            may_be_kept: true,
            cached_positions: None,
            stops: StopsOnTheWay::default(),
            shared_head_end,
            save_point_at,
            conversation,
            earlier_day,
            last_answer_came_back: true,
            prompt,
            history,
            answer_tokens_left: answer_token_limit,
            decoded_answer: Vec::new(),
            token_selector,
            chosen_token: None,
            started_tx: Some(started_tx),
            output_tx,
            text_decoder: encoding_rs::UTF_8.new_decoder(),
            response: String::new(),
            reasoning: readers.reasoning,
            calls: readers.calls,
            thinking_tokens: None,
            answer_token_limit,
            answer_tokens: 0,
            drafter_failed: false,
            drafts_cannot_be_judged: false,
            drafts: DraftedTokens::default(),
            last_token_place: None,
        }
    }

    pub(crate) fn may_be_kept(&self) -> bool {
        self.may_be_kept
    }

    /// Lets nothing of the request be kept, now or when it ends, because
    /// its principal is gone (specs/0063, PCH-8; specs/0172, FIM-28).
    pub(crate) fn keep_nothing(&mut self) {
        self.may_be_kept = false;
        self.stops.clear();
        self.shared_head_end = None;
        self.save_point_at = None;
    }

    pub(crate) fn prompt_positions(&self) -> u32 {
        self.prompt.n_positions() as u32
    }

    /// The positions the request holds once everything is read: its prompt
    /// and the answer decoded so far.
    pub(crate) fn positions_to_read(&self) -> u32 {
        self.prompt_positions() + self.decoded_answer.len() as u32
    }

    /// The piece that starts at position `index` of the prompt followed by
    /// the decoded answer, at most `budget` tokens of it where it is text.
    /// `None` when `index` is past the end or inside a media chunk.
    pub(crate) fn piece_at(&self, index: u32, budget: u32) -> Option<PromptPiece> {
        let index = index as usize;
        let budget = budget.max(1) as usize;
        let Some(index_in_answer) = index.checked_sub(self.prompt.n_positions()) else {
            return self.prompt.piece_at(index, budget);
        };
        let unread = self.decoded_answer.get(index_in_answer..)?;
        let piece = &unread[..budget.min(unread.len())];
        (!piece.is_empty()).then(|| PromptPiece::Tokens(piece.to_vec()))
    }

    /// The keys of the first `positions` positions of the prompt followed
    /// by the decoded answer.
    pub(crate) fn position_keys(&self, positions: u32) -> Vec<PositionKey> {
        let mut keys = self.prompt.position_keys().to_vec();
        keys.extend(self.decoded_answer.iter().copied().map(PositionKey::Token));
        keys.truncate(positions as usize);
        keys
    }

    /// Whether the request has not taken a sequence yet.
    pub(crate) fn starts_for_the_first_time(&self) -> bool {
        self.cached_positions.is_none()
    }

    pub(crate) fn note_whether_the_last_answer_came_back(&mut self, came_back: bool) {
        self.last_answer_came_back = came_back;
    }

    pub(crate) fn last_answer_came_back(&self) -> bool {
        self.last_answer_came_back
    }

    /// Notes the cached prefix the request started from, the first time it
    /// takes a sequence.
    pub(crate) fn note_cached_positions(&mut self, positions: u32) {
        self.cached_positions.get_or_insert(positions);
    }

    /// Counts the token chosen and not decoded to what the request reads
    /// when it goes on. A state stored now then ends before the last
    /// position to read, so the request goes on from its end also where a
    /// state cannot be cut (specs/0176, RDO-12). Returns how many tokens
    /// that is.
    pub(crate) fn read_chosen_token_again(&mut self) -> u32 {
        match self.chosen_token.take() {
            Some(chosen) => {
                self.record_decoded(chosen.token.0);
                1
            }
            None => 0,
        }
    }

    /// The token chosen from the last logits, taken to be decoded.
    pub(crate) fn take_chosen_token(&mut self) -> Result<SelectedToken, NoChosenTokenToDecode> {
        self.chosen_token.take().ok_or(NoChosenTokenToDecode)
    }

    pub(crate) fn record_decoded(&mut self, token: i32) {
        self.decoded_answer.push(token);
        self.history.push(token);
        self.answer_tokens_left = self.answer_tokens_left.saturating_sub(1);
    }

    /// The tokens of the prompt and the answer so far, by position.
    pub(crate) fn tokens_so_far(&self) -> &[i32] {
        &self.history
    }

    /// At most `most_tokens` tokens that followed the longest earlier
    /// occurrence of the answer's last tokens in the request's own
    /// context (SPD-1).
    pub(crate) fn draft(&self, most_tokens: u32) -> Vec<i32> {
        anet_engine::propose_draft(&self.history, most_tokens as usize)
            .into_iter()
            .take_while(|token| *token != NO_TOKEN)
            .collect()
    }

    /// Tells the caller the prompt is read, once.
    pub(crate) fn report_started(&mut self) {
        let cached_tokens = self.cached_positions.unwrap_or(0);
        if let Some(started_tx) = self.started_tx.take() {
            // The caller may have stopped waiting.
            let _ = started_tx.send(Ok(CompletionStart {
                prompt_tokens: self.prompt_positions(),
                cached_tokens,
                reads_tool_calls: self.calls.as_ref().is_some_and(CallReader::reads_calls),
            }));
        }
    }

    /// Sends the text of a chosen token as reasoning or as answer text; a
    /// marker or header is sent without text, so every token still counts
    /// (GRD-12, specs/0139 RSN-2 and RSN-3). Returns whether the caller is
    /// still listening.
    pub(crate) fn emit(
        &mut self,
        model: &LmModel,
        selected: SelectedToken,
    ) -> Result<bool, EmitError> {
        let token_bytes = generated_token_bytes(model, selected.token)?;
        let capacity = self
            .text_decoder
            .max_utf8_buffer_length(token_bytes.len())
            .unwrap_or(32);
        let mut text = String::with_capacity(capacity);
        // The decoder keeps a partial code point for the next token.
        let (_result, _bytes_read, _had_errors) =
            self.text_decoder
                .decode_to_string(&token_bytes, &mut text, false);
        if let Some(earlier_tokens) = selected.starts_a_call_in_thinking {
            let block = self.reasoning.end_block_at_a_call(earlier_tokens);
            if let (Some(reader), Some(block)) = (&mut self.calls, block) {
                reader.begin_call_in_thinking(block, earlier_tokens);
            }
        }
        let kind = self.reasoning.kind_of(selected.token);
        let place = if selected.closes_a_refused_call {
            self.reasoning.read_closing_token(kind)
        } else {
            self.reasoning
                .read(kind, &text)
                .map_err(EmitError::Reasoning)?
        };
        self.last_token_place = Some(place);
        self.answer_tokens = self.answer_tokens.saturating_add(1);
        let NewlyRead {
            reasoning,
            text,
            calls,
        } = match &mut self.calls {
            Some(reader) => {
                let is_control = is_control_token(model, selected.token);
                let is_special = is_special(model, selected.token);
                let written = if is_control {
                    control_token_text(model, selected.token)?
                } else {
                    text.clone()
                };
                if is_special {
                    reader.note_special_token(&written, is_control);
                }
                let token = WrittenToken {
                    token: selected.token,
                    written: &written,
                    is_special,
                };
                read_with_calls(reader, place, token, text)?
            }
            None => NewlyRead {
                text: match place {
                    TokenPlace::Answer | TokenPlace::Reasoning => text,
                    TokenPlace::Hidden | TokenPlace::Call => String::new(),
                },
                ..NewlyRead::default()
            },
        };
        let mut caller_listens = true;
        if place == TokenPlace::Reasoning {
            caller_listens &= self.output_tx.send(WriteOutput::Reasoning(text)).is_ok();
        } else {
            self.response.push_str(&text);
            if reasoning.is_empty() {
                caller_listens &= self.output_tx.send(WriteOutput::Token(text)).is_ok();
            } else {
                caller_listens &= self
                    .output_tx
                    .send(WriteOutput::Reasoning(reasoning))
                    .is_ok();
                if !text.is_empty() {
                    caller_listens &= self.output_tx.send(WriteOutput::HeldText(text)).is_ok();
                }
            }
        }
        for call in calls {
            caller_listens &= self.output_tx.send(WriteOutput::ToolCall(call)).is_ok();
        }
        Ok(caller_listens)
    }

    /// The bytes of a character the answer's last token left unfinished,
    /// decoded as a replacement character into the place that token's text
    /// went (specs/0144, LCF-27).
    fn flush_unfinished_character(&mut self) -> Option<WriteOutput> {
        let text = flush_text_decoder(&mut self.text_decoder);
        if text.is_empty() {
            return None;
        }
        let place = self.last_token_place?;
        let text = match &mut self.calls {
            Some(reader) => {
                reader.push_written(&text, None);
                // It is read with the rest of the answer, just after this.
                if reader.reads_thinking() {
                    return None;
                }
                match place {
                    TokenPlace::Answer => reader.push_answer_text(&text, &text),
                    TokenPlace::Reasoning => reader.push_thinking(&text, &text, false),
                    TokenPlace::Hidden | TokenPlace::Call => text,
                }
            }
            None => text,
        };
        match place {
            TokenPlace::Answer => {
                self.response.push_str(&text);
                Some(WriteOutput::Token(text))
            }
            TokenPlace::Reasoning => Some(WriteOutput::Reasoning(text)),
            TokenPlace::Hidden | TokenPlace::Call => None,
        }
    }

    /// Sends what the end of the answer makes certain: the text that was
    /// held back and turned out to be no call, and the last calls
    /// (specs/0170, TCL-4 and TCL-5).
    fn send_rest_of_calls(&mut self, close: AnswerClose) -> Result<(), GenerationFailure> {
        let Some(reader) = self.calls.take() else {
            return Ok(());
        };
        let was_cut =
            close != AnswerClose::AtItsEnd || self.answer_tokens >= self.answer_token_limit;
        self.thinking_tokens = reader.thinking_tokens();
        let NewlyRead {
            reasoning,
            text,
            calls,
        } = reader.finish(was_cut)?;
        if !reasoning.is_empty() {
            // The caller may have stopped listening.
            let _ = self.output_tx.send(WriteOutput::HeldReasoning(reasoning));
        }
        if !text.is_empty() {
            self.response.push_str(&text);
            // The caller may have stopped listening.
            let _ = self.output_tx.send(WriteOutput::HeldText(text));
        }
        for call in calls {
            // The caller may have stopped listening.
            let _ = self.output_tx.send(WriteOutput::ToolCall(call));
        }
        Ok(())
    }

    pub(crate) fn finish(mut self, close: AnswerClose) {
        if let Some(flushed) = self.flush_unfinished_character() {
            // The caller may have stopped listening.
            let _ = self.output_tx.send(flushed);
        }
        if let Err(failure) = self.send_rest_of_calls(close) {
            self.fail(&failure);
            return;
        }
        // The caller may have stopped listening.
        let _ = self.output_tx.send(WriteOutput::ReasoningTokens(
            self.thinking_tokens
                .unwrap_or_else(|| self.reasoning.reasoning_tokens()),
        ));
        let output = if close == AnswerClose::AtFullContext {
            WriteOutput::DoneAtContextLimit(self.response)
        } else {
            WriteOutput::Done(self.response)
        };
        // The caller may have stopped listening.
        let _ = self.output_tx.send(output);
    }

    /// Ends the request without an answer. Before the prompt was read the
    /// error goes to the caller's start; after it, a typed failure with
    /// the cause goes down the stream (specs/0077, EFM-1).
    pub(crate) fn fail(mut self, error: &(dyn std::error::Error + 'static)) {
        if let Some(started_tx) = self.started_tx.take() {
            let _ = started_tx.send(Err(RequestError::from_error(error)));
            return;
        }
        let failure = GenerationFailure::found_in(error)
            .unwrap_or_else(|| GenerationFailure::Interrupted(error_with_sources(error)));
        // The caller may have stopped listening.
        let _ = self.output_tx.send(WriteOutput::Failed(failure));
    }
}

/// The text of a control token, which the format's reader needs to find the
/// calls by and which no other text of the answer holds.
fn control_token_text(model: &LmModel, token: LmToken) -> Result<String, EmitError> {
    let bytes = model.token_to_piece_bytes(token, 256, true, None)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// A token of the answer as the model wrote it.
#[derive(Clone, Copy)]
pub(crate) struct WrittenToken<'text> {
    pub(crate) token: LmToken,
    /// Its text, a control token's included.
    pub(crate) written: &'text str,
    /// Whether its vocabulary keeps it apart from ordinary text.
    pub(crate) is_special: bool,
}

/// Gives one token to the call reader and returns what became certain with
/// it. Reasoning goes out as it comes, unless it may lead to a call.
pub(crate) fn read_with_calls(
    reader: &mut CallReader,
    place: TokenPlace,
    token: WrittenToken<'_>,
    text: String,
) -> Result<NewlyRead, EmitError> {
    let WrittenToken {
        token,
        written,
        is_special,
    } = token;
    reader.push_written(written, Some(token));
    let certain_text = match place {
        TokenPlace::Reasoning => {
            return Ok(NewlyRead {
                text: reader.push_thinking(written, &text, is_special),
                ..NewlyRead::default()
            })
        }
        TokenPlace::Answer => reader.push_answer_text(written, &text),
        TokenPlace::Hidden => String::new(),
        TokenPlace::Call => {
            reader.note_call_message();
            String::new()
        }
    };
    let rest_of_thinking = reader.rest_of_thinking();
    let newly_read = reader.newly_read().map_err(EmitError::ToolCall)?;
    Ok(NewlyRead {
        reasoning: rest_of_thinking + &newly_read.reasoning,
        text: certain_text + &newly_read.text,
        ..newly_read
    })
}

/// Ends the decoder's input, so the bytes of an unfinished character come
/// out as a replacement character.
fn flush_text_decoder(decoder: &mut encoding_rs::Decoder) -> String {
    const FLUSH_ROOM_BYTES: usize = 16;
    let mut text = String::new();
    loop {
        text.reserve(FLUSH_ROOM_BYTES);
        let (result, _bytes_read, _had_errors) = decoder.decode_to_string(&[], &mut text, true);
        if result == encoding_rs::CoderResult::InputEmpty {
            return text;
        }
    }
}

/// The error's text followed by each source's text that it does not
/// already contain, so the cause a caller reads names the root failure.
fn error_with_sources(error: &(dyn std::error::Error + 'static)) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        let cause_text = cause.to_string();
        if !text.contains(&cause_text) {
            text.push_str(": ");
            text.push_str(&cause_text);
        }
        source = cause.source();
    }
    text
}

#[cfg(test)]
#[path = "engine_request_tests.rs"]
pub(crate) mod tests;
