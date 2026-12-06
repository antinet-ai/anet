//! One request while the engine thread serves it (specs/0063, SCH-3): its
//! prompt, the answer so far, its token selector and where its output goes.

use std::sync::Arc;

use llama_cpp_2::model::LlamaModel;

use crate::chat::{generated_token_bytes, CompletionStart};
use crate::errors::{EmitError, GenerationFailure, RequestError};
use crate::llm::WriteOutput;
use crate::reasoning_split::{ReasoningReader, TokenPlace};
use crate::token_selection::{SelectedToken, TokenSelector};
use crate::tokenizer::{MediaChunk, TokenizerChunk, TokenizerChunks};

/// What a position of a medium holds in a request's token history.
const NO_TOKEN: i32 = i32::MIN;

/// The next part of a request's prompt to read.
pub(crate) enum PromptPiece {
    Tokens(Vec<i32>),
    /// A media chunk, which is read whole.
    Media(Arc<MediaChunk>),
}

/// What one context position holds, for comparing a prompt with what is
/// cached (specs/0063, PCH-3): a token, or one position of a medium named
/// by the SHA-256 of its bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PositionKey {
    Token(i32),
    Media {
        sha256: Arc<str>,
        position_in_chunk: u32,
    },
}

/// Whose stored prefixes a request may start from, and where else its
/// state is stored on the way.
pub(crate) struct CacheUse {
    pub(crate) owner: String,
    pub(crate) reads_from_cache: bool,
    pub(crate) shared_head_end: Option<u32>,
}

pub(crate) struct ActiveRequest {
    /// The principal whose request this is; its cached prefixes are found
    /// by this principal alone (PCH-2).
    pub(crate) owner: String,
    /// False for a request that asked for a fresh context, which starts
    /// from no cached prefix (specs/0023, VEN-8).
    pub(crate) reads_from_cache: bool,
    /// The prompt positions its sequence held when it first took one.
    cached_positions: Option<u32>,
    /// The position at which the sequence's state is stored on the way
    /// through the prompt, where the model could not continue a stored
    /// prefix that parts from this prompt there (specs/0065, HPS-11).
    pub(crate) checkpoint_at: Option<u32>,
    /// Where the conversation before the user message ends, with the user
    /// turn's opening, where the model's stored states continue only at
    /// their end: a later request with the same system prompt and history
    /// starts there (specs/0077, EFM-11).
    pub(crate) shared_head_end: Option<u32>,
    /// The position at which the part of the sequence's state that
    /// cannot be cut is saved on the way through the prompt, for a model
    /// that keeps rewind points (specs/0129, RPR-2).
    pub(crate) rewind_point_at: Option<u32>,
    prompt: TokenizerChunks,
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
}

impl ActiveRequest {
    pub(crate) fn new(
        cache_use: CacheUse,
        prompt: TokenizerChunks,
        answer_token_limit: u32,
        token_selector: TokenSelector,
        reasoning: ReasoningReader,
        started_tx: tokio::sync::oneshot::Sender<Result<CompletionStart, RequestError>>,
        output_tx: tokio::sync::mpsc::UnboundedSender<WriteOutput>,
    ) -> Self {
        let mut history = Vec::with_capacity(prompt.n_tokens());
        for chunk in prompt.iter() {
            match chunk {
                TokenizerChunk::Text(tokens, _) => {
                    history.extend(tokens.iter().map(|token| token.0));
                }
                TokenizerChunk::Media(media, _) => {
                    history.extend(std::iter::repeat_n(NO_TOKEN, media.n_positions()));
                }
            }
        }
        let CacheUse {
            owner,
            reads_from_cache,
            shared_head_end,
        } = cache_use;
        Self {
            owner,
            reads_from_cache,
            cached_positions: None,
            checkpoint_at: None,
            shared_head_end,
            rewind_point_at: None,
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
            reasoning,
        }
    }

    pub(crate) fn prompt_positions(&self) -> u32 {
        self.prompt.n_tokens() as u32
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
        let mut chunk_start = 0usize;
        for chunk in self.prompt.iter() {
            let chunk_positions = chunk.n_tokens();
            if index < chunk_start + chunk_positions {
                return match chunk {
                    TokenizerChunk::Text(tokens, _) => {
                        let first = index - chunk_start;
                        let last = tokens.len().min(first + budget);
                        Some(PromptPiece::Tokens(
                            tokens[first..last].iter().map(|token| token.0).collect(),
                        ))
                    }
                    TokenizerChunk::Media(media, _) => {
                        (index == chunk_start).then(|| PromptPiece::Media(Arc::clone(media)))
                    }
                };
            }
            chunk_start += chunk_positions;
        }
        let first = index - chunk_start;
        if first >= self.decoded_answer.len() {
            return None;
        }
        let last = self.decoded_answer.len().min(first + budget);
        Some(PromptPiece::Tokens(
            self.decoded_answer[first..last].to_vec(),
        ))
    }

    /// The keys of the first `positions` positions of the prompt followed
    /// by the decoded answer.
    pub(crate) fn position_keys(&self, positions: u32) -> Vec<PositionKey> {
        let mut keys = Vec::with_capacity(positions as usize);
        for chunk in self.prompt.iter() {
            match chunk {
                TokenizerChunk::Text(tokens, _) => {
                    keys.extend(tokens.iter().map(|token| PositionKey::Token(token.0)));
                }
                TokenizerChunk::Media(media, sha256) => {
                    let sha256: Arc<str> = Arc::from(sha256.as_str());
                    keys.extend((0..media.n_positions() as u32).map(|position_in_chunk| {
                        PositionKey::Media {
                            sha256: Arc::clone(&sha256),
                            position_in_chunk,
                        }
                    }));
                }
            }
        }
        keys.extend(self.decoded_answer.iter().copied().map(PositionKey::Token));
        keys.truncate(positions as usize);
        keys
    }

    /// Notes the cached prefix the request started from, the first time it
    /// takes a sequence.
    pub(crate) fn note_cached_positions(&mut self, positions: u32) {
        self.cached_positions.get_or_insert(positions);
    }

    pub(crate) fn record_decoded(&mut self, token: i32) {
        self.decoded_answer.push(token);
        self.history.push(token);
        self.answer_tokens_left = self.answer_tokens_left.saturating_sub(1);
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
            }));
        }
    }

    /// Sends the text of a chosen token as reasoning or as answer text; a
    /// marker or header is sent without text, so every token still counts
    /// (GRD-12, specs/0139 RSN-2 and RSN-3). Returns whether the caller is
    /// still listening.
    pub(crate) fn emit(
        &mut self,
        model: &LlamaModel,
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
        let kind = self.reasoning.kind_of(selected.token);
        let output = match self
            .reasoning
            .read(kind, &text)
            .map_err(EmitError::Reasoning)?
        {
            TokenPlace::Answer => {
                self.response.push_str(&text);
                WriteOutput::Token(text)
            }
            TokenPlace::Reasoning => WriteOutput::Reasoning(text),
            TokenPlace::Hidden => WriteOutput::Token(String::new()),
        };
        Ok(self.output_tx.send(output).is_ok())
    }

    pub(crate) fn finish(self, at_context_limit: bool) {
        // The caller may have stopped listening.
        let _ = self.output_tx.send(WriteOutput::ReasoningTokens(
            self.reasoning.reasoning_tokens(),
        ));
        let output = if at_context_limit {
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
