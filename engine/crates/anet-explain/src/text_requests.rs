//! How the engine thread takes a text completion: a prompt that no chat
//! template writes (specs/0172, FIM-12 to FIM-18 and FIM-34).

use anet_engine::{NewRequest, RequestClass, RequestId};
use serde::{Deserialize, Serialize};

use super::{AcceptedRequest, EngineThread};
use crate::engine_loop::TextCommand;
use crate::engine_request::{ActiveRequest, AnswerReaders, CacheUse};
use crate::errors::{EngineRequestError, Refusal};
use crate::prompt_tokens::PromptTokens;
use crate::reasoning_split::{AnswerContent, ReasoningReader};
use crate::sampler_config::{AnswerPlace, SamplerConfig};
use crate::text_prompt::{TextPrompt, TextPromptReader};
use crate::token_selection::ThinkingGate;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextCompletionRequest {
    /// Whose stored prefixes it may start from.
    pub owner: String,
    pub prompt: TextPrompt,
    pub sampler_config: SamplerConfig,
    /// The most tokens of the answer. With 0 the prompt is read and kept
    /// (FIM-12).
    pub max_response_tokens: u32,
    /// Starts from no stored prefix.
    pub fresh_context: bool,
}

impl EngineThread<'_> {
    pub(super) fn complete_text(&mut self, command: TextCommand) {
        let TextCommand {
            id,
            request,
            started_tx,
            output_tx,
        } = command;
        match self.accept_text(id, &request) {
            Ok(accepted) => {
                let readers = AnswerReaders {
                    reasoning: accepted.reasoning,
                    calls: None,
                };
                self.completions.insert(id);
                self.add_active(
                    id,
                    ActiveRequest::new(
                        accepted.cache_use,
                        accepted.prompt,
                        accepted.answer_token_limit,
                        accepted.token_selector,
                        readers,
                        started_tx,
                        output_tx,
                    ),
                );
            }
            Err(error) => {
                // The caller may have stopped waiting.
                let _ = started_tx.send(Err(error.into_request_error()));
            }
        }
    }

    fn accept_text(
        &mut self,
        id: RequestId,
        request: &TextCompletionRequest,
    ) -> Result<AcceptedRequest, EngineRequestError> {
        let model = self.context.model();
        let tokens = TextPromptReader {
            model: &model.language_model,
            marks: &self.infill_marks,
        }
        .tokens(&request.prompt)?;
        let prompt_tokens = tokens.len() as u32;
        let context = self.context.context_cells();
        if prompt_tokens >= context {
            return Err(EngineRequestError::Refused(Refusal::NoRoomForTheAnswer {
                tokens: u64::from(prompt_tokens) + 1,
                context,
            }));
        }
        let prompt = PromptTokens::of_text(&tokens);
        let token_selector = request.sampler_config.to_token_selector(
            model,
            ThinkingGate::Closed,
            AnswerPlace {
                room_tokens: context - prompt_tokens,
                context_tokens: context,
                prompt: &prompt,
            },
        )?;
        let reasoning =
            ReasoningReader::for_prompt(&model.language_model, None, AnswerContent::Text, &[]);
        self.submit(NewRequest {
            id,
            class: RequestClass::Completion,
            prompt_tokens,
            prompt_cells: prompt_tokens,
            output_limit: request.max_response_tokens,
        })?;
        let last_position = prompt_tokens.checked_sub(1).filter(|last| *last > 0);
        Ok(AcceptedRequest {
            prompt,
            answer_token_limit: request.max_response_tokens,
            token_selector,
            reasoning,
            calls: None,
            cache_use: CacheUse {
                owner: request.owner.clone(),
                reads_from_cache: !request.fresh_context,
                shared_head_end: None,
                save_point_at: self.prefix_store.save_point_for(last_position),
                conversation: None,
                earlier_day: None,
            },
        })
    }

    /// Tells the other models of this process how many completions wait or
    /// run here, and the scheduler whether they have any (FIM-34).
    pub(crate) fn count_completions(&mut self) {
        let active = &self.active;
        self.completions.retain(|id| active.contains_key(id));
        self.completion_share.set(self.completions.len() as u64);
        self.scheduler
            .note_completions_of_other_models(self.completion_share.others_have_some());
    }
}
