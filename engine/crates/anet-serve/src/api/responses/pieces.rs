//! What an answer is made of as the model writes it, with tools in effect
//! or not.

use crate::api::stream::{FinishReason, Generation};
use crate::api::tool_answer::{ToolAnswerPiece, ToolAnswerStream};
use crate::api::tools::ToolPlan;
use crate::errors::ServeError;
use anet_explain::chat::AnswerPiece;

pub(super) enum Pieces {
    Plain(Generation),
    WithTools(ToolAnswerStream),
}

impl Pieces {
    pub(super) fn of(generation: Generation, plan: Option<ToolPlan>) -> Self {
        match plan {
            Some(plan) => Self::WithTools(ToolAnswerStream::new(generation, plan, "call_")),
            None => Self::Plain(generation),
        }
    }

    pub(super) fn generation(&self) -> &Generation {
        match self {
            Self::Plain(generation) => generation,
            Self::WithTools(answer) => answer.generation(),
        }
    }

    /// Read once [`Self::next`] has returned `None`.
    pub(super) fn finish_reason(&self) -> FinishReason {
        match self {
            Self::Plain(generation) => generation.finish_reason(),
            Self::WithTools(answer) => answer.finish_reason(),
        }
    }

    /// The next piece, or `None` once the answer has ended. An error ends
    /// the answer.
    pub(super) async fn next(&mut self) -> Result<Option<ToolAnswerPiece>, ServeError> {
        let generation = match self {
            Self::WithTools(answer) => return answer.next().await,
            Self::Plain(generation) => generation,
        };
        match generation.next_piece().await {
            Some(AnswerPiece::Reasoning(text) | AnswerPiece::HeldReasoning(text)) => {
                Ok(Some(ToolAnswerPiece::Reasoning(text)))
            }
            Some(AnswerPiece::Answer(text) | AnswerPiece::HeldAnswer(text)) => {
                Ok(Some(ToolAnswerPiece::Text(text)))
            }
            Some(AnswerPiece::ToolCall(call)) => Err(ServeError::Engine(format!(
                "the model called {:?} in an answer without tools",
                call.name
            ))),
            None => generation.failure().map_or(Ok(None), Err),
        }
    }

    /// As [`Self::next`], for a client as in [`Generation::next_piece_for`]:
    /// `None` once it has left.
    pub(super) async fn next_for<T>(
        &mut self,
        client: &tokio::sync::mpsc::UnboundedSender<T>,
    ) -> Option<Result<Option<ToolAnswerPiece>, ServeError>> {
        if let Self::WithTools(answer) = self {
            return answer.next_for(client).await;
        }
        let next = tokio::select! {
            next = self.next() => Some(next),
            () = client.closed() => None,
        };
        if next.is_none()
            && let Self::Plain(generation) = self
        {
            generation.stop();
        }
        next
    }
}
