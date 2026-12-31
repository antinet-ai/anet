//! What fits into the prompt of an answer that may read connections: which of their tools the
//! model is offered, and how long the prompt then is (specs/0170, CNX-2, CNX-7).

use super::not_offered::{NotOffered, WhyNotOffered};
use super::offer::{OfferedTool, ToolOffer};
use super::rounds::Rounds;
use crate::errors::ServeError;
use anet_connections::ConnectedTool;
use anet_explain::errors::Refusal;
use anet_explain::tool_conversation::{ToolChoice, ToolConversation};
use std::collections::BTreeMap;

/// What a prompt with tools must leave free, beside the answer's reserve,
/// for a call and its result.
pub(super) const LEAST_ROOM_TOKENS: u32 = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PromptVerdict {
    /// The model takes it, with room for a call and its result.
    Fits,
    /// The model takes it and has no such room.
    NoRoom,
    /// The model cannot take its text.
    NotTaken,
}

impl Rounds {
    pub(super) fn tools_in_prompt(&mut self) -> Result<&mut ToolConversation, ServeError> {
        self.conversation.tools.as_mut().ok_or_else(|| {
            ServeError::Engine("the conversation is not kept as a template reads it".to_string())
        })
    }

    /// Offers as much of `tools` as the model takes, and names the
    /// connections of which that is nothing (specs/0201, WIC-4). A tool or a
    /// connection that has to be left out costs no other its place.
    pub(super) fn offer_what_fits(
        &mut self,
        mut tools: BTreeMap<String, Vec<ConnectedTool>>,
        question: &str,
        most_tools: usize,
    ) -> Result<Vec<NotOffered>, ServeError> {
        // Why the tool of each connection that was left out last was.
        let mut why_left_out: BTreeMap<String, WhyNotOffered> = BTreeMap::new();
        let offer = ToolOffer::new(&tools, question, most_tools);
        // Also those a search would bring in later. They are read as many at
        // a time as an offer holds, since a long list is no fault of a tool.
        for part in offer.all_tools().chunks(most_tools.max(1)) {
            for (refused, why) in self.refused_among(part)? {
                tracing::warn!(
                    connection = refused.connection,
                    "a connected tool is not offered, because the model cannot take its text or \
                     has no room for it"
                );
                if let Some(its_tools) = tools.get_mut(&refused.connection) {
                    its_tools.retain(|tool| tool.name != refused.tool);
                }
                why_left_out.insert(refused.connection, why);
            }
        }
        tools.retain(|_, its_tools| !its_tools.is_empty());
        self.offer = ToolOffer::new(&tools, question, most_tools);
        self.put_offer_in_prompt()?;
        let mut left_out: BTreeMap<String, usize> = BTreeMap::new();
        while self.prompt_verdict()? != PromptVerdict::Fits {
            let Some(largest) = self.offer.largest_of_the_largest_connection() else {
                break;
            };
            if let Some(its_tools) = tools.get_mut(&largest.connection) {
                its_tools.retain(|tool| tool.name != largest.tool);
            }
            why_left_out.insert(largest.connection.clone(), WhyNotOffered::NoRoom);
            *left_out.entry(largest.connection).or_default() += 1;
            self.offer = ToolOffer::new(&tools, question, most_tools);
            self.put_offer_in_prompt()?;
        }
        for (connection, tool_count) in left_out {
            tracing::warn!(
                connection,
                tool_count,
                "tools of a connection are not offered, because the model has no room for them \
                 beside the others"
            );
        }
        Ok(why_left_out
            .into_iter()
            .filter(|(connection, _)| tools.get(connection).is_none_or(Vec::is_empty))
            .map(|(connection, reason)| NotOffered { connection, reason })
            .collect())
    }

    /// Those of `tools` that the model cannot be offered even alone, and why.
    fn refused_among(
        &mut self,
        tools: &[OfferedTool],
    ) -> Result<Vec<(OfferedTool, WhyNotOffered)>, ServeError> {
        let prompt = self.tools_in_prompt()?;
        prompt.choice = ToolChoice::Auto;
        prompt.tools = tools.iter().map(OfferedTool::definition).collect();
        let why = match self.prompt_verdict()? {
            PromptVerdict::Fits => return Ok(Vec::new()),
            PromptVerdict::NoRoom => WhyNotOffered::NoRoom,
            PromptVerdict::NotTaken => WhyNotOffered::TextNotTaken,
        };
        if let [refused] = tools {
            return Ok(vec![(refused.clone(), why)]);
        }
        let (first, second) = tools.split_at(tools.len() / 2);
        let mut refused = self.refused_among(first)?;
        refused.extend(self.refused_among(second)?);
        Ok(refused)
    }

    /// What the model makes of a prompt that offers tools.
    pub(super) fn prompt_verdict(&self) -> Result<PromptVerdict, ServeError> {
        match self.prompt_tokens() {
            Ok(tokens) if tokens.saturating_add(LEAST_ROOM_TOKENS) <= self.most_prompt_tokens => {
                Ok(PromptVerdict::Fits)
            }
            Ok(_) => Ok(PromptVerdict::NoRoom),
            // The second is how a template that cannot render the tools fails.
            Err(ServeError::Refused(_) | ServeError::Engine(_)) => Ok(PromptVerdict::NotTaken),
            Err(error) => Err(error),
        }
    }

    pub(super) fn put_offer_in_prompt(&mut self) -> Result<(), ServeError> {
        let mut tools = self.offer.definitions();
        tools.extend(self.tables.iter().flat_map(|tables| tables.definitions()));
        let choice = if !self.may_call {
            ToolChoice::NoCall
        } else if self.is_held_to_a_call() {
            ToolChoice::Required
        } else {
            ToolChoice::Auto
        };
        let several_calls = self.most_calls_in_a_round > 1;
        let prompt = self.tools_in_prompt()?;
        prompt.tools = tools;
        prompt.choice = choice;
        prompt.several_calls = several_calls;
        Ok(())
    }

    pub(super) fn prompt_tokens(&self) -> Result<u32, ServeError> {
        let counted = self.engine.count(
            &self.session,
            &self.model,
            self.conversation.clone(),
            self.options.clone(),
        );
        match counted {
            Err(ServeError::Refused(
                Refusal::ConversationTooLong { tokens, .. }
                | Refusal::NoRoomForTheAnswer { tokens, .. },
            )) => Ok(u32::try_from(tokens).unwrap_or(u32::MAX)),
            counted => counted,
        }
    }
}
