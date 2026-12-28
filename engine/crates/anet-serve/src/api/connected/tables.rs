//! A query over the tables of the conversation, beside the tools of the site's connections
//! (specs/0186): which tables the model is offered it for, and what comes of its calls.

use super::calls::BYTES_IN_A_TOKEN;
use super::fitting::PromptVerdict;
use super::offer::{OfferedTool, WITHOUT_TABLE_TOOL};
use super::rounds::{AskedCall, NotRun, Rounds};
use crate::api::types::ApiMessage;
use crate::connections::{ReadFailure, THE_CONVERSATION};
use crate::errors::ServeError;
use anet_connections::{
    CallError, CallLimits, CallResult, ConnectedTool, ConversationTables, FoundTables,
};
use anet_explain::tool_conversation::ToolCall;
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::ops::Range;

/// Text with fewer line breaks holds no table.
const FEWEST_LINE_BREAKS: usize = 5;
/// A call alone takes up to about sixty tokens. An answer that may not be much
/// longer would be used up by it, and the caller would get nothing.
pub(super) const LEAST_ANSWER_TOKENS_FOR_A_QUERY: u32 = 128;
const LEAST_DESCRIPTION_BYTES: usize = 4096;
/// The part of the context a table's description may take where that is more.
const DESCRIPTION_PART_OF_CONTEXT: usize = 16;

/// How often the prompt is counted to find the columns whose text is refused.
const MOST_SEARCHES_FOR_REFUSED_TEXT: u32 = 64;

const WHAT_ANSWERS_WITHOUT: &str =
    "Call this instead when the request is not about what the table holds.";
/// A small model took its own misspelt name for a column that is not there,
/// and told the person so.
const CORRECT_THE_NAMES: &str = "Nothing was read. If one of the names below fits the question, \
    call query_table again now with it, written exactly so. If none does, say that the table \
    does not hold it. ";
/// How the database says that it knows no such name.
const UNKNOWN_COLUMN: &str = "no such column";
const DIFFERENT_STATEMENT: &str = "Send a different statement. ";
const CALL_IT_AGAIN: &str = "Nothing was read; call query_table again now with that corrected. ";
const ANSWER_NOW: &str = "Answer the request now.";
const NOT_NEEDED: &str = "This call did nothing, because a query was made beside it.";

/// The texts of a request that may hold a table. Each part of a message
/// stands alone, since nothing separates two parts once they are joined.
pub fn texts_with_lines(messages: &[ApiMessage]) -> Vec<String> {
    let has_lines =
        |text: &&str| text.bytes().filter(|&byte| byte == b'\n').count() >= FEWEST_LINE_BREAKS;
    messages
        .iter()
        .filter(|message| matches!(message.role.as_str(), "user" | "system"))
        .flat_map(|message| match &message.content {
            Value::Array(parts) => parts
                .iter()
                .filter_map(|part| part.get("text")?.as_str())
                .collect(),
            content => Vec::from_iter(content.as_str()),
        })
        .filter(has_lines)
        .map(str::to_string)
        .collect()
}

pub(super) fn most_description_bytes(context_tokens: u32) -> usize {
    let part = context_tokens as usize / DESCRIPTION_PART_OF_CONTEXT * BYTES_IN_A_TOKEN;
    part.max(LEAST_DESCRIPTION_BYTES)
}

/// The tables the model may query, and what has come of its queries.
pub(super) struct OfferedTables {
    tables: ConversationTables,
    query: OfferedTool,
    failed_statements: BTreeSet<String>,
    /// Whether the first round has to call something, so that a small model
    /// does not read the table by itself.
    pub(super) holds_first_call: bool,
}

impl OfferedTables {
    fn new(tables: ConversationTables) -> Self {
        Self {
            query: OfferedTool::of_the_conversation(tables.tool()),
            tables,
            failed_statements: BTreeSet::new(),
            holds_first_call: false,
        }
    }

    /// Both stay in every round, although the second is for the first alone:
    /// tools stand at the head of the prompt, and a prompt that changes there
    /// has to be read again.
    pub(super) fn definitions(&self) -> [Value; 2] {
        let without_table = OfferedTool::of_the_conversation(ConnectedTool {
            name: WITHOUT_TABLE_TOOL.to_string(),
            description: WHAT_ANSWERS_WITHOUT.to_string(),
            parameters: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        });
        [self.query.definition(), without_table.definition()]
    }

    pub(super) fn without_their_totals(&self) -> Vec<String> {
        self.tables.without_their_totals()
    }

    fn note_failed(&mut self, arguments: &Value) {
        self.failed_statements.insert(statement_of(arguments));
    }

    fn has_failed(&self, arguments: &Value) -> bool {
        self.failed_statements.contains(&statement_of(arguments))
    }
}

fn statement_of(arguments: &Value) -> String {
    let statement = arguments["sql"].as_str().unwrap_or_default();
    let words: Vec<&str> = statement.split_whitespace().collect();
    words.join(" ").trim_end_matches([';', ' ']).to_string()
}

impl Rounds {
    /// Offers a query over as many of the tables as the model has room for.
    pub(super) fn offer_tables(
        &mut self,
        found: FoundTables,
        most_description_bytes: usize,
    ) -> Result<(), ServeError> {
        let mut left =
            ConversationTables::new(self.connections.reader(), found, most_description_bytes);
        while let Some(tables) = left {
            if self.takes_tables(&tables)? {
                return Ok(());
            }
            if self.takes_tables(&tables.showing_text_of(|_| false))? {
                let mut searches_left = MOST_SEARCHES_FOR_REFUSED_TEXT;
                let all = 0..tables.column_count();
                let refused = self.columns_with_refused_text(&tables, all, &mut searches_left)?;
                let shown = tables.showing_text_of(|column| !refused.contains(&column));
                if !self.takes_tables(&shown)? {
                    self.takes_tables(&tables.showing_text_of(|_| false))?;
                }
                return Ok(());
            }
            tracing::warn!("a table is left as text, because the model has no room for a query");
            left = tables.without_the_largest();
        }
        self.tables = None;
        self.put_offer_in_prompt()
    }

    fn takes_tables(&mut self, tables: &ConversationTables) -> Result<bool, ServeError> {
        self.tables = Some(OfferedTables::new(tables.clone()));
        self.put_offer_in_prompt()?;
        Ok(self.prompt_verdict()? == PromptVerdict::Fits)
    }

    /// The columns whose text the model may not be shown in a tool, such as
    /// text that spells the start of a call. Where the searches run out,
    /// those not looked at count as refused.
    fn columns_with_refused_text(
        &mut self,
        tables: &ConversationTables,
        columns: Range<usize>,
        searches_left: &mut u32,
    ) -> Result<BTreeSet<usize>, ServeError> {
        if *searches_left == 0 {
            return Ok(columns.collect());
        }
        *searches_left -= 1;
        if self.takes_tables(&tables.showing_text_of(|column| columns.contains(&column)))? {
            return Ok(BTreeSet::new());
        }
        if columns.len() <= 1 {
            return Ok(columns.collect());
        }
        let middle = columns.start + columns.len() / 2;
        let (first, second) = (columns.start..middle, middle..columns.end);
        let mut refused = self.columns_with_refused_text(tables, first, searches_left)?;
        refused.extend(self.columns_with_refused_text(tables, second, searches_left)?);
        Ok(refused)
    }

    /// Holds the first round to a call, where the model takes that.
    pub(super) fn hold_first_call(&mut self) -> Result<(), ServeError> {
        self.set_first_call_held(true)?;
        if self.prompt_verdict()? != PromptVerdict::Fits {
            self.set_first_call_held(false)?;
        }
        Ok(())
    }

    pub(super) fn set_first_call_held(&mut self, is_held: bool) -> Result<(), ServeError> {
        if let Some(tables) = &mut self.tables {
            tables.holds_first_call = is_held;
        }
        self.put_offer_in_prompt()
    }

    pub(super) fn is_held_to_a_call(&self) -> bool {
        self.finished_rounds == 0
            && self
                .tables
                .as_ref()
                .is_some_and(|tables| tables.holds_first_call)
    }

    /// The query, where `call` is one over the conversation's tables.
    pub(super) fn table_query(&self, call: &ToolCall) -> Option<OfferedTool> {
        let query = &self.tables.as_ref()?.query;
        (query.name == call.name).then(|| query.clone())
    }

    pub(super) fn has_failed_before(&self, arguments: &Value) -> bool {
        self.tables
            .as_ref()
            .is_some_and(|tables| tables.has_failed(arguments))
    }

    /// Answers the call that says the request is not about the table.
    /// `has_query` is whether the same round queries one.
    pub(super) fn answer_without_table(
        &mut self,
        asked: &AskedCall<'_>,
        has_query: bool,
    ) -> Result<Option<NotRun>, ServeError> {
        if self.tables.is_none() {
            return Ok(Some(NotRun::UnknownTool));
        }
        if self.finished_rounds > 0 {
            return Ok(Some(NotRun::OnlyFirst));
        }
        let text = if has_query { NOT_NEEDED } else { ANSWER_NOW };
        self.set_result(asked, text, false)?;
        Ok(None)
    }

    /// Runs a query over the tables, or `None` where `tool` is another.
    pub(super) fn query_tables(
        &self,
        tool: &OfferedTool,
        arguments: &Value,
        limits: &CallLimits,
    ) -> Result<Option<Result<CallResult, ReadFailure>>, ServeError> {
        match &self.tables {
            Some(tables) if tool.connection == THE_CONVERSATION => self
                .connections
                .query_tables(&self.session, &tables.tables, arguments, limits)
                .map(Some),
            _ => Ok(None),
        }
    }

    /// What a model needs beside the reason to write a better statement.
    pub(super) fn help_after_failure(
        &mut self,
        tool: &OfferedTool,
        arguments: &Value,
        failure: &ReadFailure,
    ) -> String {
        let Some(tables) = &mut self.tables else {
            return String::new();
        };
        if tool.connection != THE_CONVERSATION {
            return String::new();
        }
        tables.note_failed(arguments);
        let next = match failure {
            ReadFailure::Call(CallError::UnsettledColumn { .. }) => String::new(),
            ReadFailure::Call(CallError::Database(why)) => {
                // Told one of two wrong names, a small model corrected that
                // one and failed with the other until no call was left.
                let corrections = [
                    tables.tables.table_to_write(arguments),
                    tables.tables.headings_used_as_names(arguments),
                ];
                let corrections: String = corrections.into_iter().flatten().collect();
                if !corrections.is_empty() {
                    format!("{corrections}{CALL_IT_AGAIN}")
                } else if why.contains(UNKNOWN_COLUMN) {
                    CORRECT_THE_NAMES.to_string()
                } else {
                    DIFFERENT_STATEMENT.to_string()
                }
            }
            _ => DIFFERENT_STATEMENT.to_string(),
        };
        format!(". {next}{}", tables.tables.names_for(arguments))
    }
}
