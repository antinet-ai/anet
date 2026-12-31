//! One call of an answer to a connection: its result in the prompt within the room there is, and
//! the evidence of it (specs/0170, CNX-5, CNX-11; specs/0177, CHG-6, CHG-7).

use super::closing_line::{nothing_changed, waits};
use super::evidence::{Evidence, EvidenceOfChange};
use super::offer::OfferedTool;
use super::rounds::{AskedCall, NotRun, Rounds};
use crate::connections::{ReadFailure, THE_CONVERSATION};
use crate::errors::ServeError;
use anet_changes::{ReadBefore, StoreFailure};
use anet_connections::{
    CallError, CallLimits, CallResult, PassageStart, SEARCH_TOOL, Source, StopSignal,
    shown_passages,
};
use anet_explain::errors::Refusal;
use anet_explain::tool_conversation::ToolCall;
use anet_trust::Sha256Digest;
use std::time::{Duration, Instant};

const TIME_FOR_ONE_CALL: Duration = Duration::from_secs(60);
const MOST_RESULT_BYTES: usize = 32 * 1024;
/// A result smaller than this says too little to be worth a call.
const LEAST_RESULT_BYTES: usize = 256;
const MOST_FAILURE_BYTES: usize = 1024;
/// A first guess at how much text fits into a token. The prompt is counted
/// after every result, and a result that turns out too long is read again
/// with a smaller limit.
pub(super) const BYTES_IN_A_TOKEN: usize = 3;
const REFUSED_TEXT: &str =
    "The result cannot be shown: it holds characters that only the engine may write.";
/// How often a search is run again without the passages the model cannot be
/// shown, before its result is refused whole (specs/0200, FIL-5). Every run
/// goes through the whole folder.
const MOST_SEARCHES_RUN_AGAIN: usize = 3;
const TOO_MANY_NOT_SHOWN_TEXT: &str = "The result cannot be shown: too many of the passages that \
     hold these words hold characters that only the engine may write. Other passages may hold \
     them too, so search for other words.";

/// What a call gave, as text for the model.
struct Answered {
    text: String,
    /// What the evidence keeps: the result, or why there is none. `text` may
    /// tell the model more than that about a call that failed.
    result: Result<CallResult, String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResultInPrompt {
    Fits,
    TooLong,
    /// It holds characters that only the engine may write.
    Refused,
}

impl Rounds {
    /// Marks a call that asks for a change, even one that is then not run,
    /// since the model may go on as if it had been.
    pub(super) fn note_if_asked_to_change(&mut self, call: &ToolCall) {
        if let Some(tool) = self.offer.offered(&call.name)
            && self.drafts.prepares(&tool.connection, &tool.tool)
        {
            self.drafts.note_asked(&tool.connection);
        }
    }

    /// Runs one call and puts its result into the prompt.
    pub(super) fn call_connection(
        &mut self,
        asked: &AskedCall<'_>,
        prompt_tokens: u32,
        stop: &StopSignal,
    ) -> Result<Option<NotRun>, ServeError> {
        let query = self.table_query(asked.call);
        if query.is_some() && self.has_failed_before(&asked.call.arguments) {
            return Ok(Some(NotRun::FailedBefore));
        }
        let Some(tool) = query.or_else(|| self.offer.take_up(&asked.call.name)) else {
            return Ok(Some(NotRun::UnknownTool));
        };
        let room = self.most_prompt_tokens.saturating_sub(prompt_tokens) as usize;
        let most_bytes = (room / asked.calls_left * BYTES_IN_A_TOKEN).min(MOST_RESULT_BYTES);
        if self.drafts.prepares(&tool.connection, &tool.tool) {
            self.prepare_change(asked, &tool, most_bytes, stop)
        } else {
            self.read_connection(asked, &tool, most_bytes, stop)
        }
    }

    /// Reads again with a smaller limit while the prompt has no room for the
    /// result.
    fn read_connection(
        &mut self,
        asked: &AskedCall<'_>,
        tool: &OfferedTool,
        mut most_bytes: usize,
        stop: &StopSignal,
    ) -> Result<Option<NotRun>, ServeError> {
        let mut was_read = false;
        let mut not_shown: Vec<PassageStart> = Vec::new();
        let mut searches_run_again = 0;
        loop {
            if let Some(not_run) = self.cannot_run(most_bytes) {
                // A call that ran is evidence even where the model could not
                // be given what it read.
                if was_read {
                    let why = not_run.to_string();
                    self.note_evidence(tool, asked, &why, Err(why.clone()));
                }
                return Ok(Some(not_run));
            }
            let Answered { text, result } = self.run(asked, tool, most_bytes, &not_shown, stop)?;
            match self.put_in_prompt(asked, &text, result.is_err())? {
                ResultInPrompt::Refused => {
                    let more = self.passages_to_leave_out(asked, tool, &result)?;
                    if more.is_empty() {
                        self.refuse_result(asked, tool, REFUSED_TEXT)?;
                        return Ok(None);
                    }
                    if searches_run_again == MOST_SEARCHES_RUN_AGAIN {
                        self.refuse_result(asked, tool, TOO_MANY_NOT_SHOWN_TEXT)?;
                        return Ok(None);
                    }
                    not_shown.extend(more);
                    searches_run_again += 1;
                    was_read = true;
                }
                ResultInPrompt::TooLong if result.is_ok() => {
                    most_bytes /= 2;
                    was_read = true;
                }
                fits => {
                    self.note_evidence(tool, asked, &text, result);
                    return Ok((fits != ResultInPrompt::Fits).then_some(NotRun::NoRoom));
                }
            }
        }
    }

    /// Runs a changing call once and cuts its result to the room there is. A
    /// call whose result the model cannot be given leaves nothing in the
    /// change, so that the model never prepares what it does not know of.
    fn prepare_change(
        &mut self,
        asked: &AskedCall<'_>,
        tool: &OfferedTool,
        most_bytes: usize,
        stop: &StopSignal,
    ) -> Result<Option<NotRun>, ServeError> {
        if let Some(not_run) = self.cannot_run(most_bytes) {
            return Ok(Some(not_run));
        }
        let earlier = self.drafts.clone();
        let read_before = self.read_before();
        let Answered { mut text, result } = self.run(asked, tool, most_bytes, &[], stop)?;
        self.drafts.note_read_before(&tool.connection, read_before);
        let mut was_cut = false;
        loop {
            match self.put_in_prompt(asked, &text, result.is_err())? {
                ResultInPrompt::Fits => {
                    let result = result.map(|result| CallResult {
                        was_cut: result.was_cut || was_cut,
                        ..result
                    });
                    self.note_evidence(tool, asked, &text, result);
                    return Ok(None);
                }
                ResultInPrompt::Refused => {
                    self.drafts.go_back_to(earlier);
                    self.refuse_result(asked, tool, REFUSED_TEXT)?;
                    return Ok(None);
                }
                ResultInPrompt::TooLong if result.is_err() || text.len() < LEAST_RESULT_BYTES => {
                    self.drafts.go_back_to(earlier);
                    let why = NotRun::NoRoom.to_string();
                    self.note_evidence(tool, asked, &why, Err(why.clone()));
                    return Ok(Some(NotRun::NoRoom));
                }
                ResultInPrompt::TooLong => {
                    text.truncate(text.floor_char_boundary(text.len() / 2));
                    was_cut = true;
                }
            }
        }
    }

    fn cannot_run(&self, most_bytes: usize) -> Option<NotRun> {
        if self.time_left.is_zero() {
            Some(NotRun::NoTime)
        } else if most_bytes < LEAST_RESULT_BYTES {
            Some(NotRun::NoRoom)
        } else {
            None
        }
    }

    fn run(
        &mut self,
        asked: &AskedCall<'_>,
        tool: &OfferedTool,
        most_bytes: usize,
        passages_not_shown: &[PassageStart],
        stop: &StopSignal,
    ) -> Result<Answered, ServeError> {
        let limits = CallLimits {
            max_result_bytes: most_bytes,
            stop: stop.within(TIME_FOR_ONE_CALL.min(self.time_left)),
            deaths: self.program_deaths.clone(),
            passages_not_shown: passages_not_shown.to_vec(),
            passages_shown_before: self.passages_shown_from(&tool.connection),
        };
        let started = Instant::now();
        let read = match self.query_tables(tool, &asked.call.arguments, &limits)? {
            Some(read) => read,
            None => self.connections.read(
                &self.session,
                &tool.connection,
                (&tool.tool, &asked.call.arguments),
                &limits,
                &mut self.drafts,
            )?,
        };
        self.time_left = self.time_left.saturating_sub(started.elapsed());
        match read {
            Err(ReadFailure::Call(CallError::Stopped)) => Err(ServeError::Engine(
                "the caller left while a call ran".to_string(),
            )),
            Ok(result) => Ok(Answered {
                text: result.text.clone(),
                result: Ok(result),
            }),
            Err(failure) => {
                let mut why = format!("The call failed: {failure}");
                why.truncate(why.floor_char_boundary(MOST_FAILURE_BYTES));
                let help = self.help_after_failure(tool, &asked.call.arguments, &failure);
                Ok(Answered {
                    text: format!("{why}{help}"),
                    result: Err(why),
                })
            }
        }
    }

    fn put_in_prompt(
        &mut self,
        asked: &AskedCall<'_>,
        text: &str,
        failed: bool,
    ) -> Result<ResultInPrompt, ServeError> {
        // No model's tokenizer takes this character.
        if text.contains('\0') {
            return Ok(ResultInPrompt::Refused);
        }
        self.set_result(asked, text, failed)?;
        match self.prompt_tokens() {
            Ok(tokens) if tokens <= self.most_prompt_tokens => Ok(ResultInPrompt::Fits),
            Ok(_) => Ok(ResultInPrompt::TooLong),
            Err(ServeError::Refused(
                Refusal::ControlTokenInContent
                | Refusal::ToolMarkerInToolText
                | Refusal::MediaMarkerInContent,
            )) => Ok(ResultInPrompt::Refused),
            Err(error) => Err(error),
        }
    }

    /// The passages of a folder's search that the model cannot be shown, so
    /// that the search is run again without them and the others are still
    /// read (specs/0200, FIL-5). Empty where the result is no such search, or
    /// where no passage alone is what the model cannot be shown.
    fn passages_to_leave_out(
        &mut self,
        asked: &AskedCall<'_>,
        tool: &OfferedTool,
        result: &Result<CallResult, String>,
    ) -> Result<Vec<PassageStart>, ServeError> {
        let Ok(result) = result else {
            return Ok(Vec::new());
        };
        if tool.tool != SEARCH_TOOL {
            return Ok(Vec::new());
        }
        let Some(passages) = shown_passages(result) else {
            return Ok(Vec::new());
        };
        let mut to_leave_out = Vec::new();
        for passage in passages {
            if self.put_in_prompt(asked, passage.text, false)? == ResultInPrompt::Refused {
                to_leave_out.push(passage.start);
            }
        }
        Ok(to_leave_out)
    }

    /// Tells the model that there is a result it cannot be shown.
    fn refuse_result(
        &mut self,
        asked: &AskedCall<'_>,
        tool: &OfferedTool,
        why: &str,
    ) -> Result<(), ServeError> {
        self.set_result(asked, why, true)?;
        self.note_evidence(tool, asked, why, Err(why.to_string()));
        Ok(())
    }

    /// `text` is what the model was given.
    fn note_evidence(
        &mut self,
        tool: &OfferedTool,
        asked: &AskedCall<'_>,
        text: &str,
        result: Result<CallResult, String>,
    ) {
        let (sources, was_cut, error) = match result {
            Ok(result) => (result.sources, result.was_cut, None),
            Err(why) => (Vec::new(), false, Some(why)),
        };
        let change = self
            .drafts
            .prepares(&tool.connection, &tool.tool)
            .then_some(EvidenceOfChange::NOT_KEPT);
        let totals_left_out = match &self.tables {
            Some(tables) if tool.connection == THE_CONVERSATION => tables.without_their_totals(),
            _ => Vec::new(),
        };
        self.evidence.push(Evidence {
            connection: tool.connection.clone(),
            tool: tool.tool.clone(),
            arguments: asked.call.arguments.clone(),
            sources,
            result_sha256: Sha256Digest::of_bytes(text.as_bytes()),
            was_cut,
            totals_left_out,
            sees_prepared_change: change.is_none()
                && self.drafts.holds_changes_to(&tool.connection),
            change,
            error,
        });
    }

    /// Where each passage begins that this answer was already given from
    /// `connection`, so that a search does not begin with the same start of a
    /// file twice (specs/0201, WIC-7).
    fn passages_shown_from(&self, connection: &str) -> Vec<PassageStart> {
        self.evidence
            .iter()
            .filter(|read| read.connection == connection && read.error.is_none())
            .flat_map(|read| &read.sources)
            .filter_map(|source| match source {
                Source::FileLines {
                    file, first_line, ..
                } => Some(PassageStart {
                    file: file.clone(),
                    first_line: *first_line,
                }),
                Source::Query { .. } => None,
            })
            .collect()
    }

    /// Everything the answer has read so far, from any connection.
    fn read_before(&self) -> Vec<ReadBefore> {
        self.evidence
            .iter()
            .filter(|read| read.change.is_none())
            .flat_map(|read| {
                read.sources.iter().map(|source| ReadBefore {
                    connection: read.connection.clone(),
                    source: source.clone(),
                })
            })
            .collect()
    }

    /// Keeps the changes the answer prepared, all or none, puts their numbers
    /// into the evidence, and gives the engine's line for each connection it
    /// asked to change.
    pub(super) fn keep_changes(&mut self, stop: &StopSignal) -> Result<String, ServeError> {
        let mut numbers = Vec::new();
        let lines = self.keep_each_change(stop, &mut numbers);
        if lines.is_err() && !numbers.is_empty() {
            self.connections.changes().let_go(&numbers)?;
            for evidence in self.evidence.iter_mut() {
                if evidence.change.is_some() {
                    evidence.change = Some(EvidenceOfChange::NOT_KEPT);
                }
            }
        }
        lines
    }

    fn keep_each_change(
        &mut self,
        stop: &StopSignal,
        numbers: &mut Vec<u64>,
    ) -> Result<String, ServeError> {
        let changes = self.connections.changes();
        let mut lines = Vec::new();
        for finished in self.drafts.finish(&changes.person(&self.session)?) {
            if stop.is_stopped() {
                return Err(ServeError::Engine(
                    "the caller left before the answer ended".to_string(),
                ));
            }
            let connection = finished.connection;
            let kept = match finished.change.map(|change| changes.keep(change)) {
                None => None,
                Some(Ok(kept)) => Some(kept),
                // Other answers of the same person took the last places meanwhile.
                Some(Err(error)) if is_too_many_waiting(&error) => None,
                Some(Err(error)) => return Err(error),
            };
            lines.push(match &kept {
                Some(_) => waits(&connection),
                None => nothing_changed(&connection),
            });
            if let Some(kept) = kept {
                numbers.push(kept.number);
                let made_it = |evidence: &&mut Evidence| {
                    evidence.connection == connection
                        && evidence.change.is_some()
                        && evidence.error.is_none()
                };
                for evidence in self.evidence.iter_mut().filter(made_it) {
                    evidence.change = Some(EvidenceOfChange::waiting(kept.number));
                }
            }
        }
        Ok(lines.join("\n"))
    }
}

fn is_too_many_waiting(error: &ServeError) -> bool {
    use anet_changes::DecisionError;
    matches!(
        error,
        ServeError::Change(DecisionError::Store(StoreFailure::TooManyWaiting(_)))
    )
}
