//! The protocol spoken with a connected program (specs/0170, CNX-11, CNX-12): what it lists, what
//! it answers, and how much of either is taken.

use crate::call::{CallError, CallLimits, CallResult, StopSignal, cut_to};
use anet_trust::ProgramTool;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ClientCapabilities, ClientConfig,
    ContentBlock, Implementation, Tool,
};
use rmcp::service::{ClientInitializeError, NotificationContext, RunningService, ServiceError};
use rmcp::transport::async_rw::AsyncRwTransport;
use rmcp::{ClientHandler, RoleClient};
use serde_json::Value;
use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::task::{Context, Poll, ready};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

const MAX_MESSAGE_BYTES: usize = 1024 * 1024;
/// What a program may send between one question and its answer. The protocol
/// lets it ask back at any time, and every such request is held until it is
/// answered.
const MAX_BYTES_PER_QUESTION: usize = 16 * MAX_MESSAGE_BYTES;
const MAX_MESSAGES_PER_QUESTION: usize = 4096;
const MAX_TOOL_PAGES: usize = 16;
const MAX_PROGRAM_TOOLS: usize = 128;
const MAX_TOOL_ERROR_BYTES: usize = 1024;
const TIME_BETWEEN_STOP_CHECKS: Duration = Duration::from_millis(10);
const TIME_TO_HEAR_WHAT_WAITS: Duration = Duration::from_millis(1);
const RESULT_WAS_CUT: &str = "\n[The result is longer than this. Ask for less to see the rest.]";

/// What a program may still send. Clones share it.
#[derive(Clone, Default)]
struct Allowance(Arc<AllowanceLeft>);

#[derive(Default)]
struct AllowanceLeft {
    bytes: AtomicUsize,
    messages: AtomicUsize,
    is_spent: AtomicBool,
}

impl Allowance {
    fn renew(&self) {
        self.0
            .bytes
            .store(MAX_BYTES_PER_QUESTION, Ordering::Relaxed);
        self.0
            .messages
            .store(MAX_MESSAGES_PER_QUESTION, Ordering::Relaxed);
    }

    fn take(&self, piece: &[u8]) -> io::Result<()> {
        let messages = piece.iter().filter(|byte| **byte == b'\n').count();
        let bytes_left = self.0.bytes.load(Ordering::Relaxed);
        let messages_left = self.0.messages.load(Ordering::Relaxed);
        if piece.len() > bytes_left || messages > messages_left {
            self.spend();
            return Err(io::Error::new(
                io::ErrorKind::QuotaExceeded,
                "the program sent more than it may",
            ));
        }
        self.0
            .bytes
            .store(bytes_left - piece.len(), Ordering::Relaxed);
        self.0
            .messages
            .store(messages_left - messages, Ordering::Relaxed);
        Ok(())
    }

    fn spend(&self) {
        self.0.is_spent.store(true, Ordering::Relaxed);
    }

    fn is_spent(&self) -> bool {
        self.0.is_spent.load(Ordering::Relaxed)
    }
}

/// What a program sends, which ends with an error once it is too much.
struct Bounded<Input> {
    input: Input,
    allowance: Allowance,
}

impl<Input: AsyncRead + Unpin> AsyncRead for Bounded<Input> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let before = buffer.filled().len();
        ready!(Pin::new(&mut self.input).poll_read(context, buffer))?;
        Poll::Ready(self.allowance.take(&buffer.filled()[before..]))
    }
}

/// What a program is sent, which says whether some of it waits for the
/// program to read.
struct Watched<Output> {
    output: Output,
    waits: Arc<AtomicBool>,
}

impl<Output: AsyncWrite + Unpin> AsyncWrite for Watched<Output> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        piece: &[u8],
    ) -> Poll<io::Result<usize>> {
        let written = Pin::new(&mut self.output).poll_write(context, piece);
        self.waits.store(written.is_pending(), Ordering::Relaxed);
        written
    }

    fn poll_flush(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.output).poll_flush(context)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.output).poll_shutdown(context)
    }
}

/// The protocol over any pair of streams, so that a test can speak it from
/// memory.
pub(crate) struct Dialogue {
    service: RunningService<RoleClient, Listener>,
    tools_changed: Arc<AtomicBool>,
    allowance: Allowance,
    /// Whether the program has not read all it was sent.
    is_unread: Arc<AtomicBool>,
}

struct Listener {
    tools_changed: Arc<AtomicBool>,
}

impl ClientHandler for Listener {
    /// Offers the program nothing: no model to ask, no person to ask and no
    /// folders to list.
    fn get_info(&self) -> ClientConfig {
        ClientConfig::new(
            ClientCapabilities::default(),
            Implementation::new("anet", env!("CARGO_PKG_VERSION")),
        )
    }

    async fn on_tool_list_changed(&self, _context: NotificationContext<RoleClient>) {
        self.tools_changed.store(true, Ordering::Relaxed);
    }
}

impl Dialogue {
    pub(crate) async fn open(
        from_program: impl AsyncRead + Send + Unpin + 'static,
        to_program: impl AsyncWrite + Send + Unpin + 'static,
        stop: &StopSignal,
    ) -> Result<Self, CallError> {
        let allowance = Allowance::default();
        allowance.renew();
        let from_program = Bounded {
            input: from_program,
            allowance: allowance.clone(),
        };
        let is_unread = Arc::new(AtomicBool::new(false));
        let to_program = Watched {
            output: to_program,
            waits: Arc::clone(&is_unread),
        };
        let transport = AsyncRwTransport::new_client(from_program, to_program)
            .with_max_line_length(MAX_MESSAGE_BYTES);
        let tools_changed = Arc::new(AtomicBool::new(false));
        let listener = Listener {
            tools_changed: Arc::clone(&tools_changed),
        };
        let service = until_stopped(stop, rmcp::service::serve_client(listener, transport))
            .await?
            .map_err(|error| match error {
                _ if allowance.is_spent() => sent_too_much(),
                ClientInitializeError::ConnectionClosed(_)
                | ClientInitializeError::TransportError { .. } => CallError::ProgramNotStarted(
                    "it ended before it said what it offers".to_string(),
                ),
                _ => CallError::ProgramNotStarted(
                    "it does not speak the Model Context Protocol".to_string(),
                ),
            })?;
        Ok(Self {
            service,
            tools_changed,
            allowance,
            is_unread,
        })
    }

    async fn ask<Answer>(
        &self,
        stop: &StopSignal,
        question: impl Future<Output = Result<Answer, ServiceError>>,
    ) -> Result<Answer, CallError> {
        self.allowance.renew();
        let answer = until_stopped(stop, question).await?;
        // The program guessed the question. What it asked back meanwhile is answered in memory
        // that would grow with every question.
        if self.is_unread.load(Ordering::Relaxed) {
            self.allowance.spend();
            return Err(CallError::ProgramAnswer(
                "it answered without reading what it was asked".to_string(),
            ));
        }
        answer.map_err(|error| {
            if self.allowance.is_spent() {
                sent_too_much()
            } else {
                call_error(error)
            }
        })
    }

    /// Whether the program said, since this was last asked, that its tools
    /// are different ones.
    pub(crate) async fn says_tools_changed(&self) -> bool {
        // What it said after its last answer has not been read yet.
        tokio::time::sleep(TIME_TO_HEAR_WHAT_WAITS).await;
        self.tools_changed.swap(false, Ordering::Relaxed)
    }

    pub(crate) fn note_tools_changed(&self) {
        self.tools_changed.store(true, Ordering::Relaxed);
    }

    pub(crate) fn has_ended(&self) -> bool {
        self.allowance.is_spent() || self.service.is_transport_closed()
    }

    pub(crate) async fn tools(&self, stop: &StopSignal) -> Result<Vec<ProgramTool>, CallError> {
        let listing = self.service.list_all_tools_with_max_pages(MAX_TOOL_PAGES);
        let listed = self.ask(stop, listing).await?;
        if listed.items.len() > MAX_PROGRAM_TOOLS {
            return Err(CallError::ProgramAnswer(format!(
                "it lists more than {MAX_PROGRAM_TOOLS} tools"
            )));
        }
        let mut tools: Vec<ProgramTool> = listed.items.into_iter().map(program_tool).collect();
        // A program may list the same tools in any order.
        tools.sort_by(|one, other| one.name.cmp(&other.name));
        // A call names its tool, so nobody could say which of two was approved or is called.
        if tools.windows(2).any(|two| two[0].name == two[1].name) {
            return Err(CallError::ProgramAnswer(
                "it lists two tools of one name".to_string(),
            ));
        }
        Ok(tools)
    }

    pub(crate) async fn call(
        &self,
        tool: &str,
        arguments: &Value,
        limits: &CallLimits,
    ) -> Result<CallResult, CallError> {
        let Value::Object(arguments) = arguments else {
            return Err(CallError::Arguments("they are not an object".to_string()));
        };
        let request =
            CallToolRequestParams::new(tool.to_string()).with_arguments(arguments.clone());
        let response = self
            .ask(&limits.stop, self.service.call_tool_once(request))
            .await?;
        match response {
            CallToolResponse::Complete(result) => result_text(result, limits.max_result_bytes),
            _ => Err(CallError::ProgramAnswer(
                "it asked for something back instead of answering".to_string(),
            )),
        }
    }
}

fn sent_too_much() -> CallError {
    CallError::ProgramAnswer("it sent more than any answer needs".to_string())
}

/// Waits for `work` and gives it up when the call has to end.
async fn until_stopped<Outcome>(
    stop: &StopSignal,
    work: impl Future<Output = Outcome>,
) -> Result<Outcome, CallError> {
    let mut work = std::pin::pin!(work);
    loop {
        tokio::select! {
            outcome = &mut work => return Ok(outcome),
            () = tokio::time::sleep(TIME_BETWEEN_STOP_CHECKS) => stop.check()?,
        }
    }
}

fn call_error(error: ServiceError) -> CallError {
    match error {
        ServiceError::McpError(error) => {
            CallError::ToolFailed(cut_to(&error.message, MAX_TOOL_ERROR_BYTES).to_string())
        }
        ServiceError::TransportClosed
        | ServiceError::TransportSend(_)
        | ServiceError::Cancelled { .. } => CallError::ProgramEnded,
        ServiceError::ResponseTooLarge { max_line_length } => {
            CallError::ProgramAnswer(format!("it is longer than {max_line_length} bytes"))
        }
        ServiceError::ListPaginationExceeded { max_pages } => {
            CallError::ProgramAnswer(format!("its list of tools goes on after {max_pages} pages"))
        }
        _ => CallError::ProgramAnswer("it does not follow the protocol".to_string()),
    }
}

fn program_tool(tool: Tool) -> ProgramTool {
    ProgramTool {
        name: tool.name.into_owned(),
        description: tool.description.unwrap_or_default().into_owned(),
        parameters: Value::Object(Arc::unwrap_or_clone(tool.input_schema)),
        says_it_only_reads: tool
            .annotations
            .is_some_and(|says| says.read_only_hint == Some(true)),
    }
}

fn result_text(result: CallToolResult, max_bytes: usize) -> Result<CallResult, CallError> {
    let mut parts: Vec<String> = Vec::new();
    let mut left_out = 0_usize;
    for block in result.content {
        match block {
            ContentBlock::Text(text) => parts.push(text.text),
            _ => left_out += 1,
        }
    }
    if parts.is_empty()
        && let Some(structured) = result.structured_content
    {
        parts.push(structured.to_string());
    }
    if left_out > 0 {
        parts.push(format!(
            "[{left_out} more in the result left out: only text is read]"
        ));
    }
    let text = parts.join("\n");
    if result.is_error == Some(true) {
        return Err(CallError::ToolFailed(
            cut_to(&text, MAX_TOOL_ERROR_BYTES).to_string(),
        ));
    }
    let was_cut = text.len() > max_bytes;
    let text = if was_cut {
        let kept = cut_to(&text, max_bytes.saturating_sub(RESULT_WAS_CUT.len()));
        format!("{kept}{RESULT_WAS_CUT}")
    } else {
        text
    };
    Ok(CallResult {
        text,
        sources: Vec::new(),
        was_cut,
    })
}

/// What a program that writes the lines of `answers` leads to: each message
/// of the engine's is answered by the next of them, in which `$ID` stands for
/// the message's number (specs/0170, CNX-12).
#[cfg(fuzzing)]
pub fn speak_with_program(
    answers: &[u8],
    limits: &CallLimits,
) -> Result<(Vec<ProgramTool>, CallResult), CallError> {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    let answers: Vec<Vec<u8>> = answers
        .split(|byte| *byte == b'\n')
        .map(<[u8]>::to_vec)
        .collect();
    let (from_program, mut write_as_program) = tokio::io::duplex(MAX_MESSAGE_BYTES);
    let (read_as_program, to_program) = tokio::io::duplex(MAX_MESSAGE_BYTES);
    let program = async move {
        let mut messages = BufReader::new(read_as_program).lines();
        for answer in answers {
            let Ok(Some(message)) = messages.next_line().await else {
                return;
            };
            let message: Value = serde_json::from_str(&message).expect("the engine writes JSON");
            let id = message["id"].to_string();
            let mut line = Vec::with_capacity(answer.len() + 1);
            let mut rest = answer.as_slice();
            while let Some(at) = rest.windows(3).position(|part| part == b"$ID") {
                line.extend_from_slice(&rest[..at]);
                line.extend_from_slice(id.as_bytes());
                rest = &rest[at + 3..];
            }
            line.extend_from_slice(rest);
            line.push(b'\n');
            if write_as_program.write_all(&line).await.is_err() {
                return;
            }
        }
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("a runtime");
    runtime.block_on(async {
        tokio::spawn(program);
        let dialogue = Dialogue::open(from_program, to_program, &limits.stop).await?;
        let tools = dialogue.tools(&limits.stop).await?;
        let result = dialogue
            .call("read", &serde_json::json!({}), limits)
            .await?;
        Ok((tools, result))
    })
}

#[cfg(test)]
#[path = "program_dialogue_tests.rs"]
mod tests;
