//! Chat with the ESP32-S3 chat firmware (specs/0113, ES3C-5, ES3C-6 and ES3C-12): its records,
//! decoded strictly as in micro/targets/esp32s3/chat/link/chat_link.h, and the requests that send
//! a message, stream its reply and start a new conversation.

use std::io::{Read, Write};
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::frame::{ANSWER_BIT, ERROR_TYPE, RequestType, encode};
use crate::records::{self, Reader};
use crate::states::{ChatModelState, ReplyEnd, ScreenState, TextMode};
use crate::{Link, LinkError, SEQUENCE_ERROR};

/// The chat firmware's information record version; version 4 adds how the served model takes a
/// message (specs/0122, E32-12).
pub const CHAT_INFO_VERSION: u16 = 4;
/// The version before the text mode, which boards flashed before specs/0122 still send.
pub const CHAT_INFO_VERSION_WITHOUT_TEXT_MODE: u16 = 3;
/// The version before the screen, which boards flashed before specs/0121 still send.
pub const CHAT_INFO_VERSION_WITHOUT_SCREEN: u16 = 2;
/// The longest message the board takes, in bytes.
pub const MAX_MESSAGE_BYTES: usize = 1024;
/// Any byte sent while a reply streams stops it; this one is ASCII's end of text.
const STOP_BYTE: u8 = 0x03;
const TEXT_PART: u8 = 0;
const RECORD_PART: u8 = 1;
const PROMPT_PART: u8 = 2;
/// A long message's prompt steps come before the first part, each bounded by the board's
/// watchdog; later parts follow one step apart.
const FIRST_PART_LIMIT: Duration = Duration::from_secs(600);
const NEXT_PART_LIMIT: Duration = Duration::from_secs(120);

/// Where a chat request stands while its reply is read.
struct ReplyStream {
    sequence: u32,
    resent: bool,
    stop_sent: bool,
    prompt_read: bool,
    /// The board ended the reply, with its record or an error, so nothing more of it will come.
    ended: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ChatInfo {
    pub target: String,
    pub kernels: String,
    pub firmware: String,
    pub reset_reason: u32,
    pub reset_by_watchdog: bool,
    pub model_state: ChatModelState,
    pub model_bytes: u32,
    pub model_sha256: String,
    pub context_size: u32,
    pub context_used: u32,
    pub device_key: String,
    pub not_served_because: String,
    /// Absent from a version 2 record.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screen: Option<ScreenState>,
    /// Absent from records before version 4.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_mode: Option<TextMode>,
}

/// What the board says once a reply's prompt is read, before any text (specs/0073, DGW-13).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PromptRead {
    pub prompt_tokens: u32,
    pub context_used: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ChatLoadRecord {
    pub target: String,
    pub kernels: String,
    pub model_sha256: String,
    pub model_bytes: u32,
    pub load_microseconds: u32,
    pub context_size: u32,
    pub context_used: u32,
    pub model_bytes_in_fast_memory: u32,
    pub model_bytes_read_in_place: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChatRecord {
    pub target: String,
    pub kernels: String,
    pub model_sha256: String,
    pub prompt_tokens: u32,
    pub reply_tokens: u32,
    pub prompt_microseconds: u32,
    pub reply_microseconds: u32,
    pub tokens_per_second: f64,
    pub context_used: u32,
    pub context_size: u32,
    pub dropped_turns: u32,
    pub end: ReplyEnd,
    pub history_fnv1a: String,
}

pub fn decode_chat_info(payload: &[u8]) -> Result<ChatInfo, LinkError> {
    let mut reader = Reader::new(payload);
    let version = reader.u16()?;
    if !matches!(
        version,
        CHAT_INFO_VERSION | CHAT_INFO_VERSION_WITHOUT_TEXT_MODE | CHAT_INFO_VERSION_WITHOUT_SCREEN
    ) {
        return Err(LinkError::Record(
            "an information record of another version",
        ));
    }
    let mut info = ChatInfo {
        target: reader.name()?,
        kernels: reader.name()?,
        firmware: reader.name()?,
        reset_reason: reader.u32()?,
        reset_by_watchdog: reader.u8()? == 1,
        model_state: ChatModelState::from_code(reader.u8()?)?,
        model_bytes: reader.u32()?,
        model_sha256: reader.hex(32)?,
        context_size: reader.u32()?,
        context_used: reader.u32()?,
        device_key: reader.hex(32)?,
        not_served_because: reader.name()?,
        screen: None,
        text_mode: None,
    };
    if version >= CHAT_INFO_VERSION_WITHOUT_TEXT_MODE {
        info.screen = Some(ScreenState::from_code(reader.u8()?)?);
    }
    if version >= CHAT_INFO_VERSION {
        info.text_mode = Some(TextMode::from_code(reader.u8()?)?);
    }
    reader.finish()?;
    Ok(info)
}

pub fn decode_chat_load(payload: &[u8]) -> Result<ChatLoadRecord, LinkError> {
    let mut reader = Reader::new(payload);
    let record = ChatLoadRecord {
        target: reader.name()?,
        kernels: reader.name()?,
        model_sha256: reader.hex(32)?,
        model_bytes: reader.u32()?,
        load_microseconds: reader.u32()?,
        context_size: reader.u32()?,
        context_used: reader.u32()?,
        model_bytes_in_fast_memory: reader.u32()?,
        model_bytes_read_in_place: reader.u32()?,
    };
    reader.finish()?;
    Ok(record)
}

pub fn decode_chat_record(payload: &[u8]) -> Result<ChatRecord, LinkError> {
    let mut reader = Reader::new(payload);
    let record = ChatRecord {
        target: reader.name()?,
        kernels: reader.name()?,
        model_sha256: reader.hex(32)?,
        prompt_tokens: reader.u32()?,
        reply_tokens: reader.u32()?,
        prompt_microseconds: reader.u32()?,
        reply_microseconds: reader.u32()?,
        tokens_per_second: f64::from(reader.u32()?) / 1000.0,
        context_used: reader.u32()?,
        context_size: reader.u32()?,
        dropped_turns: reader.u32()?,
        end: ReplyEnd::from_code(reader.u8()?)?,
        history_fnv1a: format!("{:08x}", reader.u32()?),
    };
    reader.finish()?;
    Ok(record)
}

impl<T: Read + Write> Link<T> {
    /// Sends a message and streams the reply: `on_prompt` learns the prompt's size once it is
    /// read, `on_text` gets each part as it arrives, always whole UTF-8 characters, and the
    /// reply's record ends it. When `should_stop` first returns true, the board is asked to stop,
    /// and the record then says so. When the reply fails before its end, the board is told to
    /// stop, and what it still sends for this request is dropped before the next request.
    pub fn chat(
        &mut self,
        message: &[u8],
        on_prompt: impl FnMut(PromptRead),
        on_text: impl FnMut(&[u8]),
        should_stop: impl FnMut() -> bool,
    ) -> Result<ChatRecord, LinkError> {
        if message.is_empty() || message.len() > MAX_MESSAGE_BYTES {
            return Err(LinkError::MessageSize {
                size: message.len(),
            });
        }
        self.finish_abandoned_reply()?;
        let mut reply = ReplyStream {
            sequence: self.sequence.wrapping_add(1),
            resent: false,
            stop_sent: false,
            prompt_read: false,
            ended: false,
        };
        self.send_request(RequestType::Chat, reply.sequence, message)?;
        match self.stream_reply(&mut reply, message, on_prompt, on_text, should_stop) {
            Ok(record) => Ok(record),
            Err(error) if reply.ended => Err(error),
            Err(error) => Err(self.abandon_reply(&reply, error)),
        }
    }

    fn stream_reply(
        &mut self,
        reply: &mut ReplyStream,
        message: &[u8],
        mut on_prompt: impl FnMut(PromptRead),
        mut on_text: impl FnMut(&[u8]),
        mut should_stop: impl FnMut() -> bool,
    ) -> Result<ChatRecord, LinkError> {
        let mut limit = FIRST_PART_LIMIT;
        loop {
            let frame = self.read_frame(Instant::now() + limit, limit)?;
            if frame.frame_type == ERROR_TYPE {
                let error = crate::error_of_request(&frame, reply.sequence)?;
                reply.ended = true;
                if error.code == SEQUENCE_ERROR && !reply.resent {
                    reply.resent = true;
                    reply.ended = false;
                    reply.sequence = error.next_sequence;
                    self.send_request(RequestType::Chat, reply.sequence, message)?;
                    continue;
                }
                if error.code != SEQUENCE_ERROR {
                    self.sequence = reply.sequence;
                }
                return Err(LinkError::Device(error));
            }
            if frame.sequence != reply.sequence {
                continue;
            }
            if frame.frame_type != RequestType::Chat as u8 | ANSWER_BIT {
                return Err(LinkError::UnexpectedAnswer {
                    sent: RequestType::Chat as u8,
                    found: frame.frame_type,
                });
            }
            self.sequence = reply.sequence;
            limit = NEXT_PART_LIMIT;
            match frame.payload.split_first() {
                Some((&PROMPT_PART, prompt)) if !reply.prompt_read => {
                    reply.prompt_read = true;
                    let mut reader = Reader::new(prompt);
                    let read = PromptRead {
                        prompt_tokens: reader.u32()?,
                        context_used: reader.u32()?,
                    };
                    reader.finish()?;
                    on_prompt(read);
                }
                Some((&TEXT_PART, text)) if reply.prompt_read => on_text(text),
                Some((&RECORD_PART, record)) if reply.prompt_read => {
                    reply.ended = true;
                    return decode_chat_record(record);
                }
                Some((&PROMPT_PART | &TEXT_PART | &RECORD_PART, _)) => {
                    return Err(LinkError::Record("the reply's parts are out of order"));
                }
                _ => return Err(LinkError::Record("an answer part of an unknown kind")),
            }
            if !reply.stop_sent && should_stop() {
                reply.stop_sent = true;
                self.send_stop()?;
            }
        }
    }

    /// Gives up on a reply that may still be running: the board is told to stop, unless it was,
    /// and the reply is marked so its remaining frames are dropped before the next request.
    fn abandon_reply(&mut self, reply: &ReplyStream, given_up: LinkError) -> LinkError {
        self.abandoned_reply = Some(reply.sequence);
        if reply.stop_sent || matches!(given_up, LinkError::Port(_)) {
            return given_up;
        }
        match self.send_stop() {
            Ok(()) => given_up,
            // A port that takes no byte is dead, which is what the caller must act on; the reason
            // the reply was given up is kept in the message.
            Err(LinkError::Port(stop_failure)) => LinkError::Port(std::io::Error::new(
                stop_failure.kind(),
                format!("{given_up}; then the stop could not be sent: {stop_failure}"),
            )),
            Err(other) => other,
        }
    }

    /// Reads what the board still sends for an abandoned reply, up to its record or its error,
    /// and drops it, so the next request is neither swallowed by the reply nor answered by it.
    pub(crate) fn finish_abandoned_reply(&mut self) -> Result<(), LinkError> {
        let Some(sequence) = self.abandoned_reply else {
            return Ok(());
        };
        let deadline = Instant::now() + NEXT_PART_LIMIT;
        loop {
            let frame = self.read_frame(deadline, NEXT_PART_LIMIT)?;
            if frame.sequence != sequence {
                continue;
            }
            let reply_ended = frame.frame_type == ERROR_TYPE
                || (frame.frame_type == RequestType::Chat as u8 | ANSWER_BIT
                    && frame.payload.first() == Some(&RECORD_PART));
            if !reply_ended {
                continue;
            }
            self.abandoned_reply = None;
            // The board took the request unless it answered that the request was out of sequence.
            let accepted = frame.frame_type != ERROR_TYPE
                || records::decode_error(&frame.payload)?.code != SEQUENCE_ERROR;
            if accepted {
                self.sequence = sequence;
            }
            return Ok(());
        }
    }

    fn send_stop(&mut self) -> Result<(), LinkError> {
        self.transport.write_all(&[STOP_BYTE])?;
        self.transport.flush()?;
        Ok(())
    }

    /// Starts a new conversation and gives the context the system turn uses, in tokens.
    pub fn chat_reset(&mut self) -> Result<u32, LinkError> {
        let payload = self.request(RequestType::ChatReset, &[], Duration::from_secs(10))?;
        let mut reader = Reader::new(&payload);
        let used = reader.u32()?;
        reader.finish()?;
        Ok(used)
    }

    /// Uploads a signed chat model; the board erases the model it had first, so it serves
    /// nothing until this one verifies and loads (ES3C-8).
    pub fn put_chat(
        &mut self,
        model: &[u8],
        signature: &[u8; 64],
    ) -> Result<ChatLoadRecord, LinkError> {
        // Verifying 14 MB, staging it in PSRAM and starting the conversation take tens of seconds.
        decode_chat_load(&self.upload(
            model,
            signature,
            crate::ModelKind::Chat,
            Duration::from_secs(300),
        )?)
    }

    fn send_request(
        &mut self,
        request: RequestType,
        sequence: u32,
        payload: &[u8],
    ) -> Result<(), LinkError> {
        self.transport
            .write_all(&encode(request as u8, sequence, payload)?)?;
        self.transport.flush()?;
        Ok(())
    }
}
