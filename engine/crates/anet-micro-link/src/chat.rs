//! Chat with the ESP32-S3 chat firmware (specs/0113, ES3C-5, ES3C-6 and ES3C-12): its records,
//! decoded strictly as in micro/targets/esp32s3/chat/link/chat_link.h, and the requests that send
//! a message, stream its reply and start a new conversation.

use std::io::{Read, Write};
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::frame::{ANSWER_BIT, ERROR_TYPE, RequestType, encode};
use crate::records::{self, Reader};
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ChatInfo {
    pub target: String,
    pub kernels: String,
    pub firmware: String,
    pub reset_reason: u32,
    pub reset_by_watchdog: bool,
    pub model_state: &'static str,
    pub model_bytes: u32,
    pub model_sha256: String,
    pub context_size: u32,
    pub context_used: u32,
    pub device_key: String,
    pub not_served_because: String,
    /// "none built in", "working", "absent" or "failed"; absent from a version 2 record.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screen: Option<&'static str>,
    /// "none" (no model served), "chat" (turns of a conversation) or "completion" (each message
    /// is the start of a new text); absent from records before version 4.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_mode: Option<&'static str>,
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
    pub end: &'static str,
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
        model_state: match reader.u8()? {
            0 => "none",
            1 => "served",
            2 => "refused",
            3 => "upload in progress",
            _ => return Err(LinkError::Record("an unknown model state")),
        },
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
        info.screen = Some(match reader.u8()? {
            0 => "none built in",
            1 => "working",
            2 => "absent",
            3 => "failed",
            _ => return Err(LinkError::Record("an unknown screen state")),
        });
    }
    if version >= CHAT_INFO_VERSION {
        info.text_mode = Some(match reader.u8()? {
            0 => "none",
            1 => "chat",
            2 => "completion",
            _ => return Err(LinkError::Record("an unknown text mode")),
        });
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
        end: match reader.u8()? {
            0 => "end of turn",
            1 => "reply token limit",
            2 => "full context",
            3 => "stop request",
            _ => return Err(LinkError::Record("an unknown reply end")),
        },
        history_fnv1a: format!("{:08x}", reader.u32()?),
    };
    reader.finish()?;
    Ok(record)
}

impl<T: Read + Write> Link<T> {
    /// Sends a message and streams the reply: `on_prompt` learns the prompt's size once it is
    /// read, `on_text` gets each part as it arrives, always whole UTF-8 characters, and the
    /// reply's record ends it. When `should_stop` first returns true, the board is asked to stop,
    /// and the record then says so.
    pub fn chat(
        &mut self,
        message: &[u8],
        mut on_prompt: impl FnMut(PromptRead),
        mut on_text: impl FnMut(&[u8]),
        mut should_stop: impl FnMut() -> bool,
    ) -> Result<ChatRecord, LinkError> {
        if message.is_empty() || message.len() > MAX_MESSAGE_BYTES {
            return Err(LinkError::MessageSize {
                size: message.len(),
            });
        }
        let mut sequence = self.sequence.wrapping_add(1);
        self.send_request(RequestType::Chat, sequence, message)?;
        let mut resent = false;
        let mut stop_sent = false;
        let mut prompt_read = false;
        let mut limit = FIRST_PART_LIMIT;
        loop {
            let frame = self.read_frame(Instant::now() + limit, limit)?;
            if frame.sequence != sequence && frame.frame_type != ERROR_TYPE {
                continue;
            }
            if frame.frame_type == ERROR_TYPE {
                let error = records::decode_error(&frame.payload)?;
                if error.code == SEQUENCE_ERROR && !resent {
                    resent = true;
                    sequence = error.next_sequence;
                    self.send_request(RequestType::Chat, sequence, message)?;
                    continue;
                }
                if error.code != SEQUENCE_ERROR {
                    self.sequence = sequence;
                }
                return Err(LinkError::Device(error));
            }
            if frame.frame_type != RequestType::Chat as u8 | ANSWER_BIT {
                return Err(LinkError::UnexpectedAnswer {
                    sent: RequestType::Chat as u8,
                    found: frame.frame_type,
                });
            }
            self.sequence = sequence;
            limit = NEXT_PART_LIMIT;
            match frame.payload.split_first() {
                Some((&PROMPT_PART, prompt)) if !prompt_read => {
                    prompt_read = true;
                    let mut reader = Reader::new(prompt);
                    let read = PromptRead {
                        prompt_tokens: reader.u32()?,
                        context_used: reader.u32()?,
                    };
                    reader.finish()?;
                    on_prompt(read);
                }
                Some((&TEXT_PART, text)) if prompt_read => on_text(text),
                Some((&RECORD_PART, record)) if prompt_read => return decode_chat_record(record),
                Some((&PROMPT_PART | &TEXT_PART | &RECORD_PART, _)) => {
                    return Err(LinkError::Record("the reply's parts are out of order"));
                }
                _ => return Err(LinkError::Record("an answer part of an unknown kind")),
            }
            if !stop_sent && should_stop() {
                stop_sent = true;
                self.transport.write_all(&[STOP_BYTE])?;
                self.transport.flush()?;
            }
        }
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
