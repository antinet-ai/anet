//! The host side of a microcontroller's serial link (specs/0112, ES3-13). It sends the requests of
//! micro/src/link/service.h, and the chat requests of specs/0113, one at a time, and refuses any
//! answer that breaks the frame rules or answers another request. Bytes outside frames are the
//! device's log and are kept apart.

pub mod chat;
pub mod frame;
pub mod records;
pub mod states;
#[cfg(all(unix, any(test, feature = "test-support")))]
pub mod testing;

use std::io::{Read, Write};
use std::time::{Duration, Instant};

pub use chat::{ChatInfo, ChatLoadRecord, ChatRecord, PromptRead};
use frame::{ANSWER_BIT, ERROR_TYPE, Frame, Parsed, Parser, RequestType};
pub use records::{Answer, DeviceError, Info, LoadRecord, OperatorInfo};
pub use serialport::SerialPort;
pub use states::{ChatModelState, ReplyEnd, ScreenState, SlotState, TextMode};

/// The device's code for a request that is out of sequence; its answer names the next sequence.
pub(crate) const SEQUENCE_ERROR: u16 = 2;
const CHUNK_BYTES: usize = 16 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum LinkError {
    #[error("the serial port failed: {0}")]
    Port(#[from] std::io::Error),
    #[error("the serial port could not be opened: {0}")]
    Open(String),
    #[error("a payload of {size} bytes is longer than a frame holds")]
    PayloadTooLong { size: usize },
    #[error("the device sent a damaged frame: {0}")]
    Damaged(&'static str),
    #[error(
        "the device answered with a frame of type {found:#04x} to a request of type {sent:#04x}"
    )]
    UnexpectedAnswer { sent: u8, found: u8 },
    #[error("the device gave no answer within {0:?}")]
    Timeout(Duration),
    #[error("the device refused the request (code {}): {}", .0.code, .0.message)]
    Device(DeviceError),
    #[error(
        "the device sent an error for request {found} while request {expected} waited (code {}): {}",
        .error.code, .error.message
    )]
    ErrorOfAnotherRequest {
        expected: u32,
        found: u32,
        error: DeviceError,
    },
    #[error("the device's record is malformed: {0}")]
    Record(&'static str),
    #[error("the model is empty")]
    EmptyModel,
    #[error("a chat model is uploaded with put_chat, whose record is the chat firmware's")]
    ChatModelThroughPut,
    #[error("a message of {size} bytes is outside the 1 to 1024 bytes the board takes")]
    MessageSize { size: usize },
    #[error("the serial ports could not be listed: {0}")]
    ListPorts(String),
    #[error(
        "no ESP32-S3 board is plugged in over USB; plug one in, or name its port with --port (a board behind a USB serial bridge, such as an original ESP32, is always named with --port)"
    )]
    NoBoard,
    #[error("several ESP32-S3 boards are plugged in ({}); name one with --port", .0.join(", "))]
    SeveralBoards(Vec<String>),
}

/// What kind of model an upload carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    Runtime = 0,
    Trees = 1,
    Chat = 2,
}

/// What a device's information request answers: the decision firmware's record or the chat
/// firmware's, told apart by the record's version.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(untagged)]
pub enum DeviceInfo {
    Decision(Info),
    Chat(ChatInfo),
}

pub struct Link<T: Read + Write> {
    pub(crate) transport: T,
    parser: Parser,
    pub(crate) sequence: u32,
    device_log: Vec<u8>,
    /// A chat reply the engine gave up on: the board was told to stop, and what it still sends
    /// for that request is read and dropped before the next request goes out.
    pub(crate) abandoned_reply: Option<u32>,
}

impl<T: Read + Write> Link<T> {
    pub fn new(transport: T) -> Self {
        Self {
            transport,
            parser: Parser::default(),
            sequence: 0,
            device_log: Vec::new(),
            abandoned_reply: None,
        }
    }

    /// The bytes the device sent outside frames since the last call.
    pub fn take_device_log(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.device_log)
    }

    pub(crate) fn read_frame(
        &mut self,
        deadline: Instant,
        limit: Duration,
    ) -> Result<Frame, LinkError> {
        let mut byte = [0u8; 1];
        loop {
            while let Some(parsed) = self.parser.next_found() {
                match parsed {
                    Parsed::Outside(outside) => self.device_log.push(outside),
                    Parsed::Damaged(reason) => return Err(LinkError::Damaged(reason)),
                    Parsed::Frame(frame) => return Ok(frame),
                }
            }
            if Instant::now() > deadline {
                return Err(LinkError::Timeout(limit));
            }
            match self.transport.read(&mut byte) {
                Ok(0) => continue,
                Ok(_) => self.parser.push(byte[0]),
                Err(error) if error.kind() == std::io::ErrorKind::TimedOut => continue,
                Err(error) => return Err(LinkError::Port(error)),
            }
        }
    }

    pub(crate) fn exchange(
        &mut self,
        request: RequestType,
        payload: &[u8],
        limit: Duration,
    ) -> Result<Frame, LinkError> {
        self.finish_abandoned_reply()?;
        let deadline = Instant::now() + limit;
        let sequence = self.sequence.wrapping_add(1);
        self.transport
            .write_all(&frame::encode(request as u8, sequence, payload)?)?;
        self.transport.flush()?;
        loop {
            let answer = self.read_frame(deadline, limit)?;
            if answer.frame_type == ERROR_TYPE {
                let error = error_of_request(&answer, sequence)?;
                if error.code != SEQUENCE_ERROR {
                    self.sequence = sequence;
                }
                return Err(LinkError::Device(error));
            }
            // An answer to an earlier request that timed out is skipped; one to a later sequence
            // cannot exist.
            if answer.sequence != sequence {
                continue;
            }
            if answer.frame_type != request as u8 | ANSWER_BIT {
                return Err(LinkError::UnexpectedAnswer {
                    sent: request as u8,
                    found: answer.frame_type,
                });
            }
            self.sequence = sequence;
            return Ok(answer);
        }
    }

    /// Sends a request, and when the device answers that it expects another sequence (after
    /// either side restarted), sends it once more with that sequence.
    pub(crate) fn request(
        &mut self,
        request: RequestType,
        payload: &[u8],
        limit: Duration,
    ) -> Result<Vec<u8>, LinkError> {
        match self.exchange(request, payload, limit) {
            Err(LinkError::Device(error)) if error.code == SEQUENCE_ERROR => {
                self.sequence = error.next_sequence.wrapping_sub(1);
                Ok(self.exchange(request, payload, limit)?.payload)
            }
            other => Ok(other?.payload),
        }
    }

    pub fn info(&mut self) -> Result<Info, LinkError> {
        records::decode_info(&self.request(RequestType::Info, &[], Duration::from_secs(10))?)
    }

    pub fn device_info(&mut self) -> Result<DeviceInfo, LinkError> {
        let payload = self.request(RequestType::Info, &[], Duration::from_secs(10))?;
        match payload.get(..2) {
            Some([low, high])
                if matches!(
                    u16::from_le_bytes([*low, *high]),
                    chat::CHAT_INFO_VERSION
                        | chat::CHAT_INFO_VERSION_WITHOUT_TEXT_MODE
                        | chat::CHAT_INFO_VERSION_WITHOUT_SCREEN
                ) =>
            {
                Ok(DeviceInfo::Chat(chat::decode_chat_info(&payload)?))
            }
            _ => Ok(DeviceInfo::Decision(records::decode_info(&payload)?)),
        }
    }

    /// Writes a signed model into the device's inactive slot; the device verifies it and serves
    /// it, or refuses it and keeps serving the model it had.
    pub fn put(
        &mut self,
        model: &[u8],
        signature: &[u8; 64],
        kind: ModelKind,
    ) -> Result<LoadRecord, LinkError> {
        if kind == ModelKind::Chat {
            return Err(LinkError::ChatModelThroughPut);
        }
        if model.is_empty() {
            return Err(LinkError::EmptyModel);
        }
        // A board short of RAM takes smaller chunks than the 16 KiB a larger one takes, and its
        // information record says how large (specs/0133 BDG-7).
        let largest_chunk = usize::try_from(self.info()?.largest_chunk).unwrap_or(usize::MAX);
        if largest_chunk == 0 {
            return Err(LinkError::Record(
                "the board takes upload chunks of no bytes",
            ));
        }
        let chunk_bytes = CHUNK_BYTES.min(largest_chunk);
        records::decode_load(&self.upload_in_chunks(
            model,
            signature,
            kind,
            Duration::from_secs(120),
            chunk_bytes,
        )?)
    }

    /// Sends an upload's begin, 16 KiB chunks and end, and gives the end's answer.
    pub(crate) fn upload(
        &mut self,
        model: &[u8],
        signature: &[u8; 64],
        kind: ModelKind,
        end_limit: Duration,
    ) -> Result<Vec<u8>, LinkError> {
        self.upload_in_chunks(model, signature, kind, end_limit, CHUNK_BYTES)
    }

    /// Sends an upload's begin, chunks of `chunk_bytes` and end, and gives the end's answer.
    fn upload_in_chunks(
        &mut self,
        model: &[u8],
        signature: &[u8; 64],
        kind: ModelKind,
        end_limit: Duration,
        chunk_bytes: usize,
    ) -> Result<Vec<u8>, LinkError> {
        if model.is_empty() {
            return Err(LinkError::EmptyModel);
        }
        let size = u32::try_from(model.len())
            .map_err(|_| LinkError::PayloadTooLong { size: model.len() })?;
        let mut begin = vec![kind as u8, 0, 0, 0];
        begin.extend_from_slice(&size.to_le_bytes());
        begin.extend_from_slice(signature);
        // Erasing a slot of several megabytes takes tens of seconds.
        self.request(RequestType::PutBegin, &begin, Duration::from_secs(180))?;
        for (index, chunk) in model.chunks(chunk_bytes).enumerate() {
            let offset = (index * chunk_bytes) as u32;
            let mut payload = offset.to_le_bytes().to_vec();
            payload.extend_from_slice(chunk);
            self.request(RequestType::PutChunk, &payload, Duration::from_secs(30))?;
        }
        self.request(RequestType::PutEnd, &[], end_limit)
    }

    pub fn infer(&mut self, input: &[u8]) -> Result<Answer, LinkError> {
        records::decode_answer(&self.request(RequestType::Infer, input, Duration::from_secs(60))?)
    }

    pub fn rollback(&mut self) -> Result<LoadRecord, LinkError> {
        records::decode_load(&self.request(RequestType::Rollback, &[], Duration::from_secs(120))?)
    }
}

/// The device's error in `frame`, refused when it answers a request other than `sequence`.
pub(crate) fn error_of_request(frame: &Frame, sequence: u32) -> Result<DeviceError, LinkError> {
    let error = records::decode_error(&frame.payload)?;
    if frame.sequence != sequence {
        return Err(LinkError::ErrorOfAnotherRequest {
            expected: sequence,
            found: frame.sequence,
            error,
        });
    }
    Ok(error)
}

/// Espressif's USB serial and JTAG unit, which every ESP32-S3 board answers on.
const ESPRESSIF_USB_VENDOR: u16 = 0x303A;
const ESP32S3_USB_SERIAL_JTAG: u16 = 0x1001;
/// ST's on-board debugger, whose virtual serial port reaches the STM32 on Nucleo and Discovery
/// boards (specs/0133 BDG-8): ST-LINK/V2-1, and ST-LINK/V3 in its four USB configurations.
const ST_USB_VENDOR: u16 = 0x0483;
const ST_LINK_SERIAL_PRODUCTS: [u16; 5] = [0x374B, 0x374E, 0x374F, 0x3753, 0x3754];

/// Whether a USB serial port is one the link firmware answers on.
fn is_board_port(usb: &serialport::UsbPortInfo) -> bool {
    (usb.vid == ESPRESSIF_USB_VENDOR && usb.pid == ESP32S3_USB_SERIAL_JTAG)
        || (usb.vid == ST_USB_VENDOR && ST_LINK_SERIAL_PRODUCTS.contains(&usb.pid))
}

/// The serial port of the one board plugged in over USB, an ESP32-S3 or an STM32 behind its
/// ST-LINK, found by its USB vendor and product IDs. With none or several plugged in, the caller
/// must name the port, since picking one would talk to a board nobody chose.
pub fn find_board() -> Result<String, LinkError> {
    pick_board(
        serialport::available_ports().map_err(|error| LinkError::ListPorts(error.to_string()))?,
    )
}

/// The one board among `ports`, as `find_board` chooses it.
fn pick_board(ports: Vec<serialport::SerialPortInfo>) -> Result<String, LinkError> {
    let mut boards: Vec<String> = ports
        .into_iter()
        .filter(|port| {
            matches!(&port.port_type, serialport::SerialPortType::UsbPort(usb) if is_board_port(usb))
        })
        .map(|port| port.port_name)
        // macOS lists each device twice; its call-out device (/dev/cu.*) is the one to open.
        .filter(|name| !name.starts_with("/dev/tty."))
        .collect();
    boards.sort();
    boards.dedup();
    match boards.len() {
        0 => Err(LinkError::NoBoard),
        1 => Ok(boards.remove(0)),
        _ => Err(LinkError::SeveralBoards(boards)),
    }
}

/// Opens the serial port at `path` and no other device, leaving the chip running. On a USB serial
/// and JTAG unit, RTS asserted with DTR released resets the chip, and the system asserts both
/// when a port opens; RTS is released first so that pair never occurs, then DTR.
pub fn open_serial(path: &str) -> Result<Box<dyn serialport::SerialPort>, LinkError> {
    let opened = |error: serialport::Error| LinkError::Open(format!("{path}: {error}"));
    let mut port = serialport::new(path, 115_200)
        .timeout(Duration::from_millis(200))
        .open()
        .map_err(opened)?;
    port.write_request_to_send(false).map_err(opened)?;
    port.write_data_terminal_ready(false).map_err(opened)?;
    Ok(port)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod board_tests;

#[cfg(test)]
mod lifecycle_tests;
