//! ES3-13: the link against a scripted device that answers what a test tells it to.

use super::*;
use std::collections::VecDeque;

/// One frame a scripted device answers with: type, its own sequence or the request's, payload.
pub(crate) type Scripted = (u8, Option<u32>, Vec<u8>);

/// Records what the host writes and answers each request with the next scripted reply, encoded
/// with the request's sequence unless the reply names its own. A streamed reply is several frames.
pub(crate) struct ScriptedDevice {
    pub(crate) written: Vec<u8>,
    replies: VecDeque<Vec<Scripted>>,
    pending: VecDeque<u8>,
    parser: Parser,
    noise: Vec<u8>,
}

impl ScriptedDevice {
    pub(crate) fn new(replies: Vec<Scripted>) -> Self {
        Self::streaming(replies.into_iter().map(|reply| vec![reply]).collect())
    }

    pub(crate) fn streaming(replies: Vec<Vec<Scripted>>) -> Self {
        Self {
            written: Vec::new(),
            replies: replies.into(),
            pending: VecDeque::new(),
            parser: Parser::default(),
            noise: b"device log\n".to_vec(),
        }
    }
}

impl Read for ScriptedDevice {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        match self.pending.pop_front() {
            Some(byte) => {
                buffer[0] = byte;
                Ok(1)
            }
            None => Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "nothing")),
        }
    }
}

impl Write for ScriptedDevice {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.written.extend_from_slice(bytes);
        for byte in bytes {
            self.parser.push(*byte);
            while let Some(parsed) = self.parser.next_found() {
                let Parsed::Frame(request) = parsed else {
                    continue;
                };
                let frames = self.replies.pop_front().expect("a scripted reply");
                self.pending.extend(self.noise.drain(..));
                for (frame_type, sequence, payload) in frames {
                    let reply =
                        frame::encode(frame_type, sequence.unwrap_or(request.sequence), &payload)
                            .expect("encodes");
                    self.pending.extend(reply);
                }
            }
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The frames in what the host wrote.
pub(crate) fn sent_frames(written: &[u8]) -> Vec<Frame> {
    let mut parser = Parser::default();
    let mut frames = Vec::new();
    for byte in written {
        parser.push(*byte);
        while let Some(parsed) = parser.next_found() {
            if let Parsed::Frame(frame) = parsed {
                frames.push(frame);
            }
        }
    }
    frames
}

pub(crate) fn error_payload(code: u16, next_sequence: u32) -> Vec<u8> {
    let mut bytes = code.to_le_bytes().to_vec();
    bytes.extend(next_sequence.to_le_bytes());
    bytes.push(3);
    bytes.extend_from_slice(b"why");
    bytes
}

pub(crate) fn load_payload() -> Vec<u8> {
    let mut bytes = vec![7];
    bytes.extend_from_slice(b"esp32s3");
    bytes.push(6);
    bytes.extend_from_slice(b"esp_nn");
    bytes.extend([1, 1, 1, 2]);
    bytes.extend([0x11; 32]);
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(1500u32.to_le_bytes());
    bytes.extend(7824u32.to_le_bytes());
    bytes
}

#[test]
fn a_request_out_of_sequence_is_sent_again_with_the_devices_sequence() {
    let device = ScriptedDevice::new(vec![
        (ERROR_TYPE, None, error_payload(SEQUENCE_ERROR, 41)),
        (
            RequestType::Rollback as u8 | ANSWER_BIT,
            Some(41),
            load_payload(),
        ),
    ]);
    let mut link = Link::new(device);
    let record = link.rollback().expect("rollback after resync");
    assert_eq!(
        (record.slot, record.kind, record.arena),
        (1, "trees", "none")
    );
    assert_eq!(link.sequence, 41);
    assert_eq!(link.take_device_log(), b"device log\n");
}

#[test]
fn a_refusal_is_a_typed_error_and_the_sequence_moves_on() {
    let device = ScriptedDevice::new(vec![(ERROR_TYPE, None, error_payload(7, 2))]);
    let mut link = Link::new(device);
    match link.rollback() {
        Err(LinkError::Device(error)) => assert_eq!(error.code, 7),
        other => panic!("expected the device's refusal, got {other:?}"),
    }
    assert_eq!(link.sequence, 1);
}

#[test]
fn an_answer_of_another_type_is_refused() {
    let device = ScriptedDevice::new(vec![(RequestType::Info as u8 | ANSWER_BIT, None, vec![])]);
    let mut link = Link::new(device);
    assert!(matches!(
        link.rollback(),
        Err(LinkError::UnexpectedAnswer { .. })
    ));
}

#[test]
fn an_upload_sends_begin_chunks_and_end_in_order() {
    let model = vec![5u8; 40 * 1024];
    let device = ScriptedDevice::new(vec![
        (
            RequestType::Info as u8 | ANSWER_BIT,
            None,
            super::board_tests::decision_info(1, 36 * 1024 - 4),
        ),
        (RequestType::PutBegin as u8 | ANSWER_BIT, None, vec![1]),
        (RequestType::PutChunk as u8 | ANSWER_BIT, None, vec![0; 4]),
        (RequestType::PutChunk as u8 | ANSWER_BIT, None, vec![0; 4]),
        (RequestType::PutChunk as u8 | ANSWER_BIT, None, vec![0; 4]),
        (RequestType::PutEnd as u8 | ANSWER_BIT, None, load_payload()),
    ]);
    let mut link = Link::new(device);
    let record = link
        .put(&model, &[9u8; 64], ModelKind::Trees)
        .expect("upload");
    assert_eq!(record.model_bytes, 7824);
    let sent = sent_frames(&link.transport.written);
    let types: Vec<u8> = sent.iter().map(|frame| frame.frame_type).collect();
    assert_eq!(types, vec![1, 2, 3, 3, 3, 4]);
    let offsets: Vec<u32> = sent[2..5]
        .iter()
        .map(|frame| {
            u32::from_le_bytes([
                frame.payload[0],
                frame.payload[1],
                frame.payload[2],
                frame.payload[3],
            ])
        })
        .collect();
    assert_eq!(offsets, vec![0, 16 * 1024, 32 * 1024]);
    assert_eq!(sent[1].payload[0], ModelKind::Trees as u8);
}

#[test]
fn an_empty_model_is_refused_before_anything_is_sent() {
    let mut link = Link::new(ScriptedDevice::new(vec![]));
    assert!(matches!(
        link.put(&[], &[0; 64], ModelKind::Runtime),
        Err(LinkError::EmptyModel)
    ));
    assert!(link.transport.written.is_empty());
}

fn name_bytes(bytes: &mut Vec<u8>, text: &str) {
    bytes.push(text.len() as u8);
    bytes.extend_from_slice(text.as_bytes());
}

pub(crate) fn chat_part(text: &str) -> Scripted {
    let mut payload = vec![0];
    payload.extend_from_slice(text.as_bytes());
    (RequestType::Chat as u8 | ANSWER_BIT, None, payload)
}

pub(crate) fn chat_prompt() -> Scripted {
    let mut payload = vec![2];
    payload.extend(40u32.to_le_bytes());
    payload.extend(61u32.to_le_bytes());
    (RequestType::Chat as u8 | ANSWER_BIT, None, payload)
}

pub(crate) fn chat_record(end: u8) -> Scripted {
    let mut payload = vec![1];
    name_bytes(&mut payload, "esp32s3");
    name_bytes(&mut payload, "anet-chat esp32s3 simd, two cores");
    payload.extend([0x22; 32]);
    for value in [40u32, 9, 3_000_000, 3_500_000, 2_571, 81, 512, 0] {
        payload.extend(value.to_le_bytes());
    }
    payload.push(end);
    payload.extend(0x93db_9cd8u32.to_le_bytes());
    (RequestType::Chat as u8 | ANSWER_BIT, None, payload)
}

#[test]
fn a_reply_streams_its_parts_then_its_record() {
    let device = ScriptedDevice::streaming(vec![vec![
        chat_prompt(),
        chat_part("The capital "),
        chat_part("is Berlin."),
        chat_record(0),
    ]]);
    let mut link = Link::new(device);
    let mut parts = Vec::new();
    let mut prompts = Vec::new();
    let record = link
        .chat(
            b"Capital of Germany?",
            |read| prompts.push(read),
            |text| parts.push(text.to_vec()),
            || false,
        )
        .expect("a reply");
    assert_eq!(
        prompts,
        vec![PromptRead {
            prompt_tokens: 40,
            context_used: 61
        }]
    );
    assert_eq!(
        parts,
        vec![b"The capital ".to_vec(), b"is Berlin.".to_vec()]
    );
    assert_eq!((record.prompt_tokens, record.reply_tokens), (40, 9));
    assert_eq!(record.end, ReplyEnd::EndOfTurn);
    assert_eq!(record.history_fnv1a, "93db9cd8");
    assert!((record.tokens_per_second - 2.571).abs() < 1e-9);
    assert_eq!(link.sequence, 1);
}

#[test]
fn a_stop_is_one_byte_sent_once() {
    let device = ScriptedDevice::streaming(vec![vec![
        chat_prompt(),
        chat_part("Once"),
        chat_part(" upon"),
        chat_record(3),
    ]]);
    let mut link = Link::new(device);
    let record = link
        .chat(b"A story", |_| {}, |_| {}, || true)
        .expect("a reply");
    assert_eq!(record.end, ReplyEnd::StopRequest);
    let stops = link
        .transport
        .written
        .iter()
        .filter(|byte| **byte == 0x03)
        .count();
    assert_eq!(stops, 1);
}

#[test]
fn a_refusal_during_a_reply_is_the_devices_error() {
    let device = ScriptedDevice::streaming(vec![vec![
        chat_prompt(),
        chat_part("Hel"),
        (ERROR_TYPE, None, error_payload(10, 2)),
    ]]);
    let mut link = Link::new(device);
    match link.chat(b"Hi", |_| {}, |_| {}, || false) {
        Err(LinkError::Device(error)) => assert_eq!(error.code, 10),
        other => panic!("expected the device's refusal, got {other:?}"),
    }
}

#[test]
fn a_message_outside_the_boards_limits_is_refused_before_sending() {
    let mut link = Link::new(ScriptedDevice::new(vec![]));
    assert!(matches!(
        link.chat(&[], |_| {}, |_| {}, || false),
        Err(LinkError::MessageSize { size: 0 })
    ));
    assert!(matches!(
        link.chat(&[b'a'; 1025], |_| {}, |_| {}, || false),
        Err(LinkError::MessageSize { size: 1025 })
    ));
    assert!(matches!(
        link.put(&[1], &[0; 64], ModelKind::Chat),
        Err(LinkError::ChatModelThroughPut)
    ));
    assert!(link.transport.written.is_empty());
}

fn chat_info_payload(version: u16, trailing: &[u8]) -> Vec<u8> {
    let mut payload = version.to_le_bytes().to_vec();
    name_bytes(&mut payload, "esp32s3");
    name_bytes(&mut payload, "anet-chat esp32s3 simd, two cores");
    name_bytes(
        &mut payload,
        "anet-micro esp32s3 chat firmware (specs/0113)",
    );
    payload.extend(3u32.to_le_bytes());
    payload.extend([0, 2]);
    payload.extend(14_488_320u32.to_le_bytes());
    payload.extend([0x33; 32]);
    payload.extend(0u32.to_le_bytes());
    payload.extend(0u32.to_le_bytes());
    payload.extend([0x44; 32]);
    name_bytes(&mut payload, "the model's signature does not verify");
    payload.extend(trailing);
    payload
}

fn chat_device_info(payload: Vec<u8>) -> Result<ChatInfo, LinkError> {
    let device = ScriptedDevice::new(vec![(RequestType::Info as u8 | ANSWER_BIT, None, payload)]);
    match Link::new(device).device_info()? {
        DeviceInfo::Chat(info) => Ok(info),
        other => panic!("expected the chat firmware's record, got {other:?}"),
    }
}

#[test]
fn the_chat_firmwares_information_is_told_apart_by_version() {
    let info = chat_device_info(chat_info_payload(2, &[])).expect("decodes");
    assert_eq!(info.model_state, ChatModelState::Refused);
    assert_eq!(
        info.not_served_because,
        "the model's signature does not verify"
    );
    assert_eq!(info.screen, None);
}

#[test]
fn the_screen_state_is_read_from_version_3() {
    for (byte, state) in [
        (0, ScreenState::NoneBuiltIn),
        (1, ScreenState::Working),
        (2, ScreenState::Absent),
        (3, ScreenState::Failed),
    ] {
        let info = chat_device_info(chat_info_payload(3, &[byte])).expect("decodes");
        assert_eq!(info.screen, Some(state));
        assert_eq!(info.text_mode, None);
    }
    assert!(matches!(
        chat_device_info(chat_info_payload(3, &[4])),
        Err(LinkError::Record("an unknown screen state"))
    ));
    assert!(matches!(
        chat_device_info(chat_info_payload(3, &[])),
        Err(LinkError::Record(_))
    ));
    assert!(matches!(
        chat_device_info(chat_info_payload(2, &[1])),
        Err(LinkError::Record(_))
    ));
}

#[test]
fn the_text_mode_is_read_from_version_4() {
    for (byte, mode) in [
        (0, TextMode::None),
        (1, TextMode::Chat),
        (2, TextMode::Completion),
    ] {
        let info = chat_device_info(chat_info_payload(4, &[0, byte])).expect("decodes");
        assert_eq!(info.screen, Some(ScreenState::NoneBuiltIn));
        assert_eq!(info.text_mode, Some(mode));
    }
    assert!(matches!(
        chat_device_info(chat_info_payload(4, &[0, 3])),
        Err(LinkError::Record("an unknown text mode"))
    ));
    assert!(matches!(
        chat_device_info(chat_info_payload(4, &[0])),
        Err(LinkError::Record(_))
    ));
}

#[test]
fn text_before_the_prompt_part_is_refused() {
    let device = ScriptedDevice::streaming(vec![vec![chat_part("Hi"), chat_record(0)]]);
    let mut link = Link::new(device);
    assert!(matches!(
        link.chat(b"Hi", |_| {}, |_| {}, || false),
        Err(LinkError::Record("the reply's parts are out of order"))
    ));
}

pub(crate) fn usb_port(name: &str, vid: u16, pid: u16) -> serialport::SerialPortInfo {
    serialport::SerialPortInfo {
        port_name: name.to_string(),
        port_type: serialport::SerialPortType::UsbPort(serialport::UsbPortInfo {
            vid,
            pid,
            serial_number: None,
            manufacturer: None,
            product: None,
        }),
    }
}

#[test]
fn the_one_board_is_found_and_none_or_several_are_named() {
    let board = || usb_port("/dev/cu.usbmodem101", 0x303A, 0x1001);
    let other = usb_port("/dev/cu.usbserial-1", 0x1A86, 0x7523);
    assert_eq!(
        pick_board(vec![
            board(),
            usb_port("/dev/tty.usbmodem101", 0x303A, 0x1001),
            other.clone(),
        ])
        .expect("one board"),
        "/dev/cu.usbmodem101"
    );
    assert!(matches!(pick_board(vec![other]), Err(LinkError::NoBoard)));
    match pick_board(vec![
        board(),
        usb_port("/dev/cu.usbmodem201", 0x303A, 0x1001),
    ]) {
        Err(LinkError::SeveralBoards(ports)) => {
            assert_eq!(ports, vec!["/dev/cu.usbmodem101", "/dev/cu.usbmodem201"]);
        }
        other => panic!("expected several boards, got {other:?}"),
    }
}
