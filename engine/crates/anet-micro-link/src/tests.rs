//! ES3-13: the link against a scripted device that answers what a test tells it to.

use super::*;
use std::collections::VecDeque;

/// Records what the host writes and answers each request with the next scripted reply, encoded
/// with the request's sequence unless the reply names its own.
struct ScriptedDevice {
    written: Vec<u8>,
    replies: VecDeque<(u8, Option<u32>, Vec<u8>)>,
    pending: VecDeque<u8>,
    parser: Parser,
    noise: Vec<u8>,
}

impl ScriptedDevice {
    fn new(replies: Vec<(u8, Option<u32>, Vec<u8>)>) -> Self {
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
            if let Some(Parsed::Frame(request)) = self.parser.push(*byte) {
                let (frame_type, sequence, payload) =
                    self.replies.pop_front().expect("a scripted reply");
                self.pending.extend(self.noise.drain(..));
                let reply =
                    frame::encode(frame_type, sequence.unwrap_or(request.sequence), &payload)
                        .expect("encodes");
                self.pending.extend(reply);
            }
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn error_payload(code: u16, next_sequence: u32) -> Vec<u8> {
    let mut bytes = code.to_le_bytes().to_vec();
    bytes.extend(next_sequence.to_le_bytes());
    bytes.push(3);
    bytes.extend_from_slice(b"why");
    bytes
}

fn load_payload() -> Vec<u8> {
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
    let mut parser = Parser::default();
    let sent: Vec<Frame> = link
        .transport
        .written
        .iter()
        .filter_map(|byte| match parser.push(*byte) {
            Some(Parsed::Frame(frame)) => Some(frame),
            _ => None,
        })
        .collect();
    let types: Vec<u8> = sent.iter().map(|frame| frame.frame_type).collect();
    assert_eq!(types, vec![2, 3, 3, 3, 4]);
    let offsets: Vec<u32> = sent[1..4]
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
    assert_eq!(sent[0].payload[0], ModelKind::Trees as u8);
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
