//! What the service and its worker say to each other (specs/0028, WRK-7).
//! Nothing here does I/O beyond a `Read` or a `Write` it is given, so the
//! decoder can be fuzzed on bytes alone.
//!
//! A packet is a JSON body followed by any number of binary parts (media,
//! vectors). It travels as frames of at most 64 KiB, each with the request
//! number, a kind and the payload length, checked before the payload is
//! read.

use anet_explain::chat::{CompletionRequest, MediaItem, MediaKind, Message};
use anet_explain::errors::{MediaKindName, Refusal};
use anet_explain::sampler_config::SamplerConfig;
use anet_trust::Sha256Digest;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::num::NonZeroU32;

pub const PROTOCOL_VERSION: u32 = 1;
pub const FRAME_HEADER_BYTES: usize = 16;
pub const MAX_FRAME_BYTES: usize = 64 * 1024;
pub const MAX_FRAME_PAYLOAD_BYTES: usize = MAX_FRAME_BYTES - FRAME_HEADER_BYTES;

const RGB_BYTES_PER_PIXEL: u64 = 3;
const BYTES_PER_SAMPLE: usize = std::mem::size_of::<f32>();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum FrameKind {
    /// More of the same part follows.
    Continues = 0,
    /// The part ends with this frame and another part follows.
    EndsPart = 1,
    /// The part and the packet end with this frame.
    EndsPacket = 2,
}

impl FrameKind {
    fn from_byte(byte: u8) -> Result<Self, ProtocolError> {
        match byte {
            0 => Ok(Self::Continues),
            1 => Ok(Self::EndsPart),
            2 => Ok(Self::EndsPacket),
            other => Err(ProtocolError::UnknownFrameKind(other)),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ProtocolError {
    #[error("The channel closed")]
    Closed,
    #[error("The channel failed: {0}")]
    Io(#[source] io::Error),
    #[error("A frame has kind {0}, which no frame may have")]
    UnknownFrameKind(u8),
    #[error("A frame's reserved bytes are not zero")]
    ReservedBytesSet,
    #[error("A frame states a payload of {bytes} bytes; the most is {MAX_FRAME_PAYLOAD_BYTES}")]
    FrameTooLarge { bytes: u32 },
    #[error("A frame that continues its part carries no payload")]
    EmptyContinuation,
    #[error("A packet for request {expected} was interrupted by a frame for request {found}")]
    RequestChanged { expected: u64, found: u64 },
    #[error("A packet exceeds {limit} bytes")]
    PacketTooLarge { limit: u64 },
    #[error("A packet has more than {limit} parts")]
    TooManyParts { limit: usize },
    #[error("A message is not valid JSON of the expected shape: {0}")]
    Json(#[source] serde_json::Error),
    #[error("A message does not fit its binary parts: {0}")]
    Parts(String),
    #[error("The other side speaks protocol version {found}; this side speaks {PROTOCOL_VERSION}")]
    Version { found: u32 },
}

/// The most a reader accepts in one packet.
#[derive(Clone, Copy, Debug)]
pub struct PacketLimits {
    pub max_bytes: u64,
    pub max_parts: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packet {
    pub request: u64,
    pub body: Vec<u8>,
    pub blobs: Vec<Vec<u8>>,
}

impl Packet {
    pub fn message<M: Serialize>(
        request: u64,
        message: &M,
        blobs: Vec<Vec<u8>>,
    ) -> Result<Self, ProtocolError> {
        Ok(Self {
            request,
            body: serde_json::to_vec(message).map_err(ProtocolError::Json)?,
            blobs,
        })
    }

    pub fn parse<'packet, M: Deserialize<'packet>>(&'packet self) -> Result<M, ProtocolError> {
        serde_json::from_slice(&self.body).map_err(ProtocolError::Json)
    }

    /// The packet as the frames that carry it.
    pub fn encode(&self) -> Vec<u8> {
        let parts = std::iter::once(&self.body).chain(self.blobs.iter());
        let part_count = 1 + self.blobs.len();
        let mut encoded = Vec::new();
        for (index, part) in parts.enumerate() {
            let ending = if index + 1 == part_count {
                FrameKind::EndsPacket
            } else {
                FrameKind::EndsPart
            };
            let mut chunks = part.chunks(MAX_FRAME_PAYLOAD_BYTES).peekable();
            if chunks.peek().is_none() {
                encode_frame(&mut encoded, self.request, ending, &[]);
            }
            while let Some(chunk) = chunks.next() {
                let kind = if chunks.peek().is_some() {
                    FrameKind::Continues
                } else {
                    ending
                };
                encode_frame(&mut encoded, self.request, kind, chunk);
            }
        }
        encoded
    }
}

fn encode_frame(encoded: &mut Vec<u8>, request: u64, kind: FrameKind, payload: &[u8]) {
    let length = u32::try_from(payload.len()).expect("a frame's payload is at most 64 KiB");
    encoded.extend_from_slice(&request.to_le_bytes());
    encoded.push(kind as u8);
    encoded.extend_from_slice(&[0; 3]);
    encoded.extend_from_slice(&length.to_le_bytes());
    encoded.extend_from_slice(payload);
}

pub fn write_packet(writer: &mut impl Write, packet: &Packet) -> io::Result<()> {
    writer.write_all(&packet.encode())?;
    writer.flush()
}

/// Reads one whole packet. An end of the channel before the first byte of
/// a packet is `Closed`; anywhere else it is an error of the channel.
pub fn read_packet(reader: &mut impl Read, limits: &PacketLimits) -> Result<Packet, ProtocolError> {
    let mut request = None;
    let mut parts: Vec<Vec<u8>> = Vec::new();
    let mut current = Vec::new();
    let mut total_bytes = 0u64;
    loop {
        let mut header = [0u8; FRAME_HEADER_BYTES];
        let at_packet_start = request.is_none();
        match read_exact_or_end(reader, &mut header)? {
            ReadOutcome::Filled => {}
            ReadOutcome::EndBeforeAnyByte if at_packet_start => return Err(ProtocolError::Closed),
            ReadOutcome::EndBeforeAnyByte => {
                return Err(ProtocolError::Io(io::ErrorKind::UnexpectedEof.into()));
            }
        }
        let frame_request = u64::from_le_bytes(header[0..8].try_into().expect("eight bytes"));
        let kind = FrameKind::from_byte(header[8])?;
        if header[9..12] != [0; 3] {
            return Err(ProtocolError::ReservedBytesSet);
        }
        let length = u32::from_le_bytes(header[12..16].try_into().expect("four bytes"));
        if length as usize > MAX_FRAME_PAYLOAD_BYTES {
            return Err(ProtocolError::FrameTooLarge { bytes: length });
        }
        if length == 0 && kind == FrameKind::Continues {
            return Err(ProtocolError::EmptyContinuation);
        }
        match request {
            None => request = Some(frame_request),
            Some(expected) if expected != frame_request => {
                return Err(ProtocolError::RequestChanged {
                    expected,
                    found: frame_request,
                });
            }
            Some(_) => {}
        }
        total_bytes = total_bytes.saturating_add(u64::from(length));
        if total_bytes > limits.max_bytes {
            return Err(ProtocolError::PacketTooLarge {
                limit: limits.max_bytes,
            });
        }
        let start = current.len();
        current.resize(start + length as usize, 0);
        reader
            .read_exact(&mut current[start..])
            .map_err(ProtocolError::Io)?;
        if kind == FrameKind::Continues {
            continue;
        }
        if parts.len() >= limits.max_parts {
            return Err(ProtocolError::TooManyParts {
                limit: limits.max_parts,
            });
        }
        parts.push(std::mem::take(&mut current));
        if kind == FrameKind::EndsPacket {
            let mut parts = parts.into_iter();
            let body = parts
                .next()
                .expect("a packet that ended has its first part");
            return Ok(Packet {
                request: frame_request,
                body,
                blobs: parts.collect(),
            });
        }
    }
}

enum ReadOutcome {
    Filled,
    EndBeforeAnyByte,
}

fn read_exact_or_end(
    reader: &mut impl Read,
    buffer: &mut [u8],
) -> Result<ReadOutcome, ProtocolError> {
    let mut filled = 0;
    while filled < buffer.len() {
        match reader.read(&mut buffer[filled..]) {
            Ok(0) if filled == 0 => return Ok(ReadOutcome::EndBeforeAnyByte),
            Ok(0) => return Err(ProtocolError::Io(io::ErrorKind::UnexpectedEof.into())),
            Ok(count) => filled += count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(ProtocolError::Io(error)),
        }
    }
    Ok(ReadOutcome::Filled)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireIdentity {
    pub process_id: u32,
    pub creation_stamp: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "device", rename_all = "snake_case", deny_unknown_fields)]
pub enum WireDevice {
    Cpu { repack: bool },
    Gpu,
}

/// How a verified file reaches the worker (WRK-5).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WireFile {
    /// The descriptor at this position among those sent with the packet.
    Descriptor { index: u32 },
    /// A handle the service duplicated into the worker, with the stored
    /// path for messages and for a loader that takes no handle.
    Handle { value: u64, path: String },
    /// The verified path, on a platform whose store gives no guard.
    Path { path: String },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireProjector {
    pub file: WireFile,
    pub digest: Sha256Digest,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WireMedia {
    Image {
        width: u32,
        height: u32,
        sha256: String,
    },
    Audio {
        sample_rate: u32,
        sha256: String,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireCompletion {
    pub system_prompt: Option<String>,
    pub history: Vec<Message>,
    pub user_message: String,
    pub media: Vec<WireMedia>,
    pub sampler: SamplerConfig,
    pub max_response_tokens: Option<NonZeroU32>,
    pub template_variables: Option<HashMap<String, bool>>,
    pub fresh_context: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "refusal", rename_all = "snake_case", deny_unknown_fields)]
pub enum WireRefusal {
    ControlTokenInContent,
    MediaNotSupported,
    ImageNotSupported,
    AudioNotSupported,
    AudioSampleRate { found: u32, required: u32 },
    MediaMarkerInContent,
}

impl From<Refusal> for WireRefusal {
    fn from(refusal: Refusal) -> Self {
        match refusal {
            Refusal::ControlTokenInContent => Self::ControlTokenInContent,
            Refusal::MediaNotSupported => Self::MediaNotSupported,
            Refusal::MediaKindNotSupported {
                kind: MediaKindName::Image,
            } => Self::ImageNotSupported,
            Refusal::MediaKindNotSupported {
                kind: MediaKindName::Audio,
            } => Self::AudioNotSupported,
            Refusal::AudioSampleRate { found, required } => {
                Self::AudioSampleRate { found, required }
            }
            Refusal::MediaMarkerInContent => Self::MediaMarkerInContent,
        }
    }
}

impl From<WireRefusal> for Refusal {
    fn from(refusal: WireRefusal) -> Self {
        match refusal {
            WireRefusal::ControlTokenInContent => Self::ControlTokenInContent,
            WireRefusal::MediaNotSupported => Self::MediaNotSupported,
            WireRefusal::ImageNotSupported => Self::MediaKindNotSupported {
                kind: MediaKindName::Image,
            },
            WireRefusal::AudioNotSupported => Self::MediaKindNotSupported {
                kind: MediaKindName::Audio,
            },
            WireRefusal::AudioSampleRate { found, required } => {
                Self::AudioSampleRate { found, required }
            }
            WireRefusal::MediaMarkerInContent => Self::MediaMarkerInContent,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireProjectorFacts {
    pub projector_type: String,
    pub tensor_bytes: u64,
    pub vision: bool,
    pub audio: bool,
    pub audio_sample_rate: Option<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ServiceMessage {
    Hello {
        version: u32,
        memory_bytes: u64,
        threads: NonZeroU32,
        service: WireIdentity,
    },
    Load {
        name: String,
        embedding: bool,
        device: WireDevice,
        context_tokens: u32,
        bundle: Sha256Digest,
        version: u64,
        entry: WireFile,
        projector: Option<WireProjector>,
    },
    Unload {
        name: String,
    },
    Complete {
        name: String,
        request: Box<WireCompletion>,
    },
    /// Ends the completion that carries the same request number.
    Stop,
    Embed {
        name: String,
        input: String,
    },
    Shutdown,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum WorkerMessage {
    Ready {
        version: u32,
        worker: WireIdentity,
    },
    Loaded {
        /// What the model and its context hold of the worker's budget.
        reserved_bytes: u64,
        device: String,
        projector: Option<WireProjectorFacts>,
    },
    LoadFailed {
        error: String,
        /// The worker's own budget refused, the second line of WRK-13.
        budget: bool,
    },
    Unloaded,
    Started {
        prompt_tokens: u32,
    },
    StartFailed {
        refusal: Option<WireRefusal>,
        error: String,
    },
    Token {
        text: String,
    },
    Finished,
    Refused {
        refusal: WireRefusal,
    },
    /// The completion ended without finishing.
    Failed {
        error: String,
    },
    /// The unit vector is the packet's one binary part.
    Embedded {
        tokens: u32,
    },
    EmbedFailed {
        /// The input itself is at fault, not the engine (VEN-23).
        input_fault: bool,
        error: String,
    },
}

/// A completion request as its message and the media bytes that follow it,
/// one part per medium in marker order.
pub fn encode_completion(request: CompletionRequest) -> (WireCompletion, Vec<Vec<u8>>) {
    let mut media = Vec::with_capacity(request.media.len());
    let mut blobs = Vec::with_capacity(request.media.len());
    for item in request.media {
        match item.kind {
            MediaKind::Image { width, height, rgb } => {
                media.push(WireMedia::Image {
                    width,
                    height,
                    sha256: item.sha256,
                });
                blobs.push(rgb);
            }
            MediaKind::Audio {
                sample_rate,
                samples,
            } => {
                media.push(WireMedia::Audio {
                    sample_rate,
                    sha256: item.sha256,
                });
                blobs.push(samples_to_bytes(&samples));
            }
        }
    }
    (
        WireCompletion {
            system_prompt: request.system_prompt,
            history: request.history,
            user_message: request.user_message,
            media,
            sampler: request.sampler_config,
            max_response_tokens: request.max_response_tokens,
            template_variables: request.template_variables,
            fresh_context: request.fresh_context,
        },
        blobs,
    )
}

pub fn decode_completion(
    wire: WireCompletion,
    blobs: Vec<Vec<u8>>,
) -> Result<CompletionRequest, ProtocolError> {
    if wire.media.len() != blobs.len() {
        return Err(ProtocolError::Parts(format!(
            "{} media are described but {} binary parts arrived",
            wire.media.len(),
            blobs.len()
        )));
    }
    let mut media = Vec::with_capacity(blobs.len());
    for (description, bytes) in wire.media.into_iter().zip(blobs) {
        media.push(match description {
            WireMedia::Image {
                width,
                height,
                sha256,
            } => {
                let expected = u64::from(width)
                    .saturating_mul(u64::from(height))
                    .saturating_mul(RGB_BYTES_PER_PIXEL);
                if bytes.len() as u64 != expected {
                    return Err(ProtocolError::Parts(format!(
                        "an image of {width} by {height} pixels needs {expected} bytes, not {}",
                        bytes.len()
                    )));
                }
                MediaItem {
                    kind: MediaKind::Image {
                        width,
                        height,
                        rgb: bytes,
                    },
                    sha256,
                }
            }
            WireMedia::Audio {
                sample_rate,
                sha256,
            } => MediaItem {
                kind: MediaKind::Audio {
                    sample_rate,
                    samples: samples_from_bytes(&bytes)?,
                },
                sha256,
            },
        });
    }
    Ok(CompletionRequest {
        system_prompt: wire.system_prompt,
        history: wire.history,
        user_message: wire.user_message,
        media,
        sampler_config: wire.sampler,
        max_response_tokens: wire.max_response_tokens,
        template_variables: wire.template_variables,
        fresh_context: wire.fresh_context,
    })
}

pub fn samples_to_bytes(samples: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples.len() * BYTES_PER_SAMPLE);
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    bytes
}

pub fn samples_from_bytes(bytes: &[u8]) -> Result<Vec<f32>, ProtocolError> {
    if !bytes.len().is_multiple_of(BYTES_PER_SAMPLE) {
        return Err(ProtocolError::Parts(format!(
            "{} bytes are not a whole number of 32-bit values",
            bytes.len()
        )));
    }
    let (samples, _) = bytes.as_chunks::<BYTES_PER_SAMPLE>();
    Ok(samples
        .iter()
        .map(|sample| f32::from_le_bytes(*sample))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    const LIMITS: PacketLimits = PacketLimits {
        max_bytes: 1 << 20,
        max_parts: 4,
    };

    fn packet(body_bytes: usize, blob_bytes: &[usize]) -> Packet {
        Packet {
            request: 7,
            body: vec![b'b'; body_bytes],
            blobs: blob_bytes.iter().map(|bytes| vec![0xAB; *bytes]).collect(),
        }
    }

    #[test]
    fn packets_of_every_shape_come_back_as_sent() {
        for (body_bytes, blob_bytes) in [
            (2, vec![]),
            (0, vec![]),
            (MAX_FRAME_PAYLOAD_BYTES, vec![]),
            (MAX_FRAME_PAYLOAD_BYTES + 1, vec![]),
            (
                3 * MAX_FRAME_PAYLOAD_BYTES + 5,
                vec![0, 1, 2 * MAX_FRAME_PAYLOAD_BYTES],
            ),
        ] {
            let sent = packet(body_bytes, &blob_bytes);
            let encoded = sent.encode();
            assert!(
                encoded
                    .chunks(MAX_FRAME_BYTES)
                    .all(|frame| frame.len() <= MAX_FRAME_BYTES)
            );
            let mut reader = Cursor::new(encoded);
            assert_eq!(read_packet(&mut reader, &LIMITS).unwrap(), sent);
            assert!(matches!(
                read_packet(&mut reader, &LIMITS),
                Err(ProtocolError::Closed)
            ));
        }
    }

    #[test]
    fn two_packets_in_a_row_are_read_one_at_a_time() {
        let first = packet(10, &[4]);
        let mut second = packet(20, &[]);
        second.request = 8;
        let mut bytes = first.encode();
        bytes.extend(second.encode());
        let mut reader = Cursor::new(bytes);
        assert_eq!(read_packet(&mut reader, &LIMITS).unwrap(), first);
        assert_eq!(read_packet(&mut reader, &LIMITS).unwrap(), second);
    }

    fn frame(request: u64, kind: u8, reserved: [u8; 3], length: u32, payload: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&request.to_le_bytes());
        bytes.push(kind);
        bytes.extend_from_slice(&reserved);
        bytes.extend_from_slice(&length.to_le_bytes());
        bytes.extend_from_slice(payload);
        bytes
    }

    #[test]
    fn malformed_frames_are_refused_before_their_payload_is_read() {
        let oversized = frame(1, 2, [0; 3], MAX_FRAME_PAYLOAD_BYTES as u32 + 1, &[]);
        assert!(matches!(
            read_packet(&mut Cursor::new(oversized), &LIMITS),
            Err(ProtocolError::FrameTooLarge { .. })
        ));
        assert!(matches!(
            read_packet(&mut Cursor::new(frame(1, 9, [0; 3], 0, &[])), &LIMITS),
            Err(ProtocolError::UnknownFrameKind(9))
        ));
        assert!(matches!(
            read_packet(&mut Cursor::new(frame(1, 2, [0, 1, 0], 0, &[])), &LIMITS),
            Err(ProtocolError::ReservedBytesSet)
        ));
        assert!(matches!(
            read_packet(&mut Cursor::new(frame(1, 0, [0; 3], 0, &[])), &LIMITS),
            Err(ProtocolError::EmptyContinuation)
        ));
        let mut interleaved = frame(1, 0, [0; 3], 1, b"a");
        interleaved.extend(frame(2, 2, [0; 3], 1, b"b"));
        assert!(matches!(
            read_packet(&mut Cursor::new(interleaved), &LIMITS),
            Err(ProtocolError::RequestChanged {
                expected: 1,
                found: 2
            })
        ));
        let truncated = frame(1, 2, [0; 3], 8, b"abc");
        assert!(matches!(
            read_packet(&mut Cursor::new(truncated), &LIMITS),
            Err(ProtocolError::Io(_))
        ));
        let cut_header = frame(1, 2, [0; 3], 0, &[])[..5].to_vec();
        assert!(matches!(
            read_packet(&mut Cursor::new(cut_header), &LIMITS),
            Err(ProtocolError::Io(_))
        ));
    }

    #[test]
    fn the_limits_bound_bytes_and_parts() {
        let small = PacketLimits {
            max_bytes: 10,
            max_parts: 2,
        };
        assert!(matches!(
            read_packet(&mut Cursor::new(packet(11, &[]).encode()), &small),
            Err(ProtocolError::PacketTooLarge { limit: 10 })
        ));
        assert!(matches!(
            read_packet(&mut Cursor::new(packet(1, &[1, 1]).encode()), &small),
            Err(ProtocolError::TooManyParts { limit: 2 })
        ));
        assert!(read_packet(&mut Cursor::new(packet(5, &[5]).encode()), &small).is_ok());
    }

    #[test]
    fn messages_refuse_unknown_fields_and_types() {
        let ready = Packet::message(
            1,
            &WorkerMessage::Ready {
                version: PROTOCOL_VERSION,
                worker: WireIdentity {
                    process_id: 4,
                    creation_stamp: 5,
                },
            },
            Vec::new(),
        )
        .unwrap();
        assert!(matches!(
            ready.parse::<WorkerMessage>().unwrap(),
            WorkerMessage::Ready { version, .. } if version == PROTOCOL_VERSION
        ));
        for body in [
            r#"{"type":"token","text":"a","extra":1}"#,
            r#"{"type":"nothing"}"#,
            r#"{"text":"a"}"#,
            "not json",
        ] {
            let packet = Packet {
                request: 1,
                body: body.as_bytes().to_vec(),
                blobs: Vec::new(),
            };
            assert!(matches!(
                packet.parse::<WorkerMessage>(),
                Err(ProtocolError::Json(_))
            ));
        }
    }

    #[test]
    fn a_completion_keeps_its_media_and_refuses_parts_that_do_not_fit() {
        let request = CompletionRequest {
            system_prompt: Some("system".to_string()),
            history: vec![Message::new_user("earlier".to_string())],
            user_message: "now".to_string(),
            media: vec![
                MediaItem {
                    kind: MediaKind::Image {
                        width: 2,
                        height: 1,
                        rgb: vec![1, 2, 3, 4, 5, 6],
                    },
                    sha256: "image".to_string(),
                },
                MediaItem {
                    kind: MediaKind::Audio {
                        sample_rate: 16_000,
                        samples: vec![0.5, -0.25],
                    },
                    sha256: "audio".to_string(),
                },
            ],
            sampler_config: SamplerConfig::default(),
            max_response_tokens: NonZeroU32::new(9),
            template_variables: Some(HashMap::from([("enable_thinking".to_string(), false)])),
            fresh_context: true,
        };
        let (wire, blobs) = encode_completion(request.clone());
        let decoded = decode_completion(wire.clone(), blobs.clone()).unwrap();
        assert_eq!(decoded.media, request.media);
        assert_eq!(decoded.user_message, "now");
        assert_eq!(decoded.max_response_tokens, NonZeroU32::new(9));
        assert!(decoded.fresh_context);

        let mut short_image = blobs.clone();
        short_image[0].pop();
        assert!(matches!(
            decode_completion(wire.clone(), short_image),
            Err(ProtocolError::Parts(_))
        ));
        let mut ragged_audio = blobs.clone();
        ragged_audio[1].push(0);
        assert!(matches!(
            decode_completion(wire.clone(), ragged_audio),
            Err(ProtocolError::Parts(_))
        ));
        assert!(matches!(
            decode_completion(wire, blobs[..1].to_vec()),
            Err(ProtocolError::Parts(_))
        ));
    }

    #[test]
    fn every_refusal_survives_the_wire() {
        for refusal in [
            Refusal::ControlTokenInContent,
            Refusal::MediaNotSupported,
            Refusal::MediaKindNotSupported {
                kind: MediaKindName::Image,
            },
            Refusal::MediaKindNotSupported {
                kind: MediaKindName::Audio,
            },
            Refusal::AudioSampleRate {
                found: 8_000,
                required: 16_000,
            },
            Refusal::MediaMarkerInContent,
        ] {
            let wire = WireRefusal::from(refusal);
            let json = serde_json::to_vec(&wire).unwrap();
            let back: WireRefusal = serde_json::from_slice(&json).unwrap();
            assert_eq!(Refusal::from(back).to_string(), refusal.to_string());
        }
    }
}
