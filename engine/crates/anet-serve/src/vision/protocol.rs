use crate::worker::protocol::{
    Packet, PacketLimits, ProtocolError, WireIdentity, read_packet, write_packet,
};
use serde::{Deserialize, Serialize};

pub use crate::worker::protocol::MAX_FRAME_PAYLOAD_BYTES;

pub const VISION_PROTOCOL_VERSION: u32 = 1;

pub const UNSOLICITED_REQUEST: u64 = 0;

pub const VISION_PACKET_LIMITS: PacketLimits = PacketLimits {
    max_bytes: anet_trust::ServeSettings::MAX_REQUEST_BYTES + (1 << 20),
    max_parts: 2,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireCaller {
    pub id: String,
    pub kind: WireCallerKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireCallerKind {
    Person,
    Program,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireMethod {
    Post,
    Put,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireBodyType {
    Json,
    Multipart,
    OctetStream,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireUpload {
    pub id: String,
    pub offset: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MediaDirectory {
    #[serde(rename = "event")]
    Event,
    #[serde(rename = "web")]
    Web,
    #[serde(rename = "camera")]
    Camera,
    #[serde(rename = "weblogo")]
    Logo,
    #[serde(rename = "audioMng")]
    Audio,
    #[serde(rename = "weblibPic")]
    Libraries,
}

impl MediaDirectory {
    pub const ALL: [MediaDirectory; 6] = [
        MediaDirectory::Event,
        MediaDirectory::Web,
        MediaDirectory::Camera,
        MediaDirectory::Logo,
        MediaDirectory::Audio,
        MediaDirectory::Libraries,
    ];

    pub fn name(self) -> &'static str {
        match self {
            MediaDirectory::Event => "event",
            MediaDirectory::Web => "web",
            MediaDirectory::Camera => "camera",
            MediaDirectory::Logo => "weblogo",
            MediaDirectory::Audio => "audioMng",
            MediaDirectory::Libraries => "weblibPic",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|directory| directory.name() == name)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireListeners {
    pub gb28181: Option<anet_trust::VisionGb28181Listeners>,
    pub responder_interface: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum VisionServiceMessage {
    Hello {
        version: u32,
        service: WireIdentity,
        piece_bytes: u64,
        /// The outbound kinds the site switched on and the discovery
        /// interface (specs/0033, VEG-3), and the key that seals stored
        /// credentials, as hex (VEG-6).
        egress: Vec<anet_trust::VisionEgress>,
        discovery_interface: Option<String>,
        /// The listeners the site switched on (specs/0044, GBR-2).
        listeners: WireListeners,
        /// The OpenVINO device (specs/0037, OVN-3).
        openvino_device: anet_trust::VisionOpenvinoDevice,
        secret_key: String,
        /// The key that seals alarm pictures and clips, as hex, and how long
        /// they are kept (specs/0040, VEV-1).
        media_key: String,
        retention_days: u32,
    },
    Request {
        route: String,
        method: WireMethod,
        caller: WireCaller,
        body_type: WireBodyType,
        content_type: String,
        upload: Option<WireUpload>,
    },
    Media {
        directory: MediaDirectory,
        path: String,
        range: Option<WireRange>,
    },
    /// More pieces the worker may send on the stream of this request
    /// (specs/0038, VSA-2).
    Credit {
        pieces: u32,
    },
    Cancel {},
    /// The outcome of the worker's host change with this ticket (specs/0039,
    /// HHL-5): no error when it was made.
    HostDone {
        ticket: u64,
        error: Option<String>,
    },
    /// One active vision bundle, followed by its two files (specs/0032,
    /// VMT-8).
    Model {
        role: String,
        digest: String,
        version: u64,
        signer: String,
    },
    /// One file of the model announced last, carrying its sealed copy as
    /// the packet's one descriptor: `config.json` first, then the model.
    ModelFile {
        name: String,
        bytes: u64,
    },
    ModelsEnd {},
    /// The live view of a camera, with a task's overlay or none when
    /// `algorithm` is empty, streamed as FLV under credit until cancelled
    /// (specs/0043, LIV-1).
    Live {
        channel: String,
        algorithm: String,
    },
    Shutdown {},
}

/// One byte range of a media request (specs/0038, VSA-10).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WireRange {
    Bytes { first: u64, last: Option<u64> },
    Suffix { length: u64 },
}

/// Where a ranged answer sits in its file. `offset` equal to `total`
/// means the range was past the end.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireAnswerRange {
    pub offset: u64,
    pub total: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum VisionWorkerMessage {
    Started {
        version: u32,
        worker: WireIdentity,
        chip: String,
    },
    ModelsAccepted {},
    ModelsRefused {
        refusals: Vec<WireModelRefusal>,
    },
    Ready {},
    Answer {
        status: u16,
    },
    /// A file answer of `size` bytes follows as pieces under credit, then
    /// `AnswerEnd` (specs/0038, VSA-1).
    AnswerStart {
        name: String,
        size: u64,
        range: Option<WireAnswerRange>,
    },
    AnswerPiece {},
    /// The SHA-256 of the bytes sent, or none when the worker stopped the
    /// stream: cancelled, its credit wait ran out, or the file failed.
    AnswerEnd {
        sha256: Option<String>,
    },
    Failed {
        reason: WireFailure,
    },
    /// A live stream follows as pieces under credit, then `LiveEnd`
    /// (specs/0043, LIV-2).
    LiveStart {},
    LivePiece {},
    LiveEnd {
        reason: WireLiveEnd,
    },
    Event {},
    /// A host change the worker asks for while serving request `serving`,
    /// or on its own (a scheduled restart, an alarm output); answered by
    /// `HostDone` with the same ticket (specs/0039, HHL-6).
    Host {
        ticket: u64,
        serving: Option<u64>,
        change: anet_host_helper::HostChange,
    },
    /// Uses of one outbound kind to one host since the last report
    /// (specs/0033, VEG-4).
    Egress {
        kind: String,
        host: String,
        uses: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireModelRefusal {
    pub digest: String,
    pub reason: String,
}

/// Why a live stream ended (specs/0043): its reader fell behind the
/// worker's bound (LIV-4), the viewer stopped (its camera or task went away,
/// or the worker is stopping), or the service cancelled it (LIV-5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireLiveEnd {
    Behind,
    Stopped,
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireFailure {
    Busy,
    Malformed,
}

/// The kinds an `Egress` report may name: cameras and the site's kinds.
pub const MAX_EGRESS_HOST_BYTES: usize = 255;

pub const ANSWER_STATUSES: [u16; 5] = [200, 400, 404, 413, 500];

impl VisionServiceMessage {
    pub fn packet(&self, request: u64, part: Option<Vec<u8>>) -> Result<Packet, ProtocolError> {
        Packet::message(request, self, part.into_iter().collect())
    }
}

impl VisionWorkerMessage {
    pub fn packet(&self, request: u64, part: Option<Vec<u8>>) -> Result<Packet, ProtocolError> {
        Packet::message(request, self, part.into_iter().collect())
    }
}

#[derive(Debug)]
pub struct Received<M> {
    pub request: u64,
    pub message: M,
    pub part: Option<Vec<u8>>,
}

pub fn read_message<M: for<'a> Deserialize<'a>>(
    reader: &mut impl std::io::Read,
) -> Result<Received<M>, ProtocolError> {
    let packet = read_packet(reader, &VISION_PACKET_LIMITS)?;
    let message: M = packet.parse()?;
    let mut blobs = packet.blobs.into_iter();
    let part = blobs.next();
    Ok(Received {
        request: packet.request,
        message,
        part,
    })
}

pub fn write_message<M: Serialize>(
    writer: &mut impl std::io::Write,
    request: u64,
    message: &M,
    part: Option<Vec<u8>>,
) -> Result<(), ProtocolError> {
    let packet = Packet::message(request, message, part.into_iter().collect())?;
    write_packet(writer, &packet).map_err(ProtocolError::Io)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip<M>(message: &M, part: Option<Vec<u8>>) -> Received<M>
    where
        M: Serialize + for<'a> Deserialize<'a>,
    {
        let mut bytes = Vec::new();
        write_message(&mut bytes, 7, message, part).unwrap();
        read_message(&mut bytes.as_slice()).unwrap()
    }

    #[test]
    fn messages_round_trip() {
        let request = VisionServiceMessage::Request {
            route: "/gtw/vision/camera/add".to_string(),
            method: WireMethod::Post,
            caller: WireCaller {
                id: "a1b2".to_string(),
                kind: WireCallerKind::Person,
            },
            body_type: WireBodyType::Json,
            content_type: "application/json".to_string(),
            upload: None,
        };
        let received = round_trip(&request, Some(b"{\"name\":\"gate\"}".to_vec()));
        assert_eq!(received.request, 7);
        assert_eq!(received.message, request);
        assert_eq!(received.part.as_deref(), Some(&b"{\"name\":\"gate\"}"[..]));

        let media = VisionServiceMessage::Media {
            directory: MediaDirectory::Audio,
            path: "beep.ogg".to_string(),
            range: Some(WireRange::Bytes {
                first: 5,
                last: None,
            }),
        };
        assert_eq!(round_trip(&media, None).message, media);
        let text = serde_json::to_string(&media).unwrap();
        assert!(text.contains("\"audioMng\""), "{text}");

        let piece = VisionWorkerMessage::AnswerPiece {};
        let large = vec![7u8; 3 * MAX_FRAME_PAYLOAD_BYTES + 5];
        let received = round_trip(&piece, Some(large.clone()));
        assert_eq!(received.message, piece);
        assert_eq!(received.part, Some(large));
        for stream in [
            VisionWorkerMessage::AnswerStart {
                name: "clip.mp4".to_string(),
                size: 10,
                range: Some(WireAnswerRange {
                    offset: 5,
                    total: 15,
                }),
            },
            VisionWorkerMessage::AnswerEnd { sha256: None },
            VisionWorkerMessage::LiveStart {},
            VisionWorkerMessage::LiveEnd {
                reason: WireLiveEnd::Behind,
            },
        ] {
            assert_eq!(round_trip(&stream, None).message, stream);
        }
        for control in [
            VisionServiceMessage::Credit { pieces: 4 },
            VisionServiceMessage::Cancel {},
        ] {
            assert_eq!(round_trip(&control, None).message, control);
        }
        assert_eq!(
            round_trip(&VisionServiceMessage::Shutdown {}, None).message,
            VisionServiceMessage::Shutdown {}
        );
        for handover in [
            VisionServiceMessage::Model {
                role: "vision-7982161-rv1126b".to_string(),
                digest: "ab".repeat(32),
                version: 3,
                signer: "vendor".to_string(),
            },
            VisionServiceMessage::ModelFile {
                name: "config.json".to_string(),
                bytes: 1470,
            },
            VisionServiceMessage::ModelsEnd {},
        ] {
            assert_eq!(round_trip(&handover, None).message, handover);
        }
        let refused = VisionWorkerMessage::ModelsRefused {
            refusals: vec![WireModelRefusal {
                digest: "cd".repeat(32),
                reason: "chip_type is RK3576, the build is RV1126B".to_string(),
            }],
        };
        assert_eq!(round_trip(&refused, None).message, refused);
    }

    #[test]
    fn unknown_fields_and_messages_are_refused() {
        for unknown_field in [
            &br#"{"type":"ready","extra":1}"#[..],
            br#"{"type":"event","extra":1}"#,
            br#"{"type":"answer","status":200,"file":null}"#,
            br#"{"type":"answer_piece","x":1}"#,
            br#"{"type":"answer_end","sha256":null,"x":1}"#,
            br#"{"type":"answer_start","name":"a","size":1,"range":{"offset":0,"total":1,"x":1}}"#,
            br#"{"type":"models_accepted","extra":1}"#,
            br#"{"type":"models_refused","refusals":[{"digest":"a","reason":"b","path":"/x"}]}"#,
            br#"{"type":"started","version":1,"worker":{"process_id":1,"creation_stamp":2},"chip":"x86","extra":1}"#,
        ] {
            assert!(serde_json::from_slice::<VisionWorkerMessage>(unknown_field).is_err());
        }
        for unknown_field in [
            &br#"{"type":"shutdown","x":1}"#[..],
            br#"{"type":"models_end","x":1}"#,
            br#"{"type":"model_file","name":"config.json","bytes":1,"path":"/etc/passwd"}"#,
            br#"{"type":"cancel","x":1}"#,
            br#"{"type":"media","directory":"event","path":"a","range":{"kind":"bytes","first":1,"last":null,"more":1}}"#,
        ] {
            assert!(serde_json::from_slice::<VisionServiceMessage>(unknown_field).is_err());
        }
        assert!(serde_json::from_slice::<VisionWorkerMessage>(br#"{"type":"ready"}"#).is_ok());
        let unknown_message = br#"{"type":"listen","port":8000}"#;
        assert!(serde_json::from_slice::<VisionWorkerMessage>(unknown_message).is_err());
        let caller_name = br#"{"type":"request","route":"/x","method":"post","caller":{"id":"p","kind":"person","name":"alice"},"body_type":"json","content_type":"","upload":null}"#;
        assert!(serde_json::from_slice::<VisionServiceMessage>(caller_name).is_err());
    }

    #[test]
    fn media_directories_have_their_imported_names() {
        for directory in MediaDirectory::ALL {
            assert_eq!(MediaDirectory::from_name(directory.name()), Some(directory));
        }
        assert_eq!(MediaDirectory::from_name("db"), None);
        assert_eq!(MediaDirectory::from_name("conf"), None);
    }
}
