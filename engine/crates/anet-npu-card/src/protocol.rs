//! The card worker's protocol, version 1 (specs/0088 NPC-1). The service greets the worker, hands
//! it one compiled model as a sealed descriptor, then asks one inference at a time; the worker
//! answers each in order. Tensors travel as binary parts of little-endian float32 values, in the
//! order the message names them.

use anet_worker_channel::framing::{PacketLimits, WireFile};
use serde::{Deserialize, Serialize};

pub const CARD_PROTOCOL_VERSION: u32 = 1;

/// The most one packet may hold either way. A compiled model arrives as a descriptor, not as
/// bytes, so only tensors fill packets: 64 MiB is a 2048 × 2048 image of four float channels.
pub const CARD_PACKET_LIMITS: PacketLimits = PacketLimits {
    max_bytes: 64 << 20,
    max_parts: 64,
};

/// Why a worker refused a model or an inference (NPC-4, NPC-5). The request or the machine is at
/// fault, not the worker, which stays usable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RefusalCode {
    /// The descriptor is not a sealed in-memory file of the size named (NPC-3).
    NotSealed,
    /// The bytes do not parse as a compiled model.
    NotACompiledModel,
    /// No card was found, or the cards could not be listed.
    NoCard,
    /// The model was compiled for another card architecture than the one present.
    WrongArchitecture,
    /// An inference whose tensors do not match the model's streams.
    InvalidInput,
    /// A message that does not fit the worker's state, such as an inference before a model.
    OutOfOrder,
}

impl RefusalCode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NotSealed => "not-sealed",
            Self::NotACompiledModel => "not-a-compiled-model",
            Self::NoCard => "no-card",
            Self::WrongArchitecture => "wrong-architecture",
            Self::InvalidInput => "invalid-input",
            Self::OutOfOrder => "out-of-order",
        }
    }
}

impl std::fmt::Display for RefusalCode {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One input or output stream of a compiled model, as the worker reads it from the model: the
/// float32 values a frame holds, and the native type the card works in.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamDescription {
    pub name: String,
    /// Height, width and features of a frame; a single dimension for a stream whose values are
    /// not a frame, such as detections after on-card suppression.
    pub shape: Vec<u64>,
    /// The float32 values of one frame.
    pub elements: u64,
    /// The type the card reads or writes, such as `UINT8`, for the log (NPC-9).
    pub native: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ToWorker {
    Hello {
        version: u32,
    },
    /// The compiled model, as a sealed descriptor of `bytes` bytes (NPC-3).
    Model {
        name: String,
        bytes: u64,
        file: WireFile,
    },
    /// One inference: one binary part per input, in the order of `inputs`.
    Infer {
        inputs: Vec<String>,
    },
    Shutdown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum FromWorker {
    /// The runtime line the worker is built against, and the architecture of each card found;
    /// `scan_failure` names why the cards could not be listed, when they could not.
    Started {
        version: u32,
        line: u32,
        cards: Vec<String>,
        scan_failure: Option<String>,
    },
    /// The model is on the card: the architectures it was compiled for, the one of the card it
    /// runs on, and its streams.
    Loaded {
        compiled_for: Vec<String>,
        card: String,
        inputs: Vec<StreamDescription>,
        outputs: Vec<StreamDescription>,
    },
    Refused {
        code: RefusalCode,
        message: String,
    },
    /// One binary part per output, in the order of `outputs`.
    Inferred {
        outputs: Vec<String>,
    },
    /// The runtime failed; the worker may not be usable any more.
    Failed {
        message: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use anet_worker_channel::framing::Packet;

    fn round_trip_to_worker(message: ToWorker) {
        let packet = Packet::message(1, &message, Vec::new()).expect("encodes");
        assert_eq!(packet.parse::<ToWorker>().expect("decodes"), message);
    }

    fn round_trip_from_worker(message: FromWorker) {
        let packet = Packet::message(1, &message, Vec::new()).expect("encodes");
        assert_eq!(packet.parse::<FromWorker>().expect("decodes"), message);
    }

    fn stream(name: &str) -> StreamDescription {
        StreamDescription {
            name: name.to_string(),
            shape: vec![224, 224, 3],
            elements: 224 * 224 * 3,
            native: "UINT8".to_string(),
        }
    }

    #[test]
    fn every_message_comes_back_as_sent() {
        round_trip_to_worker(ToWorker::Hello {
            version: CARD_PROTOCOL_VERSION,
        });
        round_trip_to_worker(ToWorker::Model {
            name: "model.hef".to_string(),
            bytes: 11_517_253,
            file: WireFile::Descriptor { index: 0 },
        });
        round_trip_to_worker(ToWorker::Infer {
            inputs: vec!["input_layer1".to_string()],
        });
        round_trip_to_worker(ToWorker::Shutdown);
        round_trip_from_worker(FromWorker::Started {
            version: CARD_PROTOCOL_VERSION,
            line: 4,
            cards: vec!["CARD8".to_string()],
            scan_failure: None,
        });
        round_trip_from_worker(FromWorker::Loaded {
            compiled_for: vec!["CARD8".to_string()],
            card: "CARD8".to_string(),
            inputs: vec![stream("input_layer1")],
            outputs: vec![stream("fc1")],
        });
        for code in [
            RefusalCode::NotSealed,
            RefusalCode::NotACompiledModel,
            RefusalCode::NoCard,
            RefusalCode::WrongArchitecture,
            RefusalCode::InvalidInput,
            RefusalCode::OutOfOrder,
        ] {
            round_trip_from_worker(FromWorker::Refused {
                code,
                message: code.to_string(),
            });
        }
        round_trip_from_worker(FromWorker::Inferred {
            outputs: vec!["fc1".to_string()],
        });
        round_trip_from_worker(FromWorker::Failed {
            message: "the card stopped".to_string(),
        });
    }

    #[test]
    fn refusal_codes_are_written_as_named() {
        let packet = Packet::message(
            1,
            &FromWorker::Refused {
                code: RefusalCode::NotACompiledModel,
                message: String::new(),
            },
            Vec::new(),
        )
        .expect("encodes");
        let body = String::from_utf8(packet.body).expect("JSON");
        assert!(body.contains("\"not-a-compiled-model\""), "{body}");
    }

    #[test]
    fn an_unknown_field_is_refused() {
        let packet = Packet {
            request: 1,
            body: br#"{"type":"infer","inputs":[],"device":"cpu"}"#.to_vec(),
            blobs: Vec::new(),
        };
        assert!(packet.parse::<ToWorker>().is_err());
        let packet = Packet {
            request: 1,
            body: br#"{"type":"started","version":1,"line":5,"cards":[],"scan_failure":null,"extra":1}"#.to_vec(),
            blobs: Vec::new(),
        };
        assert!(packet.parse::<FromWorker>().is_err());
    }
}
