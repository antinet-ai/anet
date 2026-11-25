//! The protocol of anet's accelerator workers, version 8 (specs/0088 NPC-1, specs/0092 CLM-3,
//! specs/0094 CCR-7, specs/0100 ILM-3, specs/0108 INP-1), spoken by the NPU card worker and the
//! language-model workers (Intel, AMD NPU). The service greets the worker, hands it one model as sealed descriptors, a decision
//! model or a language model, then asks one inference or one answer at a time; the worker answers
//! each in order.
//! Tensors travel as binary parts of little-endian float32 values, in the order the message names
//! them. An answer travels as `Prompted` (once the prompt is read), `Piece` messages, then
//! `Generated`, all with the request number of its `Generate`.

use anet_worker_channel::framing::{PacketLimits, WireFile};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const WORKER_PROTOCOL_VERSION: u32 = 8;

pub mod streams;

/// The most one packet may hold either way. A compiled model arrives as a descriptor, not as
/// bytes, so only tensors fill packets: 64 MiB is a 2048 × 2048 image of four float channels.
pub const WORKER_PACKET_LIMITS: PacketLimits = PacketLimits {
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
    /// A model kind the worker's runtime line does not run, such as a language model on line 4.
    UnsupportedModel,
    /// The runtime lists no device of the name asked for (specs/0100), such as a GPU on a machine
    /// without one.
    NoDevice,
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
            Self::UnsupportedModel => "unsupported-model",
            Self::NoDevice => "no-device",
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
    /// A compiled language model, as a sealed descriptor of `bytes` bytes (specs/0092 CLM-4).
    LanguageModel {
        name: String,
        bytes: u64,
        file: WireFile,
    },
    /// A language model of several files, each a sealed descriptor in the order of `files`, run on
    /// `device` (specs/0100 ILM-4): the Intel worker's IR model, weights, tokenizer and detokenizer.
    LanguageModelFiles {
        entry: String,
        device: String,
        /// The compute threads the model may use, the engine's thread budget.
        threads: u32,
        /// The site's context size in tokens (specs/0108 INP-1), which the load reserves memory for.
        context_tokens: u32,
        files: Vec<SealedFile>,
    },
    /// One answer to the chat messages, each a JSON object with a role and content (CLM-5). For a
    /// vision-language model the packet's binary parts are one frame per image part, in order
    /// (specs/0096 CVL-5).
    Generate {
        /// Who asks: a conversation continues on the card only for the same owner (CCR-4).
        owner: String,
        messages: Vec<String>,
        template_settings: BTreeMap<String, bool>,
        /// Each tool's definition as a JSON object for the model's chat template; empty without
        /// tools (specs/0095 CTC-2).
        tools: Vec<String>,
        settings: GenerationSettings,
        /// A JSON schema the answer must match: a response format's, or the engine's tool answer's
        /// (specs/0108 INP-2, INP-3); `None` leaves the answer free.
        json_schema: Option<String>,
    },
    /// The prompt's token count, as `Generate` with the same messages and tools would read it,
    /// without generating (specs/0108 INP-4); answered by `Counted`.
    Count {
        messages: Vec<String>,
        template_settings: BTreeMap<String, bool>,
        tools: Vec<String>,
    },
    /// The speech in the packet's one binary part, PCM float32 little-endian, mono, at 16 kHz, as
    /// text (specs/0097 CST-6).
    Transcribe {
        task: SpeechTask,
        /// The spoken language as a code (`en`, `de`); `None` lets the model detect it.
        language: Option<String>,
    },
    Shutdown,
}

/// One file of a model, handed as a sealed descriptor of `bytes` bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SealedFile {
    pub name: String,
    pub bytes: u64,
    pub file: WireFile,
}

/// What a speech-to-text model is asked to write.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SpeechTask {
    /// The words in the language spoken.
    Transcribe,
    /// The words in English.
    Translate,
}

/// The rate, in samples a second, a speech-to-text model on the card takes.
pub const SPEECH_SAMPLE_RATE: u32 = 16_000;

/// One stretch of speech and its text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeechSegment {
    pub start_seconds: f32,
    pub end_seconds: f32,
    pub text: String,
}

/// The kind of language model a worker loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case", deny_unknown_fields)]
pub enum LanguageKind {
    /// Chat on text (specs/0094).
    Text,
    /// Chat on text and images, each given at `frame` (specs/0096).
    Vision { frame: Frame },
    /// Speech to text (specs/0097).
    Speech,
}

/// How one answer is sampled. A temperature of 0 is greedy decoding.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenerationSettings {
    pub max_tokens: u32,
    pub temperature: f32,
    /// Left to the model's own default when not given.
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub seed: Option<u32>,
}

impl GenerationSettings {
    /// CLM-5: the values the card runtime takes, checked before the card is asked.
    pub fn check(&self) -> Result<(), String> {
        if self.max_tokens == 0 {
            return Err("max_tokens must be at least 1".to_string());
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(format!(
                "temperature {} must be 0 (greedy) or above",
                self.temperature
            ));
        }
        if let Some(top_p) = self.top_p
            && !(0.0..=1.0).contains(&top_p)
        {
            return Err(format!("top_p {top_p} must be between 0 and 1"));
        }
        if self.top_k == Some(0) {
            return Err("top_k must be at least 1".to_string());
        }
        Ok(())
    }
}

/// The size a vision-language model takes each image at: packed 8-bit RGB, row by row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
}

impl Frame {
    pub const CHANNELS: u64 = 3;

    pub fn bytes(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height) * Self::CHANNELS
    }
}

/// One tool call the model made: the tool's name and its arguments as a JSON object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneratedCall {
    pub name: String,
    pub arguments: String,
}

/// How an answer ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GenerationEnd {
    /// The answer reached `max_tokens`.
    MaxTokens,
    /// The model ended its answer.
    Finished,
    /// The answer was stopped before either.
    Aborted,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum FromWorker {
    /// The runtime the worker is built against, and each device it found (a card's architecture,
    /// or a device the Intel runtime lists); `scan_failure` names why the devices could not be
    /// listed, when they could not.
    Started {
        version: u32,
        runtime: String,
        devices: Vec<String>,
        scan_failure: Option<String>,
    },
    /// The model is on the card: the architectures it was compiled for, the one of the card it
    /// runs on, and its streams.
    Loaded {
        compiled_for: Vec<String>,
        device: String,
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
    /// The language model is loaded on `device`; `resources` are the tokenizer and configuration
    /// it was read with.
    LanguageModelLoaded {
        device: String,
        resources: Vec<String>,
        /// What the model is, read from its own configuration (specs/0096 CVL-2, specs/0097 CST-2).
        kind: LanguageKind,
    },
    /// The prompt is read: the tokens it added to the card's context, and the tokens kept from the
    /// conversation before it (specs/0094 CCR-3).
    Prompted {
        prompt_tokens: u32,
        cached_tokens: u32,
    },
    /// The prompt of a `Count` holds `prompt_tokens` tokens.
    Counted {
        prompt_tokens: u32,
    },
    /// One generated token's text.
    Piece {
        text: String,
    },
    /// The speech, as segments of text with their start and end in seconds (specs/0097 CST-6).
    Transcribed {
        segments: Vec<SpeechSegment>,
    },
    /// The answer ended, after `pieces` tokens, with the tool calls the chat library parsed from
    /// it (specs/0095 CTC-3).
    Generated {
        end: GenerationEnd,
        pieces: u32,
        tool_calls: Vec<GeneratedCall>,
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
            version: WORKER_PROTOCOL_VERSION,
        });
        round_trip_to_worker(ToWorker::Model {
            name: "model.hef".to_string(),
            bytes: 11_517_253,
            file: WireFile::Descriptor { index: 0 },
        });
        round_trip_to_worker(ToWorker::Infer {
            inputs: vec!["input_layer1".to_string()],
        });
        round_trip_to_worker(ToWorker::LanguageModelFiles {
            entry: "openvino_model.xml".to_string(),
            device: "GPU".to_string(),
            threads: 4,
            context_tokens: 4096,
            files: vec![
                SealedFile {
                    name: "openvino_model.xml".to_string(),
                    bytes: 2_900_000,
                    file: WireFile::Descriptor { index: 0 },
                },
                SealedFile {
                    name: "openvino_model.bin".to_string(),
                    bytes: 385_000_000,
                    file: WireFile::Descriptor { index: 1 },
                },
            ],
        });
        round_trip_to_worker(ToWorker::LanguageModel {
            name: "model.hef".to_string(),
            bytes: 1_349_337_790,
            file: WireFile::Descriptor { index: 0 },
        });
        round_trip_to_worker(ToWorker::Generate {
            owner: "vendor-product\n1".to_string(),
            messages: vec![r#"{"role":"user","content":"Name one pump."}"#.to_string()],
            template_settings: [("enable_thinking".to_string(), false)].into(),
            tools: vec![r#"{"type":"function","function":{"name":"read_tag"}}"#.to_string()],
            settings: settings(),
            json_schema: Some(r#"{"type":"object"}"#.to_string()),
        });
        round_trip_to_worker(ToWorker::Count {
            messages: vec![r#"{"role":"user","content":"Name one pump."}"#.to_string()],
            template_settings: BTreeMap::new(),
            tools: Vec::new(),
        });
        for task in [SpeechTask::Transcribe, SpeechTask::Translate] {
            round_trip_to_worker(ToWorker::Transcribe {
                task,
                language: Some("de".to_string()),
            });
        }
        round_trip_to_worker(ToWorker::Shutdown);
        round_trip_from_worker(FromWorker::Started {
            version: WORKER_PROTOCOL_VERSION,
            runtime: "runtime line 4".to_string(),
            devices: vec!["CARD8".to_string()],
            scan_failure: None,
        });
        round_trip_from_worker(FromWorker::Loaded {
            compiled_for: vec!["CARD8".to_string()],
            device: "CARD8".to_string(),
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
            RefusalCode::UnsupportedModel,
            RefusalCode::NoDevice,
        ] {
            round_trip_from_worker(FromWorker::Refused {
                code,
                message: code.to_string(),
            });
        }
        round_trip_from_worker(FromWorker::Inferred {
            outputs: vec!["fc1".to_string()],
        });
        round_trip_from_worker(FromWorker::LanguageModelLoaded {
            device: "CARD10H".to_string(),
            resources: vec!["tokenizer.json".to_string()],
            kind: LanguageKind::Text,
        });
        round_trip_from_worker(FromWorker::LanguageModelLoaded {
            device: "CARD10H".to_string(),
            resources: vec!["tokenizer.json".to_string()],
            kind: LanguageKind::Vision {
                frame: Frame {
                    width: 336,
                    height: 336,
                },
            },
        });
        round_trip_from_worker(FromWorker::LanguageModelLoaded {
            device: "CARD10H".to_string(),
            resources: vec!["tokenizer.json".to_string()],
            kind: LanguageKind::Speech,
        });
        round_trip_from_worker(FromWorker::Transcribed {
            segments: vec![SpeechSegment {
                start_seconds: 0.0,
                end_seconds: 2.5,
                text: " Pump two is leaking.".to_string(),
            }],
        });
        round_trip_from_worker(FromWorker::Prompted {
            prompt_tokens: 12,
            cached_tokens: 30,
        });
        round_trip_from_worker(FromWorker::Counted { prompt_tokens: 17 });
        round_trip_from_worker(FromWorker::Piece {
            text: " pump".to_string(),
        });
        for end in [
            GenerationEnd::MaxTokens,
            GenerationEnd::Finished,
            GenerationEnd::Aborted,
        ] {
            round_trip_from_worker(FromWorker::Generated {
                end,
                pieces: 3,
                tool_calls: vec![GeneratedCall {
                    name: "read_tag".to_string(),
                    arguments: r#"{"tag":"PT-101"}"#.to_string(),
                }],
            });
        }
        round_trip_from_worker(FromWorker::Failed {
            message: "the card stopped".to_string(),
        });
    }

    fn settings() -> GenerationSettings {
        GenerationSettings {
            max_tokens: 64,
            temperature: 0.0,
            top_p: Some(0.95),
            top_k: Some(40),
            seed: Some(7),
        }
    }

    /// specs/0092 CLM-5.
    #[test]
    fn generation_settings_outside_the_runtimes_ranges_are_refused() {
        assert_eq!(settings().check(), Ok(()));
        let refused = |change: fn(&mut GenerationSettings)| {
            let mut changed = settings();
            change(&mut changed);
            changed.check().unwrap_err()
        };
        assert!(refused(|s| s.max_tokens = 0).contains("max_tokens"));
        assert!(refused(|s| s.temperature = -0.5).contains("temperature"));
        assert!(refused(|s| s.temperature = f32::NAN).contains("temperature"));
        assert!(refused(|s| s.top_p = Some(1.5)).contains("top_p"));
        assert!(refused(|s| s.top_k = Some(0)).contains("top_k"));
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
            body: br#"{"type":"started","version":1,"runtime":"runtime line 5","devices":[],"scan_failure":null,"extra":1}"#.to_vec(),
            blobs: Vec::new(),
        };
        assert!(packet.parse::<FromWorker>().is_err());
    }
}
