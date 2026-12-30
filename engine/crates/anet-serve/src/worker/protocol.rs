//! What the service and its worker say to each other (specs/0028, WRK-7).
//! Nothing here does I/O beyond a `Read` or a `Write` it is given, so the
//! decoder can be fuzzed on bytes alone.
//!
//! A packet is a JSON body followed by any number of binary parts (media,
//! vectors). It travels as frames of at most 64 KiB, each with the request
//! number, a kind and the payload length, checked before the payload is
//! read.

use anet_explain::CacheReport;
use anet_explain::TextCompletionRequest;
use anet_explain::chat::{CompletionRequest, MediaItem, MediaKind, Message};
use anet_explain::errors::{MediaKindName, Refusal};
use anet_explain::memory::CacheChoice;
use anet_explain::sampler_config::SamplerConfig;
use anet_explain::tool_conversation::{ToolCall, ToolConversation};
use anet_trust::Sha256Digest;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::num::NonZeroU32;

pub use anet_worker_channel::framing::{
    FRAME_HEADER_BYTES, MAX_FRAME_BYTES, MAX_FRAME_PAYLOAD_BYTES, Packet, PacketLimits,
    ProtocolError, WireFile, WireIdentity, read_packet, write_packet,
};

/// Version 2 adds the count and the reused prefix (specs/0050, RSP-10);
/// version 3 the refusal of a conversation too long for the context
/// (specs/0052, SFT-4); version 9 an answer's reasoning apart from its
/// text, a history message's reasoning and the reasoning effort
/// (specs/0139, RSN-12); version 10 the kind of a loaded model and the
/// rerank of a query against documents (specs/0149, RRK-10); version 11
/// the further parts of a split model (specs/0154, SPL-5); version 12 the
/// matrix library a load used (specs/0155, ACC-7); version 13 a request's
/// tools and the calls of its answer (specs/0170, TCL-2, TCL-5); version 14
/// whether a stopped completion's answer is complete (specs/0172, FIM-27);
/// version 15 the refusal of a conversation that keeps its turns
/// (specs/0171, CDA-22); version 16 an answer that may hold no call
/// (specs/0170, CNX-11); version 17 the precision of a chat model's cache
/// (specs/0173, KVC-9 and KVC-11); version 19 the seed an answer is drawn
/// with (specs/0015, SRV-25); version 20 the sampling settings as one struct
/// (specs/0183, CCO-9); version 21 whether an answer keeps room after its
/// thinking (specs/0184, RTA-1); version 22 reasoning that is read late
/// (specs/0190, THK-3); version 23 every effort by its own word (specs/0190,
/// THK-21).
pub const PROTOCOL_VERSION: u32 = 23;

const RGB_BYTES_PER_PIXEL: u64 = 3;
const BYTES_PER_SAMPLE: usize = std::mem::size_of::<f32>();

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "device", rename_all = "snake_case", deny_unknown_fields)]
pub enum WireDevice {
    Cpu { repack: bool },
    Gpu,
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
    /// The same conversation as a chat template with tools reads it
    /// (specs/0170, TCL-2).
    pub tools: Option<ToolConversation>,
    pub media: Vec<WireMedia>,
    pub sampler: SamplerConfig,
    pub max_response_tokens: Option<NonZeroU32>,
    pub refuse_without_room_for: Option<NonZeroU32>,
    pub template_variables: Option<HashMap<String, bool>>,
    pub fresh_context: bool,
    /// The principal the request was authorised for (specs/0063, PCH-2).
    pub owner: String,
}

/// The scheduling class a model's workers compute in (specs/0065, PRI-4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WirePriority {
    Idle,
    Normal,
}

impl WirePriority {
    pub fn of(priority: anet_trust::access::ServePriority) -> Self {
        match priority {
            anet_trust::access::ServePriority::Idle => Self::Idle,
            anet_trust::access::ServePriority::Normal => Self::Normal,
        }
    }

    pub fn compute_priority(self) -> anet_explain::ComputePriority {
        match self {
            Self::Idle => anet_explain::ComputePriority::Idle,
            Self::Normal => anet_explain::ComputePriority::Normal,
        }
    }
}

/// The store limit of one chat model: the site's figure where it set
/// one; otherwise the key-value state of one whole context of the model,
/// so the prompt a site sends most fits, within what the budget leaves
/// after the model's own load (specs/0077, EFM-10) and after room for a
/// second model (specs/0182, RFW-8). Whole megabytes, rounded down.
pub fn prefix_store_megabytes_for(
    configured: Option<u32>,
    one_context_state_bytes: u64,
    budget_bytes: u64,
    load_reservation_bytes: u64,
) -> u32 {
    if let Some(megabytes) = configured {
        return megabytes;
    }
    let room_after_the_load = budget_bytes.saturating_sub(load_reservation_bytes);
    let for_a_second_model = (budget_bytes / 8).min(room_after_the_load / 2);
    let bytes = one_context_state_bytes.min(room_after_the_load - for_a_second_model);
    u32::try_from(bytes >> 20).unwrap_or(u32::MAX)
}

/// How a chat model's engine thread is set up (specs/0063, specs/0065):
/// what the site's settings say about shared steps, stored prefixes,
/// waiting and the scheduling class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireEngineSettings {
    pub sequences: NonZeroU32,
    pub cached_prefixes: u32,
    pub prefix_store_megabytes: u32,
    pub compute_priority: WirePriority,
    pub max_waiting: u32,
    pub waiting_limit_seconds: u32,
    pub output_reserve_tokens: u32,
    pub prompt_chunk_tokens: u32,
    pub draft_tokens: u32,
    /// How the cache is kept, decided by the service for the load
    /// (specs/0173, KVC-9).
    pub cache: CacheChoice,
    pub completion_only: bool,
}

impl WireEngineSettings {
    /// The site's settings for one model, whose store limit was resolved
    /// for it by [`prefix_store_megabytes_for`].
    pub fn of(
        settings: &anet_trust::access::ServeSettings,
        prefix_store_megabytes: u32,
        cache: CacheChoice,
    ) -> Self {
        Self {
            sequences: NonZeroU32::new(settings.sequences_per_model).unwrap_or(NonZeroU32::MIN),
            cached_prefixes: settings.cached_prefixes_per_model,
            prefix_store_megabytes,
            compute_priority: WirePriority::of(settings.compute_priority),
            max_waiting: settings.max_queue,
            waiting_limit_seconds: settings.waiting_limit_seconds,
            output_reserve_tokens: settings.output_reserve_tokens,
            prompt_chunk_tokens: settings.prompt_chunk_tokens,
            draft_tokens: settings.draft_tokens,
            cache,
            completion_only: false,
        }
    }

    /// For a model that completes text only, whose completions may take the
    /// whole prefix store (specs/0172, FIM-29).
    pub fn for_completion_only(self, completion_only: bool) -> Self {
        Self {
            completion_only,
            ..self
        }
    }

    /// The host memory a chat model's stored prefixes may hold, which its
    /// load reserves (specs/0065, HPS-2 and HPS-8).
    pub fn prefix_store_bytes(self) -> u64 {
        if self.cached_prefixes == 0 {
            return 0;
        }
        u64::from(self.prefix_store_megabytes) << 20
    }

    pub fn for_context(self, context_cells: u32) -> anet_explain::engine_loop::EngineSettings {
        anet_explain::engine_loop::EngineSettings {
            context_cells,
            sequence_count: self.sequences,
            stored_prefixes: self.cached_prefixes,
            prefix_store_bytes: self.prefix_store_bytes(),
            max_waiting: self.max_waiting,
            waiting_limit: std::time::Duration::from_secs(u64::from(self.waiting_limit_seconds)),
            output_reserve_cells: self.output_reserve_tokens,
            prompt_chunk_beside_answers: self.prompt_chunk_tokens,
            max_draft_tokens: self.draft_tokens,
            cache: self.cache,
            completion_only: self.completion_only,
        }
    }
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
    ToolMarkerInToolText,
    ConversationTooLong { tokens: u64, context: u32 },
    NoRoomForTheAnswer { tokens: u64, context: u32 },
    UnreadableReasoningInHistory { message: u32 },
    NoChatTemplate,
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
            Refusal::ToolMarkerInToolText => Self::ToolMarkerInToolText,
            Refusal::ConversationTooLong { tokens, context } => {
                Self::ConversationTooLong { tokens, context }
            }
            Refusal::NoRoomForTheAnswer { tokens, context } => {
                Self::NoRoomForTheAnswer { tokens, context }
            }
            Refusal::UnreadableReasoningInHistory { message } => {
                Self::UnreadableReasoningInHistory { message }
            }
            Refusal::NoChatTemplate => Self::NoChatTemplate,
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
            WireRefusal::ToolMarkerInToolText => Self::ToolMarkerInToolText,
            WireRefusal::ConversationTooLong { tokens, context } => {
                Self::ConversationTooLong { tokens, context }
            }
            WireRefusal::NoRoomForTheAnswer { tokens, context } => {
                Self::NoRoomForTheAnswer { tokens, context }
            }
            WireRefusal::UnreadableReasoningInHistory { message } => {
                Self::UnreadableReasoningInHistory { message }
            }
            WireRefusal::NoChatTemplate => Self::NoChatTemplate,
        }
    }
}

/// Where a GPU load put the weights (specs/0126, MOE-14).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireGpuPlacement {
    pub host_expert_layers: u32,
    pub card_bytes: u64,
    pub host_bytes: u64,
}

impl From<anet_explain::memory::placement::GpuPlacement> for WireGpuPlacement {
    fn from(placement: anet_explain::memory::placement::GpuPlacement) -> Self {
        Self {
            host_expert_layers: placement.host_expert_layers,
            card_bytes: placement.card_bytes,
            host_bytes: placement.host_bytes,
        }
    }
}

impl From<WireGpuPlacement> for anet_explain::memory::placement::GpuPlacement {
    fn from(placement: WireGpuPlacement) -> Self {
        Self {
            host_expert_layers: placement.host_expert_layers,
            card_bytes: placement.card_bytes,
            host_bytes: placement.host_bytes,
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

/// What a loaded language model is for: chat, vectors or a reranker's
/// scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireModelKind {
    Chat,
    Embedding,
    Reranking,
}

impl WireModelKind {
    pub fn of_role(role: &anet_trust::ModelRole) -> Self {
        if role.is_reranking() {
            Self::Reranking
        } else if role.is_embedding() {
            Self::Embedding
        } else {
            Self::Chat
        }
    }

    /// A context that pools each input whole, with no prefix store.
    pub fn is_pooled(self) -> bool {
        matches!(self, Self::Embedding | Self::Reranking)
    }
}

/// One document's score, the tokens its pair took and whether it was cut.
/// The score travels as the bits of its `f32`, so the service reads the
/// exact value the worker computed and the message keeps its `Eq`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireRankedDocument {
    pub score_bits: u32,
    pub tokens: u32,
    pub truncated: bool,
}

/// What a rerank failure is the fault of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum WireRankFault {
    Document { index: u32 },
    Query {},
    Engine {},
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
        kind: WireModelKind,
        device: WireDevice,
        context_tokens: u32,
        engine: WireEngineSettings,
        bundle: Sha256Digest,
        version: u64,
        entry: WireFile,
        /// A split model's parts after `entry`, in order; empty for a model
        /// in one file (specs/0154, SPL-5).
        parts: Vec<WireFile>,
        projector: Option<WireProjector>,
    },
    Unload {
        name: String,
    },
    Complete {
        name: String,
        request: Box<WireCompletion>,
    },
    /// A completion of a text that no chat template writes (specs/0172).
    CompleteText {
        name: String,
        request: Box<TextCompletionRequest>,
    },
    /// Counts the tokens of a completion request without running it
    /// (specs/0050, RSP-8); the media follow as for `Complete`.
    Count {
        name: String,
        request: Box<WireCompletion>,
    },
    /// Ends the completion that carries the same request number.
    Stop {
        /// The caller has the whole answer, as at a stop string, so it is
        /// kept as one the model ended (specs/0172, FIM-27); otherwise the
        /// caller left (FIM-28).
        answer_is_complete: bool,
    },
    Embed {
        name: String,
        inputs: Vec<String>,
    },
    Rerank {
        name: String,
        query: String,
        documents: Vec<String>,
        max_tokens_per_doc: Option<u32>,
        truncate: bool,
    },
    /// Drop the cached prefixes of a principal from a loaded language
    /// model (specs/0063, PCH-8). It has no answer.
    ForgetOwner {
        name: String,
        owner: String,
    },
    /// An empty struct variant, not a unit one, so unknown fields are
    /// refused (serde ignores `deny_unknown_fields` on unit variants;
    /// specs/0067).
    Shutdown {},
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
        flash_attention: String,
        /// What the worker's large CPU matrix multiplies run through
        /// (specs/0155, ACC-7).
        matrix_library: String,
        projector: Option<WireProjectorFacts>,
        // Boxed so the message stays small; the wire form is the same.
        gpu_placement: Option<Box<WireGpuPlacement>>,
        /// The worker read the model's files and holds none of them, so the
        /// service may let go of its verified copy (specs/0126, MOE-18).
        files_released: bool,
        /// How the worker's runtime made a chat model's cache (specs/0173,
        /// KVC-11).
        cache: Option<CacheReport>,
    },
    LoadFailed {
        error: String,
        /// The worker's own budget refused, the second line of WRK-13.
        budget: bool,
    },
    Unloaded {},
    Started {
        prompt_tokens: u32,
        /// The prompt's tokens kept from the context (specs/0050, RSP-5).
        cached_tokens: u32,
        /// The worker reads the answer's tool calls (specs/0170, TCL-1).
        reads_tool_calls: bool,
    },
    Counted {
        input_tokens: u32,
    },
    CountFailed {
        refusal: Option<WireRefusal>,
        error: String,
    },
    StartFailed {
        refusal: Option<WireRefusal>,
        /// How many requests already waited, when that is why the request
        /// was not taken (specs/0063, SCH-8).
        #[serde(default)]
        queue_full_waiting: Option<u32>,
        error: String,
    },
    Token {
        text: String,
    },
    /// One token's reasoning text, kept apart from the answer's text
    /// (specs/0139, RSN-12).
    Reasoning {
        text: String,
    },
    /// Answer text that was held back as a possible tool call and is none;
    /// its tokens were sent already (specs/0170, TCL-5).
    HeldText {
        text: String,
    },
    /// Reasoning whose tokens were sent already (specs/0190, THK-3).
    HeldReasoning {
        text: String,
    },
    /// One whole tool call, beside the tokens that wrote it.
    ToolCall {
        call: ToolCall,
    },
    Finished {
        /// The answer ended because the context had no cell left for its
        /// next token (specs/0063, SCH-10).
        at_context_limit: bool,
        /// The answer's tokens that were reasoning, markers and headers
        /// included (specs/0077, EFM-9; specs/0139, RSN-10).
        reasoning_tokens: u32,
    },
    Refused {
        refusal: WireRefusal,
    },
    /// The completion ended without finishing.
    Failed {
        error: String,
    },
    /// The unit vector is the packet's one binary part.
    /// The tokens of each input in order; the one binary part holds their
    /// vectors one after another, all of the same length.
    Embedded {
        tokens: Vec<u32>,
    },
    EmbedFailed {
        /// The place of the input that is itself at fault (VEN-23); none
        /// when the engine is.
        faulty_input: Option<u32>,
        error: String,
    },
    /// Each document's score in the request's order.
    Reranked {
        documents: Vec<WireRankedDocument>,
    },
    RerankFailed {
        fault: WireRankFault,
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
            tools: request.tools,
            media,
            sampler: request.sampler_config,
            max_response_tokens: request.max_response_tokens,
            refuse_without_room_for: request.refuse_without_room_for,
            template_variables: request.template_variables,
            fresh_context: request.fresh_context,
            owner: request.owner,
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
        tools: wire.tools,
        media,
        sampler_config: wire.sampler,
        max_response_tokens: wire.max_response_tokens,
        refuse_without_room_for: wire.refuse_without_room_for,
        template_variables: wire.template_variables,
        fresh_context: wire.fresh_context,
        owner: wire.owner,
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
            tools: None,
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
            refuse_without_room_for: None,
            owner: "application".to_string(),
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

    /// specs/0136 and specs/0184: a thinking budget and the wish for room to
    /// answer reach the worker as the request set them.
    #[test]
    fn the_limits_on_thinking_survive_the_wire() {
        let request = CompletionRequest {
            system_prompt: None,
            history: Vec::new(),
            user_message: "now".to_string(),
            tools: None,
            media: Vec::new(),
            sampler_config: SamplerConfig::default()
                .with_thinking_budget(64)
                .keeping_room_to_answer(),
            max_response_tokens: NonZeroU32::new(9),
            template_variables: None,
            fresh_context: false,
            refuse_without_room_for: None,
            owner: "application".to_string(),
        };
        let (wire, blobs) = encode_completion(request);
        let json = serde_json::to_vec(&wire).unwrap();
        let back: WireCompletion = serde_json::from_slice(&json).unwrap();
        let decoded = decode_completion(back, blobs).unwrap();
        assert_eq!(decoded.sampler_config.thinking_budget, Some(64));
        assert!(decoded.sampler_config.keeps_room_to_answer);
    }

    /// specs/0015, SRV-25: the worker draws with the request's seed, and a
    /// message that lost it is refused rather than drawn with another.
    #[test]
    fn a_seed_survives_the_wire() {
        let sampler = SamplerConfig::default().with_seed(7);
        let mut json = serde_json::to_value(&sampler).unwrap();
        let back: SamplerConfig = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(back.seed, 7);
        json.as_object_mut().unwrap().remove("seed");
        assert!(serde_json::from_value::<SamplerConfig>(json).is_err());
    }

    /// The fuzzer starts from requests that decode, or it never gets past
    /// their parsing.
    #[test]
    fn the_fuzzers_requests_decode() {
        const LIMITS: PacketLimits = PacketLimits {
            max_bytes: 1 << 20,
            max_parts: 4,
        };
        for mut seed in [
            include_bytes!("../../fuzz/seeds/worker_protocol/complete").as_slice(),
            include_bytes!("../../fuzz/seeds/worker_protocol/complete_with_reasoning").as_slice(),
        ] {
            let packet = read_packet(&mut seed, &LIMITS).unwrap();
            let ServiceMessage::Complete { request, .. } = packet.parse().unwrap() else {
                panic!("not a completion");
            };
            decode_completion(*request, packet.blobs).unwrap();
        }
    }

    /// RRK-10: a rerank and its answer cross the wire unchanged, the score
    /// bit for bit, and a fault keeps who is at fault.
    #[test]
    fn a_rerank_crosses_the_wire_exactly() {
        let score = 0.123_456_79_f32;
        for message in [
            WorkerMessage::Reranked {
                documents: vec![WireRankedDocument {
                    score_bits: score.to_bits(),
                    tokens: 41,
                    truncated: true,
                }],
            },
            WorkerMessage::RerankFailed {
                fault: WireRankFault::Document { index: 3 },
                error: "too long".to_string(),
            },
            WorkerMessage::RerankFailed {
                fault: WireRankFault::Query {},
                error: "no room".to_string(),
            },
        ] {
            let json = serde_json::to_vec(&message).unwrap();
            assert_eq!(
                serde_json::from_slice::<WorkerMessage>(&json).unwrap(),
                message
            );
        }
        let request = ServiceMessage::Rerank {
            name: "reranker".to_string(),
            query: "seal".to_string(),
            documents: vec!["a".to_string(), "b".to_string()],
            max_tokens_per_doc: Some(64),
            truncate: false,
        };
        let json = serde_json::to_vec(&request).unwrap();
        let ServiceMessage::Rerank {
            documents,
            max_tokens_per_doc,
            truncate,
            ..
        } = serde_json::from_slice::<ServiceMessage>(&json).unwrap()
        else {
            panic!("not a rerank");
        };
        assert_eq!(documents, vec!["a", "b"]);
        assert_eq!(max_tokens_per_doc, Some(64));
        assert!(!truncate);
        assert!(
            serde_json::from_str::<WorkerMessage>(
                r#"{"type":"rerank_failed","fault":{"type":"document"},"error":"x"}"#
            )
            .is_err()
        );
    }

    /// specs/0139 RSN-12: reasoning crosses the channel as its own message,
    /// a message of no known kind is refused, and a history message's
    /// reasoning and the effort reach the worker.
    #[test]
    fn reasoning_crosses_the_wire_apart_from_the_answer() {
        let piece = WorkerMessage::Reasoning {
            text: "Two and two.".to_string(),
        };
        let json = serde_json::to_vec(&piece).unwrap();
        assert_eq!(
            serde_json::from_slice::<WorkerMessage>(&json).unwrap(),
            piece
        );
        for unknown in [
            r#"{"type":"reasonings","text":"x"}"#,
            r#"{"type":"reasoning","text":"x","part":"answer"}"#,
            r#"{"type":"reasoning"}"#,
        ] {
            assert!(
                serde_json::from_str::<WorkerMessage>(unknown).is_err(),
                "{unknown}"
            );
        }

        let request = CompletionRequest {
            system_prompt: None,
            history: vec![Message::new_assistant_with_reasoning(
                "4".to_string(),
                Some("Two and two.".to_string()),
            )],
            user_message: "now".to_string(),
            tools: None,
            media: Vec::new(),
            sampler_config: SamplerConfig::default()
                .with_reasoning_effort(anet_explain::sampler_config::ReasoningEffort::Low),
            max_response_tokens: NonZeroU32::new(9),
            template_variables: None,
            fresh_context: false,
            refuse_without_room_for: None,
            owner: "application".to_string(),
        };
        let (wire, blobs) = encode_completion(request);
        let json = serde_json::to_vec(&wire).unwrap();
        let back: WireCompletion = serde_json::from_slice(&json).unwrap();
        let decoded = decode_completion(back, blobs).unwrap();
        assert_eq!(decoded.history[0].reasoning(), Some("Two and two."));
        assert_eq!(
            decoded.sampler_config.reasoning_effort,
            Some(anet_explain::sampler_config::ReasoningEffort::Low)
        );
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
            Refusal::UnreadableReasoningInHistory { message: 3 },
        ] {
            let wire = WireRefusal::from(refusal);
            let json = serde_json::to_vec(&wire).unwrap();
            let back: WireRefusal = serde_json::from_slice(&json).unwrap();
            assert_eq!(Refusal::from(back).to_string(), refusal.to_string());
        }
    }

    #[test]
    fn messages_without_fields_refuse_unknown_fields_and_keep_their_wire_form() {
        assert_eq!(
            serde_json::to_string(&ServiceMessage::Shutdown {}).unwrap(),
            r#"{"type":"shutdown"}"#
        );
        assert_eq!(
            serde_json::to_string(&WorkerMessage::Unloaded {}).unwrap(),
            r#"{"type":"unloaded"}"#
        );
        assert!(serde_json::from_str::<ServiceMessage>(r#"{"type":"shutdown"}"#).is_ok());
        assert!(serde_json::from_str::<ServiceMessage>(r#"{"type":"shutdown","x":1}"#).is_err());
        assert_eq!(
            serde_json::from_str::<WorkerMessage>(r#"{"type":"unloaded"}"#).unwrap(),
            WorkerMessage::Unloaded {}
        );
        assert!(serde_json::from_str::<WorkerMessage>(r#"{"type":"unloaded","x":1}"#).is_err());
    }

    /// specs/0172, FIM-27 and FIM-28: a stop says whether the answer is
    /// complete, and one that does not say is refused.
    #[test]
    fn a_stop_says_whether_the_answer_is_complete() {
        for answer_is_complete in [true, false] {
            let written =
                serde_json::to_string(&ServiceMessage::Stop { answer_is_complete }).unwrap();
            assert_eq!(
                written,
                format!(r#"{{"type":"stop","answer_is_complete":{answer_is_complete}}}"#)
            );
            assert!(matches!(
                serde_json::from_str::<ServiceMessage>(&written),
                Ok(ServiceMessage::Stop { answer_is_complete: read }) if read == answer_is_complete
            ));
        }
        for refused in [
            r#"{"type":"stop"}"#,
            r#"{"type":"stop","answer_is_complete":true,"x":1}"#,
        ] {
            assert!(
                serde_json::from_str::<ServiceMessage>(refused).is_err(),
                "{refused}"
            );
        }
    }
}

#[cfg(test)]
mod prefix_store_sizing_tests {
    use super::prefix_store_megabytes_for;

    const MIB: u64 = 1 << 20;

    /// specs/0077 EFM-10: a site's own figure stands; unset, the store
    /// holds one context's state, within what the budget leaves after the
    /// load, in whole megabytes.
    #[test]
    fn the_store_limit_follows_the_model_within_the_budget() {
        assert_eq!(
            prefix_store_megabytes_for(Some(64), 900 * MIB, 2048 * MIB, 1500 * MIB),
            64
        );
        assert_eq!(
            prefix_store_megabytes_for(Some(0), 900 * MIB, 2048 * MIB, 100 * MIB),
            0
        );
        assert_eq!(
            prefix_store_megabytes_for(None, 448 * MIB, 16384 * MIB, 1500 * MIB),
            448
        );
        assert_eq!(
            prefix_store_megabytes_for(None, 900 * MIB, 2048 * MIB, 1500 * MIB),
            548 - 256
        );
        assert_eq!(
            prefix_store_megabytes_for(None, 900 * MIB, 2048 * MIB, 1948 * MIB),
            50
        );
        assert_eq!(
            prefix_store_megabytes_for(None, 900 * MIB, 1024 * MIB, 1500 * MIB),
            0
        );
        assert_eq!(prefix_store_megabytes_for(None, MIB - 1, 16384 * MIB, 0), 0);
    }
}
