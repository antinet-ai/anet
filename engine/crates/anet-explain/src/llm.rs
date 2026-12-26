use crate::budget::{EngineBudget, MemoryReservation};
use crate::cache_decision::{fits_on_gpu, CacheRequest};
use crate::context_facts::CacheReport;
use crate::drafter_fit::DrafterMismatch;
use crate::drafter_plan::{DrafterDevice, DrafterLeftOut, DrafterPlan, PlannedDrafter};
use crate::drafter_slot::{DrafterReport, DrafterSlot, DrafterState};
use crate::errors::{
    GrammarEngineError, InitWorkerError, LoadModelError, MemoryError, ProjectorError,
};
use crate::grammar_engine::GrammarEngine;
use crate::memory;
use crate::memory::{CacheChoice, CachePrecision, CpuLoad, CpuWeights, WeightFiles};
pub use crate::memory::{ContextUse, LoadReservation, ServingContext};
use crate::tokenizer::ProjectorCapabilities;
use anet_lm::backend::LmBackend;
use anet_lm::batch::LmBatch;
use anet_lm::context::params::{LmContextParams, LmPoolingType};
use anet_lm::context::LmContext;
use anet_lm::model::params::LmModelParams;
use anet_lm::model::LmModel;
use anet_lm::token::LmToken;
use anet_trust::errors::SecurityLogError;
use anet_trust::{
    Action, BundleKind, ModelRole, Resource, SecurityEvent, SecurityEventKind, SecurityLog,
    Session, Sha256Digest, VerifiedBundle, VerifiedDrafter,
};
use lazy_static::lazy_static;
use std::num::NonZeroU32;
use std::pin::pin;
use std::sync::{Arc, LazyLock, Mutex};
use tracing::{error, info, info_span, warn};

#[derive(Debug)]
pub(crate) struct GlobalInferenceLockToken;
lazy_static! {
    pub(crate) static ref GLOBAL_INFERENCE_LOCK: Mutex<GlobalInferenceLockToken> =
        Mutex::new(GlobalInferenceLockToken);
}

pub(crate) static LM_BACKEND: LazyLock<LmBackend> =
    LazyLock::new(|| LmBackend::init().expect("Failed to initialize runtime backend"));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeDevice {
    /// `repack` lets the runtime's CPU backend repack weights into its own
    /// layout for speed, at the cost of a second copy of every repacked
    /// tensor (specs/0022, MEM-8).
    Cpu { repack: bool },
    /// `serving` is the context the model will be served with, which a GPU
    /// load leaves room for on the card (specs/0126, MOE-9).
    Gpu { serving: ServingContext },
}

/// A GPU device for tests that load one model with a small chat context.
#[cfg(test)]
pub(crate) fn test_gpu_device() -> ComputeDevice {
    ComputeDevice::Gpu {
        serving: ServingContext {
            tokens: 512,
            context_use: ContextUse::Chat {
                sequences: std::num::NonZeroU32::MIN,
                precision: CachePrecision::Full,
            },
        },
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placement {
    Cpu,
    Gpu { device_index: usize },
}

/// Whether a context uses the runtime's flash attention (specs/0063, KVM-2).
/// It is switched on for the CPU, where the benchmark at the pinned
/// The runtime measured it faster. For a GPU no run of ours has compared the
/// two, so the runtime keeps choosing by what the device's backend supports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlashAttention {
    On,
    ChosenByRuntime,
    /// What the runtime turned out to have chosen (specs/0173, KVC-2).
    Off,
}

/// What the CPU's large matrix multiplies run through (specs/0155, ACC-7):
/// Accelerate where the runtime registered its BLAS device, which it does
/// only where Accelerate can be held to the engine's threads, and the
/// runtime's own kernels elsewhere.
pub fn cpu_matrix_library() -> &'static str {
    if cpu_blas_registered() {
        "accelerate on the calling thread"
    } else {
        "runtime kernels"
    }
}

/// Whether the runtime registered its BLAS device in this process.
pub fn cpu_blas_registered() -> bool {
    static REGISTERED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *REGISTERED.get_or_init(|| {
        anet_lm::list_runtime_backend_devices()
            .iter()
            .any(|device| {
                device.device_type == anet_lm::LmBackendDeviceType::Accelerator
                    && device.backend == "BLAS"
            })
    })
}

impl FlashAttention {
    pub(crate) fn for_placement(placement: Placement) -> Self {
        match placement {
            Placement::Cpu => Self::On,
            Placement::Gpu { .. } => Self::ChosenByRuntime,
        }
    }

    pub(crate) fn policy(self) -> anet_lm_sys::lm_flash_attn_type {
        match self {
            Self::On => anet_lm_sys::LM_FLASH_ATTN_TYPE_ENABLED,
            Self::ChosenByRuntime => anet_lm_sys::LM_FLASH_ATTN_TYPE_AUTO,
            Self::Off => anet_lm_sys::LM_FLASH_ATTN_TYPE_DISABLED,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::ChosenByRuntime => "chosen by the runtime",
            Self::Off => "off",
        }
    }
}

#[derive(Debug)]
pub struct Model {
    pub(crate) language_model: LmModel,
    /// The bundle's `mmproj.gguf`, opened beside the model (specs/0026).
    projector: Option<Projector>,
    /// The bundle's `draft.gguf`, loaded beside the model's chat context
    /// (specs/0146 and specs/0174).
    drafter: DrafterSlot,
    digest: Sha256Digest,
    version: u64,
    pub(crate) placement: Placement,
    /// Where a GPU load put the weights (specs/0126, MOE-14).
    gpu_placement: Option<memory::placement::GpuPlacement>,
    /// Whether the load read the file and let it go, so nothing maps it
    /// (specs/0126, MOE-17).
    files_released: bool,
    pub(crate) n_threads: i32,
    pub(crate) budget: Arc<EngineBudget>,
    shape: memory::ModelShape,
    model_memory: memory::ModelMemory,
    /// The scoring head the file carries, read from its header at load, so
    /// a reranker is checked in every runtime that loads it (RRK-2).
    rank_head: crate::rank::RankHead,
    /// The model's vocabulary as the grammar engine reads it and the
    /// grammars compiled against it, made at the first request with a
    /// grammar (specs/0063, GRD-8).
    grammar_engine: std::sync::OnceLock<Result<GrammarEngine, String>>,
    reserved_bytes: u64,
    // Dropped after the model, so the bytes go back once they are free
    // (specs/0004, CAP-3).
    _memory: MemoryReservation,
    // Fields drop in order, so the model is gone before its file is
    // unpinned, and nobody can write the file while the model maps it
    // (specs/0002, WIN-9).
    #[cfg(windows)]
    _verified_files: Box<dyn ModelFiles>,
}

/// A projector loaded beside its model (specs/0026, VIS-1).
pub struct Projector {
    context: anet_lm::mtmd::MtmdContext,
    info: ProjectorInfo,
}

impl std::fmt::Debug for Projector {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Projector")
            .field("info", &self.info)
            .finish()
    }
}

/// What a projector's header and the runtime say about it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectorInfo {
    pub digest: Sha256Digest,
    pub projector_type: String,
    pub tensor_bytes: u64,
    pub capabilities: ProjectorCapabilities,
}

/// The name of the projector file a bundle may list beside its entry.
pub const PROJECTOR_FILE_NAME: &str = "mmproj.gguf";

/// The header facts of a projector, read before anything is reserved.
struct ProjectorHeader {
    tensor_bytes: u64,
    projector_type: String,
}

fn read_projector_header(
    files: &dyn ModelFiles,
) -> Result<Option<ProjectorHeader>, ProjectorError> {
    let Some(projector) = files.projector() else {
        return Ok(None);
    };
    let header = anet_gguf::read(projector.path)?;
    let architecture =
        header
            .string("general.architecture")?
            .ok_or(ProjectorError::MissingKey {
                key: "general.architecture",
            })?;
    if architecture != "clip" {
        return Err(ProjectorError::NotClip {
            architecture: architecture.to_string(),
        });
    }
    // Older projectors name their type under `clip`, newer ones under the
    // encoder they carry (`clip.vision` or `clip.audio`).
    let mut projector_type = None;
    for key in [
        "clip.projector_type",
        "clip.vision.projector_type",
        "clip.audio.projector_type",
    ] {
        if let Some(value) = header.string(key)? {
            projector_type = Some(value.to_string());
            break;
        }
    }
    let projector_type = projector_type.ok_or(ProjectorError::MissingKey {
        key: "clip.projector_type (or clip.vision.projector_type, clip.audio.projector_type)",
    })?;
    let vision = header.bool("clip.has_vision_encoder")?.unwrap_or(false);
    let audio = header.bool("clip.has_audio_encoder")?.unwrap_or(false);
    if !vision && !audio {
        return Err(ProjectorError::NoEncoder);
    }
    let mut tensor_bytes = 0u64;
    for tensor in &header.tensors {
        tensor_bytes =
            tensor_bytes.saturating_add(anet_gguf::tensor_bytes(tensor.anet_type, &tensor.dims)?);
    }
    Ok(Some(ProjectorHeader {
        tensor_bytes,
        projector_type,
    }))
}

impl Model {
    pub fn max_ctx(&self) -> u32 {
        self.language_model.n_ctx_train()
    }

    /// The drafter loaded beside the model and not freed since (specs/0146
    /// and specs/0174).
    pub fn drafter(&self) -> Option<Arc<crate::drafter::DrafterModel>> {
        self.drafter.loaded()
    }

    pub(crate) fn drafter_slot(&self) -> &DrafterSlot {
        &self.drafter
    }

    /// The projector the bundle carries, if any (specs/0026, VIS-8).
    pub fn projector(&self) -> Option<&ProjectorInfo> {
        self.projector.as_ref().map(|projector| &projector.info)
    }

    pub(crate) fn projector_context(
        &self,
    ) -> Option<(&anet_lm::mtmd::MtmdContext, ProjectorCapabilities)> {
        self.projector
            .as_ref()
            .map(|projector| (&projector.context, projector.info.capabilities))
    }

    pub fn budget(&self) -> &Arc<EngineBudget> {
        &self.budget
    }

    /// What the load's record states about where and with what the model
    /// runs.
    pub fn loaded_facts(&self) -> LoadedFacts {
        LoadedFacts {
            device: format!("{:?}", self.placement),
            flash_attention: FlashAttention::for_placement(self.placement)
                .as_str()
                .to_string(),
            matrix_library: cpu_matrix_library().to_string(),
            projector: self.projector().cloned(),
            drafter: self.drafter.report(),
            gpu_placement: self.gpu_placement,
            files_released: self.files_released,
            cache: None,
        }
    }

    /// The model's grammar engine, set up on first use.
    pub(crate) fn grammar_engine(&self) -> Result<&GrammarEngine, GrammarEngineError> {
        self.grammar_engine
            .get_or_init(|| {
                GrammarEngine::for_model(&self.language_model).map_err(|error| error.to_string())
            })
            .as_ref()
            .map_err(|message| GrammarEngineError::Vocabulary(message.clone()))
    }

    /// What the header says about the model's caches (specs/0022).
    pub fn shape(&self) -> &memory::ModelShape {
        &self.shape
    }

    pub fn rank_head(&self) -> &crate::rank::RankHead {
        &self.rank_head
    }

    /// The weights and repack copies the load was estimated at (MEM-2,
    /// MEM-3).
    pub fn model_memory(&self) -> &memory::ModelMemory {
        &self.model_memory
    }

    /// The bytes the load reserved from the budget (MEM-6).
    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    /// What a context of `n_ctx` tokens for one request at a time will
    /// reserve on this model.
    pub fn context_memory(&self, n_ctx: u32) -> Result<memory::ContextMemory, MemoryError> {
        memory::context_memory(
            &self.shape,
            &memory::ContextLayout::chat(
                n_ctx,
                self.shape.context_sequences(NonZeroU32::MIN),
                FlashAttention::for_placement(self.placement),
            ),
        )
    }

    /// The digest of the bundle the model was loaded from (specs/0012,
    /// EXP-11).
    pub fn digest(&self) -> Sha256Digest {
        self.digest
    }

    /// The manifest version of the bundle the model was loaded from.
    pub fn version(&self) -> u64 {
        self.version
    }

    // ----- read-only facts about the model, for the coverage tool
    // (specs/0021, COV-2 to COV-4) -----

    /// A string value of the GGUF metadata, `None` when the key is absent
    /// or not a string.
    pub fn metadata(&self, key: &str) -> Option<String> {
        self.language_model.meta_val_str(key).ok()
    }

    pub fn architecture(&self) -> Option<String> {
        self.metadata("general.architecture")
    }

    pub fn parameter_count(&self) -> u64 {
        self.language_model.n_params()
    }

    /// The bytes of the model's tensors as the runtime counts them.
    pub fn tensor_bytes(&self) -> u64 {
        self.language_model.size()
    }

    pub fn vocabulary_size(&self) -> i32 {
        self.language_model.n_vocab()
    }

    pub fn bos_token_id(&self) -> i32 {
        self.language_model.token_bos().0
    }

    pub fn eos_token_id(&self) -> i32 {
        self.language_model.token_eos().0
    }

    pub fn has_chat_template(&self) -> bool {
        self.language_model.chat_template(None).is_ok()
    }

    /// Up to `limit` control tokens of the vocabulary with their text,
    /// skipping BOS and EOS, in id order. The text is what the tokenizer
    /// reads back as that token, so a message spelling it tests the
    /// refusal of specs/0018.
    pub fn control_tokens(&self, limit: usize) -> Vec<(i32, String)> {
        let bos = self.language_model.token_bos();
        let eos = self.language_model.token_eos();
        let mut found = Vec::new();
        for id in 0..self.language_model.n_vocab() {
            if found.len() >= limit {
                break;
            }
            let token = LmToken::new(id);
            if token == bos
                || token == eos
                || !crate::tokenizer::is_control_token(&self.language_model, token)
            {
                continue;
            }
            let mut decoder = encoding_rs::UTF_8.new_decoder();
            if let Ok(text) = self
                .language_model
                .token_to_piece(token, &mut decoder, true, None)
            {
                if !text.is_empty() {
                    found.push((id, text));
                }
            }
        }
        found
    }
}

/// Where a load puts the weights and what it holds of the budget while
/// loading and afterwards.
struct WeightsPlan {
    model_memory: memory::ModelMemory,
    device: PlannedDevice,
    /// Whether the runtime maps the model file; otherwise it reads it into
    /// its own buffers and the file can be let go after the load.
    use_mmap: bool,
    /// What the weights hold of the budget while the files are open.
    loading_bytes: u64,
    /// What they hold once the files are let go; equal to `loading_bytes`
    /// when the load maps the file.
    held_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlannedDevice {
    Cpu {
        repack: bool,
    },
    Gpu {
        device_index: usize,
        placement: memory::placement::GpuPlacement,
    },
}

/// A CPU load holds the weights once plus the copies the runtime's CPU
/// kernels repack, estimated from the header for the way the pinned
/// The runtime was built (specs/0022, MEM-6). Mapping the file beside
/// repacked copies would hold those weights twice for the model's life, so
/// such a load reads the file instead and lets it go once loaded, a sealed
/// copy included (specs/0126, MOE-19; specs/0163, WHO-1). A GPU
/// load is placed by `plan_gpu_placement`; a whole model holds the sealed
/// copy while loading and whatever stays on the host afterwards, which the
/// file bounds (specs/0004), and a split one holds the copy while loading
/// and its host-side weights afterwards (MOE-8, MOE-12).
fn plan_weights(
    header: &anet_gguf::GgufHeader,
    has_experts: bool,
    shape: &memory::ModelShape,
    files: &dyn ModelFiles,
    device: ComputeDevice,
) -> Result<WeightsPlan, LoadModelError> {
    match device {
        ComputeDevice::Cpu { repack } => {
            let (model_memory, weights) = plan_cpu_weights(header, files, repack)?;
            Ok(WeightsPlan {
                model_memory,
                device: PlannedDevice::Cpu { repack },
                use_mmap: weights.use_mmap,
                loading_bytes: weights.loading_bytes,
                held_bytes: weights.held_bytes,
            })
        }
        ComputeDevice::Gpu { serving } => {
            let chunk_stream_bytes = verified_chunk_stream_bytes(files);
            let entry_bytes = model_bytes_of(files)?;
            let sealed = files.is_sealed_in_memory();
            let memory::GpuCard {
                device_index,
                facts: card,
                ..
            } = memory::gpu_card()?;
            let context_bytes =
                memory::plan_serving_context(shape, serving, FlashAttention::ChosenByRuntime)?
                    .memory
                    .reservation();
            let placement = memory::placement::plan_gpu_placement(
                &header.tensors,
                has_experts,
                entry_bytes,
                context_bytes,
                card,
            )?;
            let estimate = memory::ModelMemory {
                weights: header.tensors.iter().map(|tensor| tensor.bytes).sum(),
                repack: 0,
                repacked_tensors: 0,
                repacked_source: 0,
                largest_repacked: 0,
                tied_output_copy: 0,
                matrix_work: 0,
            };
            let device = PlannedDevice::Gpu {
                device_index,
                placement,
            };
            if placement.splits_experts() {
                let held_bytes = memory::with_margin(placement.host_bytes);
                // A chunk-verified entry is read in place, so only one chunk
                // and the digest list sit beside the host experts while the
                // model loads, not a whole sealed copy (specs/0140, TBR-4).
                let beside_held = match chunk_stream_bytes {
                    Some(stream_bytes) => stream_bytes,
                    None if sealed => entry_bytes,
                    None => 0,
                };
                return Ok(WeightsPlan {
                    model_memory: estimate,
                    device,
                    use_mmap: false,
                    loading_bytes: beside_held.saturating_add(held_bytes),
                    held_bytes,
                });
            }
            let reserved_bytes =
                memory::gpu_model_reservation(entry_bytes, card.shares_host_memory);
            // After offloading, the runtime keeps the CPU-side tensors mapped,
            // and a mapped fragment keeps the whole sealed copy resident.
            // Without mmap the weights are read into their own buffers and
            // the file is closed, so the copy is freed when the files drop.
            // Loading then briefly holds the copy plus the CPU-side tensors,
            // which the runtime puts in page-locked host buffers.
            Ok(WeightsPlan {
                model_memory: estimate,
                device,
                use_mmap: !sealed && chunk_stream_bytes.is_none(),
                loading_bytes: reserved_bytes.saturating_add(chunk_stream_bytes.unwrap_or(0)),
                held_bytes: reserved_bytes,
            })
        }
    }
}

fn plan_cpu_weights(
    header: &anet_gguf::GgufHeader,
    files: &dyn ModelFiles,
    repack: bool,
) -> Result<(memory::ModelMemory, CpuWeights), MemoryError> {
    let estimate = memory::model_memory(header, &memory::RepackCpu::of_build(), repack)?;
    let weight_files = match verified_chunk_stream_bytes(files) {
        Some(stream_bytes) => WeightFiles::VerifiedChunks { stream_bytes },
        None if files.is_sealed_in_memory() => WeightFiles::SealedCopies {
            bytes: model_bytes_of(files)?,
        },
        None => WeightFiles::InPlace,
    };
    Ok((estimate, CpuWeights::of(&estimate, weight_files)))
}

/// What decides the precision of a CPU load's cache (specs/0173, KVC-9).
pub(crate) fn plan_cpu_load(
    files: &dyn ModelFiles,
    repack: bool,
) -> Result<CpuLoad, LoadModelError> {
    let header = read_header(files)?;
    let experts = anet_gguf::experts::expert_layout(&header).map_err(MemoryError::from)?;
    let (_, weights) = plan_cpu_weights(&header, files, repack)?;
    Ok(CpuLoad {
        shape: memory::ModelShape::from_header(&header)?,
        has_experts: experts.is_some(),
        weights,
        projector_tensor_bytes: read_projector_header(files)?
            .map(|projector| projector.tensor_bytes),
    })
}

/// What a GPU load would hold of the card and of the budget.
pub(crate) struct GpuPlan {
    pub shape: memory::ModelShape,
    pub model_bytes: u64,
    pub kept_model_bytes: u64,
    pub card_weight_bytes: u64,
    pub card_free_bytes: u64,
}

pub(crate) fn decide_cache_on_gpu(
    files: &dyn ModelFiles,
    request: &CacheRequest,
) -> Result<CacheChoice, LoadModelError> {
    let header = read_header(files)?;
    let experts = anet_gguf::experts::expert_layout(&header).map_err(MemoryError::from)?;
    let shape = memory::ModelShape::from_header(&header)?;
    let card = memory::gpu_card()?;
    let need_for_full = memory::precision::need_for_full_precision(&shape, Some(&card.backend));
    let kind = memory::ModelKind::of(&shape, experts.is_some());
    memory::precision::choose_precision(request.setting, kind, need_for_full, |precision| {
        fits_on_card(&header, files, card.facts.free_bytes, request, precision)
    })
}

pub(crate) fn fits_on_gpu_from_files(
    files: &dyn ModelFiles,
    request: &CacheRequest,
    precision: CachePrecision,
) -> Result<bool, LoadModelError> {
    let card = memory::gpu_card()?;
    fits_on_card(
        &read_header(files)?,
        files,
        card.facts.free_bytes,
        request,
        precision,
    )
}

fn fits_on_card(
    header: &anet_gguf::GgufHeader,
    files: &dyn ModelFiles,
    card_free_bytes: u64,
    request: &CacheRequest,
    precision: CachePrecision,
) -> Result<bool, LoadModelError> {
    let serving = request.serving_context(precision);
    let planned = plan_on_card_from_header(header, files, card_free_bytes, serving);
    fits_on_gpu(planned, request, precision)
}

/// What a load with `serving` would hold of the card and of the budget.
pub(crate) fn plan_on_card(
    files: &dyn ModelFiles,
    serving: ServingContext,
) -> Result<GpuPlan, LoadModelError> {
    let card = memory::gpu_card()?;
    plan_on_card_from_header(&read_header(files)?, files, card.facts.free_bytes, serving)
}

fn plan_on_card_from_header(
    header: &anet_gguf::GgufHeader,
    files: &dyn ModelFiles,
    card_free_bytes: u64,
    serving: ServingContext,
) -> Result<GpuPlan, LoadModelError> {
    plan_from_header(header, files, ComputeDevice::Gpu { serving }).map(|plan| GpuPlan {
        shape: plan.shape,
        model_bytes: plan.reserved_bytes,
        kept_model_bytes: plan.held_bytes,
        card_weight_bytes: match plan.device {
            PlannedDevice::Gpu { placement, .. } => placement.card_bytes,
            PlannedDevice::Cpu { .. } => 0,
        },
        card_free_bytes,
    })
}

/// The header is read through the handle the file was verified through
/// where the platform has one (specs/0002, WIN-10), through the checking
/// reader of a chunk-verified file, so the load is planned from verified
/// bytes (specs/0137, CVL-2), and by its verified path elsewhere. A split
/// model's parts are each read so, checked as the runtime will check them
/// and merged into one header (specs/0154, SPL-6).
pub(crate) fn read_header(files: &dyn ModelFiles) -> Result<anet_gguf::GgufHeader, LoadModelError> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    if let Some(part_chunks) = files.part_chunks() {
        let parts = part_chunks.len();
        let mut headers = Vec::with_capacity(parts);
        for (index, chunks) in part_chunks.into_iter().enumerate() {
            let mut reader = chunks.reader();
            let header = anet_gguf::read_reader(&mut reader, chunks.size());
            if let Some(failure) = reader.take_failure() {
                return Err(LoadModelError::ChangedAfterVerification {
                    part: index + 1,
                    parts,
                    failure,
                });
            }
            headers.push(header.map_err(MemoryError::Header)?);
        }
        return Ok(anet_gguf::split::merge_split_parts(headers).map_err(MemoryError::Split)?);
    }
    #[cfg(windows)]
    let headers = files
        .part_files()
        .into_iter()
        .map(anet_gguf::read_file)
        .collect::<Result<Vec<_>, _>>();
    #[cfg(not(windows))]
    let headers = files
        .part_paths()
        .into_iter()
        .map(anet_gguf::read)
        .collect::<Result<Vec<_>, _>>();
    let headers = headers.map_err(MemoryError::Header)?;
    Ok(anet_gguf::split::merge_split_parts(headers).map_err(MemoryError::Split)?)
}

/// The verified files a language model is loaded from (specs/0028, WRK-5).
/// In the process that verified them this is the `VerifiedBundle`; in a
/// worker process it is what the service handed over.
pub trait ModelFiles: Send + Sync + std::fmt::Debug + 'static {
    /// The digest and version of the bundle the files belong to.
    fn digest(&self) -> Sha256Digest;
    fn version(&self) -> u64;
    /// Valid only while `self` is alive: on Linux it names an open
    /// in-memory file.
    fn entry_path(&self) -> &std::path::Path;
    /// The handle the entry was verified through, which the loader must
    /// read the model through (specs/0002, WIN-10).
    #[cfg(windows)]
    fn entry_file(&self) -> &std::fs::File;
    /// The size of the model's weight files together, which a GPU load
    /// reserves and a load from sealed copies holds while it repacks.
    fn model_bytes(&self) -> std::io::Result<u64>;
    /// The model's weight files in order (specs/0154): the entry alone, or
    /// every part of a split model, each valid only while `self` is alive.
    fn part_paths(&self) -> Vec<&std::path::Path> {
        vec![self.entry_path()]
    }
    /// The handles the model's weight files were verified through, in order.
    #[cfg(windows)]
    fn part_files(&self) -> Vec<&std::fs::File> {
        vec![self.entry_file()]
    }
    fn projector(&self) -> Option<ProjectorFile<'_>>;
    /// The bundle's `draft.gguf`, a drafter for the entry (specs/0146 and
    /// specs/0174).
    /// Worker processes draft nothing, so their files carry none.
    fn drafter(&self) -> Option<&VerifiedDrafter> {
        None
    }
    /// Takes the drafter's file out, which is read after the others were
    /// let go.
    fn take_drafter(&mut self) -> Option<VerifiedDrafter> {
        None
    }
    fn is_sealed_in_memory(&self) -> bool;
    /// The entry in the chunk-verified form, which a CPU load reads through
    /// a checking stream instead of a copy (specs/0137, CVL-2).
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn entry_chunks(&self) -> Option<&anet_trust::VerifiedChunks> {
        None
    }
    /// The model's weight files in the chunk-verified form, in order.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn part_chunks(&self) -> Option<Vec<&anet_trust::VerifiedChunks>> {
        self.entry_chunks().map(|chunks| vec![chunks])
    }
}

/// The bundle's `mmproj.gguf` as it was verified.
#[derive(Clone, Copy, Debug)]
pub struct ProjectorFile<'files> {
    pub path: &'files std::path::Path,
    pub digest: Sha256Digest,
}

impl ModelFiles for VerifiedBundle {
    fn digest(&self) -> Sha256Digest {
        VerifiedBundle::digest(self)
    }

    fn version(&self) -> u64 {
        VerifiedBundle::version(self)
    }

    fn entry_path(&self) -> &std::path::Path {
        VerifiedBundle::entry_path(self)
    }

    #[cfg(windows)]
    fn entry_file(&self) -> &std::fs::File {
        VerifiedBundle::entry_file(self)
    }

    fn model_bytes(&self) -> std::io::Result<u64> {
        let mut total = 0u64;
        for path in self.model_part_paths() {
            total = total.saturating_add(std::fs::metadata(path)?.len());
        }
        Ok(total)
    }

    fn part_paths(&self) -> Vec<&std::path::Path> {
        self.model_part_paths()
    }

    #[cfg(windows)]
    fn part_files(&self) -> Vec<&std::fs::File> {
        self.model_part_files()
    }

    fn projector(&self) -> Option<ProjectorFile<'_>> {
        let path = self.file_path(PROJECTOR_FILE_NAME)?;
        let digest = self
            .files()
            .iter()
            .find(|file| file.name == PROJECTOR_FILE_NAME)?
            .sha256;
        Some(ProjectorFile { path, digest })
    }

    fn drafter(&self) -> Option<&VerifiedDrafter> {
        VerifiedBundle::drafter(self)
    }

    fn take_drafter(&mut self) -> Option<VerifiedDrafter> {
        VerifiedBundle::take_drafter(self)
    }

    fn is_sealed_in_memory(&self) -> bool {
        VerifiedBundle::is_sealed_in_memory(self)
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn entry_chunks(&self) -> Option<&anet_trust::VerifiedChunks> {
        VerifiedBundle::entry_chunks(self)
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn part_chunks(&self) -> Option<Vec<&anet_trust::VerifiedChunks>> {
        self.model_part_chunks()
    }
}

/// What reading chunk-verified weight files holds besides the loaded
/// weights: one chunk and the digest list of each part, all open while the
/// runtime reads them. `None` for any other files.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn verified_chunk_stream_bytes(files: &dyn ModelFiles) -> Option<u64> {
    files.part_chunks().map(|part_chunks| {
        part_chunks
            .iter()
            .map(|chunks| anet_trust::VerifiedChunks::memory_bytes_for(chunks.size()))
            .sum()
    })
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn verified_chunk_stream_bytes(_files: &dyn ModelFiles) -> Option<u64> {
    None
}

/// As [`verified_chunk_stream_bytes`], for a drafter's file.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) fn verified_chunk_stream_bytes_of(file: &VerifiedDrafter) -> Option<u64> {
    let chunks = file.chunks()?;
    Some(anet_trust::VerifiedChunks::memory_bytes_for(chunks.size()))
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub(crate) fn verified_chunk_stream_bytes_of(_file: &VerifiedDrafter) -> Option<u64> {
    None
}

/// What a load through verified chunks holds besides the weights, for an
/// entry of `file_bytes`, so a listing can state the load's peak (specs/0137,
/// CVL-5). Zero where no load reads verified chunks.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn verified_chunk_stream_bytes_for(file_bytes: u64) -> u64 {
    anet_trust::VerifiedChunks::memory_bytes_for(file_bytes)
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub fn verified_chunk_stream_bytes_for(_file_bytes: u64) -> u64 {
    0
}

pub fn load_reservation(
    files: &dyn ModelFiles,
    device: ComputeDevice,
    context_tokens: u32,
    context_use: ContextUse,
) -> Result<LoadReservation, LoadModelError> {
    let plan = plan_model(files, device)?;
    let flash_attention = match device {
        ComputeDevice::Cpu { .. } => FlashAttention::On,
        ComputeDevice::Gpu { .. } => FlashAttention::ChosenByRuntime,
    };
    Ok(LoadReservation::of(
        &plan.shape,
        plan.reserved_bytes,
        plan.held_bytes,
        ServingContext {
            tokens: context_tokens,
            context_use,
        },
        flash_attention,
    )?)
}

fn model_bytes_of(files: &dyn ModelFiles) -> Result<u64, MemoryError> {
    files
        .model_bytes()
        .map_err(|source| MemoryError::ModelFileUnreadable {
            path: files.entry_path().display().to_string(),
            source,
        })
}

/// The header facts a load rests on, read before anything is reserved.
struct ModelPlan {
    shape: memory::ModelShape,
    rank_head: crate::rank::RankHead,
    model_memory: memory::ModelMemory,
    projector_header: Option<ProjectorHeader>,
    device: PlannedDevice,
    use_mmap: bool,
    /// What the load reserves while the files are open: the weights as
    /// `plan_weights` counts them, and the projector's weights twice (its
    /// file and the CPU plan) with its encoder buffers (specs/0022, MEM-6;
    /// specs/0026, VIS-1).
    reserved_bytes: u64,
    /// What the loaded model keeps of it once the files are let go
    /// (specs/0126, MOE-19).
    held_bytes: u64,
}

fn plan_model(files: &dyn ModelFiles, device: ComputeDevice) -> Result<ModelPlan, LoadModelError> {
    plan_from_header(&read_header(files)?, files, device)
}

fn plan_from_header(
    header: &anet_gguf::GgufHeader,
    files: &dyn ModelFiles,
    device: ComputeDevice,
) -> Result<ModelPlan, LoadModelError> {
    // Checked before anything else reads the counts: the runtime aborts
    // the process on an expert layout it cannot hold (specs/0126, MOE-4).
    let experts = anet_gguf::experts::expert_layout(header).map_err(MemoryError::from)?;
    let shape = memory::ModelShape::from_header(header)?;
    let rank_head = crate::rank::RankHead::of(header).map_err(MemoryError::Header)?;
    let weights = plan_weights(header, experts.is_some(), &shape, files, device)?;
    let projector_header = read_projector_header(files)?;
    let projector_reserved_bytes = projector_header.as_ref().map_or(0, |projector| {
        memory::projector_reservation(projector.tensor_bytes)
    });
    Ok(ModelPlan {
        shape,
        rank_head,
        model_memory: weights.model_memory,
        projector_header,
        device: weights.device,
        use_mmap: weights.use_mmap,
        reserved_bytes: weights
            .loading_bytes
            .saturating_add(projector_reserved_bytes),
        held_bytes: weights.held_bytes.saturating_add(projector_reserved_bytes),
    })
}

/// What a finished load reports for its record (specs/0003, LOG-6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedFacts {
    /// The placement as the record states it.
    pub device: String,
    /// The flash attention setting of the model's contexts (specs/0063,
    /// KVM-2), as the record states it.
    pub flash_attention: String,
    /// What large matrix multiplies on the CPU ran through (specs/0155,
    /// ACC-7), as `cpu_matrix_library` names it.
    pub matrix_library: String,
    pub projector: Option<ProjectorInfo>,
    /// The bundle's drafter and what became of it (specs/0146, BDS-11;
    /// specs/0174, DRM-25).
    pub drafter: Option<DrafterReport>,
    /// Where a GPU load put the weights (specs/0126, MOE-14).
    pub gpu_placement: Option<memory::placement::GpuPlacement>,
    /// Whether the load read the model file and let it go (specs/0126,
    /// MOE-17), so the process that verified it may let go of it too
    /// (MOE-18).
    pub files_released: bool,
    /// How a chat model's cache was made (specs/0173, KVC-11); none for a
    /// model without a chat context.
    pub cache: Option<CacheReport>,
}

impl LoadedFacts {
    /// With the cache of the chat context made for the model, which says
    /// whether flash attention is on in place of what was asked for.
    pub fn with_cache(mut self, cache: CacheReport) -> Self {
        self.flash_attention = if cache.flash_attention { "on" } else { "off" }.to_string();
        self.cache = Some(cache);
        self
    }

    /// With what became of the drafter once the chat context was made.
    pub fn with_drafter(mut self, drafter: Option<DrafterReport>) -> Self {
        self.drafter = drafter;
        self
    }
}

/// The part of a verified bundle a load record needs, taken before the
/// bundle is consumed by the load.
#[derive(Clone, Debug)]
pub struct LoadRecord {
    security_log: Arc<SecurityLog>,
    digest: Sha256Digest,
    role: ModelRole,
    kind: BundleKind,
    version: u64,
    signer: String,
    /// The model's weight files: 1, or the parts of a split model.
    parts: usize,
}

impl LoadRecord {
    pub fn of(bundle: &VerifiedBundle) -> Self {
        Self {
            security_log: Arc::clone(bundle.security_log()),
            digest: bundle.digest(),
            role: bundle.role(),
            kind: bundle.kind(),
            version: bundle.version(),
            signer: bundle.signer().to_string(),
            parts: bundle.model_part_names().len(),
        }
    }

    /// Records `ModelLoadRefused` for a file of the bundle found changed
    /// after its verification, naming the chunk (specs/0137, CVL-3), and
    /// returns the refusal; other refusals pass through as they are.
    pub fn refusal_recorded(&self, refusal: LoadModelError) -> LoadModelError {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            let event =
                SecurityEvent::new(SecurityEventKind::ModelLoadRefused, SECURITY_EVENT_SOURCE)
                    .field("bundle", self.digest)
                    .display_field("error", &refusal);
            let event = match &refusal {
                LoadModelError::ChangedAfterVerification { part, failure, .. } => event
                    .field("part", *part as u64)
                    .field("chunk", failure.chunk_index()),
                LoadModelError::DrafterChangedAfterVerification(failure) => event
                    .field("file", anet_trust::DRAFTER_FILE_NAME)
                    .field("chunk", failure.chunk_index()),
                _ => return refusal,
            };
            if let Err(log) = self.security_log.record(event) {
                return LoadModelError::SecurityLogAfterRefusal {
                    refusal: Box::new(refusal),
                    log,
                };
            }
        }
        refusal
    }

    /// As [`Self::refusal_recorded`], for the drafter's file, which is read
    /// when the engine starts.
    pub fn start_refusal_recorded(&self, refusal: InitWorkerError) -> InitWorkerError {
        match refusal {
            InitWorkerError::DrafterRefused(refusal) => {
                InitWorkerError::DrafterRefused(Box::new(self.refusal_recorded(*refusal)))
            }
            other => other,
        }
    }

    /// Records `ModelLoaded`. `worker_process` names the process that holds
    /// the model when it is not this one (specs/0028, WRK-4).
    pub fn record_loaded(
        &self,
        facts: &LoadedFacts,
        worker_process: Option<u32>,
    ) -> Result<(), SecurityLogError> {
        let mut event = SecurityEvent::new(SecurityEventKind::ModelLoaded, SECURITY_EVENT_SOURCE)
            .field("bundle", self.digest)
            .field("role", self.role.as_str())
            .display_field("kind", format_args!("{:?}", self.kind))
            .field("version", self.version)
            .field("signer", self.signer.as_str())
            .field("device", facts.device.as_str())
            .field("flash_attention", facts.flash_attention.as_str())
            .field("matrix_library", facts.matrix_library.as_str())
            .field("model_file_mapped", !facts.files_released);
        if self.parts > 1 {
            event = event.field("parts", self.parts as u64);
        }
        if let Some(placement) = &facts.gpu_placement {
            event = event
                .field(
                    "host_expert_layers",
                    u64::from(placement.host_expert_layers),
                )
                .field("card_bytes", placement.card_bytes)
                .field("host_bytes", placement.host_bytes);
        }
        if let Some(projector) = &facts.projector {
            event = event
                .field("projector", projector.digest)
                .field("projector_type", projector.projector_type.as_str())
                .field("vision", projector.capabilities.vision)
                .field("audio", projector.capabilities.audio);
        }
        if let Some(drafter) = &facts.drafter {
            event = event
                .field("drafter", drafter.digest)
                .field("drafter_kind", drafter.kind);
            if let Some(block_size) = drafter.block_size {
                event = event.field("drafter_block", u64::from(block_size));
            }
            event = match &drafter.state {
                DrafterState::Loaded => event.field("drafter_state", "loaded"),
                DrafterState::Waiting => event.field("drafter_state", "waits_for_a_context"),
                DrafterState::Freed(reason) => event
                    .field("drafter_state", "freed")
                    .field("drafter_reason", reason.as_str()),
                DrafterState::LeftOut(reason) => {
                    let event = event
                        .field("drafter_state", "left_out")
                        .field("drafter_reason", reason.as_str())
                        .display_field("drafter_details", reason);
                    match reason {
                        DrafterLeftOut::NoRoom {
                            needed_bytes,
                            free_bytes,
                        } => event
                            .field("drafter_needs_bytes", *needed_bytes)
                            .field("drafter_free_bytes", *free_bytes),
                        _ => event,
                    }
                }
            };
        }
        if let Some(cache) = &facts.cache {
            event = event
                .field("cache_precision", cache.precision.as_str())
                .field("cache_precision_reason", cache.reason.as_str())
                .field("cache_rotated", cache.rotated)
                .field("cache_bytes", cache.bytes);
        }
        if let Some(worker_process) = worker_process {
            event = event.field("worker_process", u64::from(worker_process));
        }
        self.security_log.record(event)?;
        Ok(())
    }
}

/// The permit and the role check of a load, both recorded (specs/0014,
/// ACC-23): only a base language model may be loaded here.
pub fn authorize_load(session: &Session, bundle: &VerifiedBundle) -> Result<(), LoadModelError> {
    bundle
        .access()
        .authorize(session, Action::LoadModel, Resource::Engine)?;
    if !bundle.role().is_language_model() || bundle.kind() != BundleKind::Base {
        let refusal = LoadModelError::NotAnExplanationModel {
            role: bundle.role(),
            kind: bundle.kind(),
        };
        let event = SecurityEvent::new(SecurityEventKind::ModelLoadRefused, SECURITY_EVENT_SOURCE)
            .field("bundle", bundle.digest())
            .display_field("error", &refusal);
        return Err(match bundle.security_log().record(event) {
            Ok(_) => refusal,
            Err(log) => LoadModelError::SecurityLogAfterRefusal {
                refusal: Box::new(refusal),
                log,
            },
        });
    }
    Ok(())
}

fn validated_thread_count(n_threads: NonZeroU32) -> Result<i32, LoadModelError> {
    let available = std::thread::available_parallelism()
        .map_err(LoadModelError::CoreCountUnavailable)?
        .get();
    let requested = n_threads.get();
    let exceeds_cores = LoadModelError::ThreadBudgetExceedsCores {
        requested,
        available,
    };

    if usize::try_from(requested).map_or(true, |requested| requested > available) {
        return Err(exceeds_cores);
    }
    i32::try_from(requested).map_err(|_| exceeds_cores)
}

#[tracing::instrument(level = "info", skip(session, bundle, budget), fields(bundle = %bundle.digest()))]
pub fn get_model(
    session: &Session,
    bundle: VerifiedBundle,
    device: ComputeDevice,
    n_threads: NonZeroU32,
    budget: &Arc<EngineBudget>,
) -> Result<Model, LoadModelError> {
    let (model, record) = load_unrecorded(session, bundle, device, n_threads, budget)?;
    // The load is recorded before the model is handed out, and a record
    // that cannot be written drops the model (specs/0003, LOG-6).
    record.record_loaded(&model.loaded_facts(), None)?;
    Ok(model)
}

/// `get_model` for a caller that records the load itself once it has made
/// the model's context, so the record states the cache (specs/0173,
/// KVC-11). The model must not be handed out before that.
pub fn load_unrecorded(
    session: &Session,
    bundle: VerifiedBundle,
    device: ComputeDevice,
    n_threads: NonZeroU32,
    budget: &Arc<EngineBudget>,
) -> Result<(Model, LoadRecord), LoadModelError> {
    authorize_load(session, &bundle)?;
    let record = LoadRecord::of(&bundle);
    let model = load_files(Box::new(bundle), device, n_threads, budget)
        .map_err(|error| record.refusal_recorded(error))?;
    Ok((model, record))
}

/// Loads a model from verified files under the budget, with no permit and
/// no record of its own: `get_model` wraps it with both, and a worker
/// process calls it for files the service authorised and records
/// (specs/0028, WRK-4).
pub fn load_files(
    files: Box<dyn ModelFiles>,
    device: ComputeDevice,
    n_threads: NonZeroU32,
    budget: &Arc<EngineBudget>,
) -> Result<Model, LoadModelError> {
    anet_host::ensure_supported_cpu()?;
    budget.check_threads(n_threads)?;
    let n_threads = validated_thread_count(n_threads)?;
    let plan = plan_model(files.as_ref(), device)?;
    load_planned(files, plan, n_threads, budget)
}

/// The load of `load_files` once its plan is made.
fn load_planned(
    files: Box<dyn ModelFiles>,
    plan: ModelPlan,
    n_threads: i32,
    budget: &Arc<EngineBudget>,
) -> Result<Model, LoadModelError> {
    // Checked before any weight is read, and loaded after everything the
    // model needs itself (specs/0174, DRM-23).
    let mut files = files;
    let drafter = match files.take_drafter() {
        Some(file) => {
            let device = DrafterDevice::from(plan.device);
            let plan = DrafterPlan::of(&read_header(files.as_ref())?, &file, device)?;
            Some(PlannedDrafter { file, plan })
        }
        None => None,
    };
    let real_model_path = files.entry_path();
    // Reserved before any the runtime code runs, so a refused load costs
    // nothing (specs/0004, CAP-3; specs/0022, MEM-6).
    let ModelPlan {
        shape,
        rank_head,
        model_memory,
        projector_header,
        device: planned_device,
        use_mmap,
        reserved_bytes,
        held_bytes,
    } = plan;
    let mut memory = budget.reserve(reserved_bytes, "The language model")?;

    // Borrowed by the runtime's parameters until the load returns, so it is
    // declared before them and outlives them.
    let mut host_experts = None;
    let (placement, gpu_placement, model_params) = match planned_device {
        PlannedDevice::Cpu { repack } => (
            Placement::Cpu,
            None,
            LmModelParams::default()
                .with_devices(&[])?
                .with_n_gpu_layers(0)
                .with_use_extra_bufts(repack)
                .with_use_mmap(use_mmap),
        ),
        PlannedDevice::Gpu {
            device_index,
            placement,
        } => {
            if placement.splits_experts() {
                host_experts = Some(memory::placement::host_expert_pattern(
                    placement.host_expert_layers,
                ));
            }
            (
                Placement::Gpu { device_index },
                Some(placement),
                LmModelParams::default()
                    .with_devices(&[device_index])?
                    .with_n_gpu_layers(memory::ALL_LAYERS_ON_GPU)
                    .with_use_mmap(use_mmap),
            )
        }
    };

    info!(
        ?placement,
        ?gpu_placement,
        n_threads,
        use_mmap,
        weights = model_memory.weights,
        repack = model_memory.repack,
        reserved = reserved_bytes,
        held = held_bytes,
        "Loading model"
    );

    let mut model_params = pin!(model_params);
    if let Some(pattern) = &host_experts {
        model_params.as_mut().add_cpu_buft_override(pattern);
    }
    let load_span = info_span!("model_load", path = %real_model_path.display());
    let _guard = load_span.enter();

    #[cfg(any(target_os = "linux", target_os = "android"))]
    let loaded = match files.part_chunks() {
        Some(part_chunks) => load_through_verified_chunks(&part_chunks, &model_params)?,
        None => load_by_paths(&files.part_paths(), &model_params),
    };
    #[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
    let loaded = load_by_paths(&files.part_paths(), &model_params);
    #[cfg(windows)]
    let loaded = load_through_pinned_files(files.part_files(), &model_params)?;
    let language_model = loaded.map_err(|e| {
        let error_msg = format!(
            "Bad model path: {} - runtime error: {}",
            real_model_path.display(),
            e
        );
        error!(error = %error_msg, "Failed to load model");
        LoadModelError::InvalidModel(error_msg)
    })?;

    let projector = match projector_header {
        Some(projector_header) => Some(open_projector(
            files.as_ref(),
            &language_model,
            n_threads,
            projector_header,
        )?),
        None => None,
    };
    let digest = files.digest();
    let version = files.version();

    // A load that read the file holds none of it now, so letting the files
    // go frees a sealed copy, and the reservation follows (specs/0126,
    // MOE-17, MOE-19). Windows keeps the pinned handles while the model
    // lives (specs/0002, WIN-9); its files are never sealed copies.
    #[cfg(not(windows))]
    drop(files);
    if held_bytes < memory.bytes() {
        if let Err(error) = memory.shrink_to(held_bytes) {
            error!(%error, held_bytes, "The model's reservation could not shrink after its load");
        }
    }

    Ok(Model {
        language_model,
        projector,
        drafter: DrafterSlot::holding(drafter),
        digest,
        version,
        placement,
        gpu_placement,
        files_released: !use_mmap,
        n_threads,
        budget: Arc::clone(budget),
        shape,
        model_memory,
        rank_head,
        grammar_engine: std::sync::OnceLock::new(),
        reserved_bytes: memory.bytes(),
        _memory: memory,
        #[cfg(windows)]
        _verified_files: files,
    })
}

const SECURITY_EVENT_SOURCE: &str = env!("CARGO_PKG_NAME");

/// Loads the model through a stream that serves only verified chunks of
/// the stored file (specs/0137, CVL-2). A chunk that fails ends the load
/// with the integrity error, whatever the runtime made of the short read,
/// and drops anything it built (CVL-3).
#[cfg(any(target_os = "linux", target_os = "android"))]
fn load_through_verified_chunks(
    part_chunks: &[&anet_trust::VerifiedChunks],
    model_params: &LmModelParams,
) -> Result<Result<LmModel, anet_lm::LmModelLoadError>, LoadModelError> {
    let mut streams = part_chunks
        .iter()
        .map(|chunks| crate::chunk_stream::ChunkStream::open(chunks))
        .collect::<std::io::Result<Vec<_>>>()
        .map_err(LoadModelError::VerifiedStream)?;
    let pointers = streams
        .iter()
        .map(|stream| stream.as_ptr().cast())
        .collect::<Vec<_>>();
    // SAFETY: the streams stay open until after the call returns, and the
    // runtime reads them only during the call.
    let loaded = unsafe { LmModel::load_from_file_ptrs(&LM_BACKEND, &pointers, model_params) };
    let parts = streams.len();
    for (index, stream) in streams.iter_mut().enumerate() {
        if let Some(failure) = stream.take_failure() {
            return Err(LoadModelError::ChangedAfterVerification {
                part: index + 1,
                parts,
                failure,
            });
        }
    }
    Ok(loaded)
}

/// The header of a drafter's file, read as the model's is.
pub(crate) fn read_drafter_header(
    file: &VerifiedDrafter,
) -> Result<anet_gguf::GgufHeader, LoadModelError> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    if let Some(chunks) = file.chunks() {
        let mut reader = chunks.reader();
        let header = anet_gguf::read_reader(&mut reader, chunks.size());
        if let Some(failure) = reader.take_failure() {
            return Err(LoadModelError::DrafterChangedAfterVerification(failure));
        }
        return Ok(header.map_err(DrafterMismatch::from)?);
    }
    #[cfg(windows)]
    let header = anet_gguf::read_file(file.handle());
    #[cfg(not(windows))]
    let header = anet_gguf::read(file.path());
    Ok(header.map_err(DrafterMismatch::from)?)
}

/// The weights of a drafter's file, read as the model's are.
pub(crate) fn load_drafter_weights(
    file: &VerifiedDrafter,
    model_params: &LmModelParams,
) -> Result<LmModel, LoadModelError> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    let loaded = match file.chunks() {
        Some(chunks) => load_through_verified_chunks(&[chunks], model_params).map_err(
            |refusal| match refusal {
                LoadModelError::ChangedAfterVerification { failure, .. } => {
                    LoadModelError::DrafterChangedAfterVerification(failure)
                }
                other => other,
            },
        )?,
        None => load_by_paths(&[file.path()], model_params),
    };
    #[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
    let loaded = load_by_paths(&[file.path()], model_params);
    #[cfg(windows)]
    let loaded = load_through_pinned_files(vec![file.handle()], model_params)?;
    loaded.map_err(LoadModelError::DrafterWeights)
}

/// Loads through the handles the files were verified and pinned through: a
/// second open by path could be redirected by a junction (specs/0002,
/// WIN-10).
#[cfg(windows)]
fn load_through_pinned_files(
    files: Vec<&std::fs::File>,
    model_params: &LmModelParams,
) -> Result<Result<LmModel, anet_lm::LmModelLoadError>, LoadModelError> {
    let verified_streams = files
        .into_iter()
        .map(VerifiedCFile::open)
        .collect::<Result<Vec<_>, _>>()?;
    let pointers = verified_streams
        .iter()
        .map(|stream| stream.0.cast())
        .collect::<Vec<_>>();
    // SAFETY: the streams stay open until the call returns.
    Ok(unsafe { LmModel::load_from_file_ptrs(&LM_BACKEND, &pointers, model_params) })
}

/// A model in one file loads by its path; a split model loads from the
/// list of its parts' paths, which never depends on how they are named
/// (specs/0154, SPL-4).
#[cfg(not(windows))]
fn load_by_paths(
    paths: &[&std::path::Path],
    model_params: &LmModelParams,
) -> Result<LmModel, anet_lm::LmModelLoadError> {
    match paths {
        [path] => LmModel::load_from_file(&LM_BACKEND, path, model_params),
        parts => LmModel::load_from_splits(&LM_BACKEND, parts, model_params),
    }
}

/// Opens the projector through the runtime beside the loaded model, which
/// checks that the two fit (the projector's embedding width against the
/// model's), on the CPU with the worker's thread count.
fn open_projector(
    files: &dyn ModelFiles,
    language_model: &LmModel,
    n_threads: i32,
    header: ProjectorHeader,
) -> Result<Projector, ProjectorError> {
    let projector_file = files.projector().ok_or(ProjectorError::MissingKey {
        key: PROJECTOR_FILE_NAME,
    })?;
    let path = projector_file
        .path
        .to_str()
        .ok_or(ProjectorError::PathNotUtf8)?;
    let digest = projector_file.digest;
    let params = anet_lm::mtmd::MtmdContextParams {
        use_gpu: false,
        print_timings: false,
        n_threads,
        ..anet_lm::mtmd::MtmdContextParams::default()
    };
    let context = anet_lm::mtmd::MtmdContext::init_from_file(path, language_model, &params)?;
    let capabilities = ProjectorCapabilities {
        vision: context.support_vision(),
        audio: context.support_audio(),
        audio_sample_rate: context.get_audio_sample_rate(),
    };
    Ok(Projector {
        context,
        info: ProjectorInfo {
            digest,
            projector_type: header.projector_type,
            tensor_bytes: header.tensor_bytes,
            capabilities,
        },
    })
}

/// A C runtime stream over a duplicate of the pinned handle the entry file
/// was verified through. It is needed only while the model loads: the
/// memory mapping stays valid after the stream closes, and the bundle's own
/// handle keeps the file pinned.
#[cfg(windows)]
struct VerifiedCFile(*mut libc::FILE);

#[cfg(windows)]
impl VerifiedCFile {
    fn open(pinned_file: &std::fs::File) -> Result<Self, LoadModelError> {
        use std::os::windows::io::{FromRawHandle, IntoRawHandle};

        let duplicate = pinned_file
            .try_clone()
            .map_err(LoadModelError::VerifiedFileDuplication)?;
        let raw_handle = duplicate.into_raw_handle();
        let descriptor = unsafe {
            libc::open_osfhandle(
                raw_handle as libc::intptr_t,
                libc::O_RDONLY | libc::O_BINARY,
            )
        };
        if descriptor == -1 {
            // The C runtime did not take the handle, so it is closed here.
            drop(unsafe { std::fs::File::from_raw_handle(raw_handle) });
            return Err(LoadModelError::VerifiedFileHandoff(
                "the C runtime refused the verified file's handle",
            ));
        }
        let stream = unsafe { libc::fdopen(descriptor, c"rb".as_ptr()) };
        if stream.is_null() {
            // Closing the descriptor also closes the handle it took over.
            unsafe { libc::close(descriptor) };
            return Err(LoadModelError::VerifiedFileHandoff(
                "the C runtime could not open a stream on the verified file",
            ));
        }
        // A duplicated handle shares its file position with the pinned one,
        // which verification left wherever its last read ended; the runtime
        // reads the header from the stream's current position.
        if unsafe { libc::fseek(stream, 0, libc::SEEK_SET) } != 0 {
            // Closing the stream also closes the descriptor and the handle.
            unsafe { libc::fclose(stream) };
            return Err(LoadModelError::VerifiedFileHandoff(
                "the C runtime could not rewind the verified file",
            ));
        }
        Ok(Self(stream))
    }
}

#[cfg(windows)]
impl Drop for VerifiedCFile {
    fn drop(&mut self) {
        // Closing the stream also closes its descriptor and the duplicate
        // handle, while the bundle's pinned handle stays open.
        unsafe { libc::fclose(self.0) };
    }
}

/// Asynchronously loads the GGUF model of a verified bundle.
///
/// This function offloads the blocking model load operation to a background thread,
/// allowing the async runtime to remain responsive. This is particularly useful when
/// loading large models that can take several seconds to initialize.
///
/// # Arguments
///
/// * `bundle` - A base explanation bundle opened through the model store
/// * `device` - The device that runs the model
/// * `n_threads` - CPU threads the model may use, at most the budget's thread count
/// * `budget` - The engine budget the model's memory is reserved from
///
/// # Returns
///
/// Returns a `Model` on success, or a `LoadModelError` on failure.
///
/// # Errors
///
/// This function will return an error if:
/// * The bundle is not a base explanation model (`LoadModelError::NotAnExplanationModel`)
/// * The model file is invalid or unsupported (`LoadModelError::InvalidModel`)
/// * The communication channel closes unexpectedly (`LoadModelError::ModelChannelError`)
#[tracing::instrument(level = "info", skip(session, bundle, budget), fields(bundle = %bundle.digest()))]
pub async fn get_model_async(
    session: Session,
    bundle: VerifiedBundle,
    device: ComputeDevice,
    n_threads: NonZeroU32,
    budget: Arc<EngineBudget>,
) -> Result<Model, LoadModelError> {
    let (output_tx, mut output_rx) = tokio::sync::mpsc::channel(4096);
    std::thread::spawn(move || {
        // The receiver may be gone when the caller stopped waiting; the
        // loaded model then drops with the send and nobody is told.
        let _ = output_tx.blocking_send(get_model(&session, bundle, device, n_threads, &budget));
    });

    match output_rx.recv().await {
        Some(model) => model,
        None => Err(LoadModelError::ModelChannelError),
    }
}

/// The context of an embedding model: it pools a whole input, several
/// inputs in one decode, one sequence each (specs/0023 VEN-24, specs/0063
/// KVM-1).
#[derive(Debug)]
pub(crate) struct Worker<'a> {
    pub(crate) n_past: i32,
    pub(crate) ctx: LmContext<'a>,
    pub(crate) big_batch: LmBatch<'a>,
    // Returned to the budget when the worker ends (specs/0004, CAP-4).
    _memory: MemoryReservation,
}

#[derive(Debug)]
pub enum WriteOutput {
    /// The answer text of one token, empty for a marker or header.
    Token(String),
    /// The reasoning text of one token (specs/0139, RSN-5).
    Reasoning(String),
    /// A whole tool call of a model with its own tool format (specs/0170,
    /// TCL-5).
    ToolCall(crate::tool_conversation::ToolCall),
    /// Text that was held back until the answer ended, which belongs to
    /// tokens already sent (specs/0170, TCL-5).
    HeldText(String),
    Done(String),
    /// The answer so far, ended because no context cell was left for its
    /// next token (specs/0063, SCH-10).
    DoneAtContextLimit(String),
    Refused(crate::errors::Refusal),
    Failed(crate::errors::GenerationFailure),
    /// How many of the answer's tokens were reasoning, markers and headers
    /// included; sent just before the end (specs/0077, EFM-9; specs/0139,
    /// RSN-10).
    ReasoningTokens(u32),
}

impl<'a> Worker<'a> {
    /// A context that reads each input whole into one pooled output:
    /// `Unspecified` takes the model's own pooling (an embedding model,
    /// VEN-24), `Rank` its classification head (a reranker, RRK-10).
    pub(crate) fn new_embedding(
        model: &'a Model,
        n_ctx: u32,
        pooling: LmPoolingType,
    ) -> Result<Worker<'a>, InitWorkerError> {
        info!("Initializing the embedding context");

        let n_ctx_train = model.language_model.n_ctx_train();
        if n_ctx == 0 {
            return Err(InitWorkerError::ContextSizeZero);
        }
        if n_ctx > n_ctx_train {
            return Err(InitWorkerError::ContextExceedsModel {
                requested: n_ctx,
                trained: n_ctx_train,
            });
        }

        let sequences = crate::embed::EMBEDDING_SEQUENCES;
        let flash_attention = FlashAttention::for_placement(model.placement);
        let plan = memory::plan_serving_context(
            &model.shape,
            ServingContext {
                tokens: n_ctx,
                context_use: ContextUse::Embedding,
            },
            flash_attention,
        )?;
        let context_memory = plan.memory;
        memory::check_cache_fits(&context_memory, plan.tokens, model.placement)?;
        let memory = model
            .budget
            .reserve(context_memory.reservation(), "The embedding context")?;
        info!(
            n_ctx = plan.tokens,
            kv = context_memory.kv,
            recurrent = context_memory.recurrent,
            compute = context_memory.compute,
            output = context_memory.output,
            reserved = context_memory.reservation(),
            "Reserved the context"
        );

        let ctx_params = LmContextParams::default()
            .with_n_ctx(std::num::NonZero::new(plan.tokens))
            .with_n_batch(plan.tokens)
            .with_n_ubatch(plan.micro_batch)
            .with_n_threads(model.n_threads)
            .with_n_threads_batch(model.n_threads)
            .with_op_offload(matches!(model.placement, Placement::Gpu { .. }))
            .with_n_seq_max(sequences.get())
            .with_kv_unified(sequences.get() > 1)
            .with_flash_attention_policy(flash_attention.policy())
            .with_embeddings(true)
            .with_pooling_type(pooling);
        let ctx = model.language_model.new_context(&LM_BACKEND, ctx_params)?;
        let big_batch = LmBatch::new(ctx.n_ctx() as usize, 1);

        Ok(Worker {
            n_past: 0,
            ctx,
            big_batch,
            _memory: memory,
        })
    }
}

#[cfg(all(test, target_os = "macos"))]
#[path = "blas_tests.rs"]
mod blas_tests;
#[cfg(test)]
#[path = "held_once_tests.rs"]
mod held_once_tests;

#[cfg(test)]
#[path = "expert_load_tests.rs"]
mod expert_load_tests;

#[cfg(test)]
#[path = "expert_rows_tests.rs"]
mod expert_rows_tests;
#[cfg(test)]
#[path = "lfm3_model_tests.rs"]
mod lfm3_model_tests;
#[cfg(test)]
#[path = "split_bundle_tests.rs"]
mod split_bundle_tests;
#[cfg(test)]
#[path = "split_load_tests.rs"]
mod split_load_tests;
#[cfg(test)]
#[path = "widened_rows_tests.rs"]
mod widened_rows_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    /// Windows hands the runtime the verified file as an open `FILE*` instead
    /// of a path (specs/0002). This loads the real test model that way, with
    /// and without memory mapping, and checks it matches a load by path.
    #[test]
    fn model_loads_through_an_open_file_pointer() {
        let path = crate::test_utils::test_model_path();
        let c_path = CString::new(path.clone()).expect("Test model path contains a NUL byte");
        for use_mmap in [true, false] {
            let params = LmModelParams::default()
                .with_devices(&[])
                .expect("Failed to select the CPU device")
                .with_n_gpu_layers(0)
                .with_use_mmap(use_mmap);
            let by_path = LmModel::load_from_file(&LM_BACKEND, &path, &params)
                .expect("Failed to load the test model by path");

            let file = unsafe { libc::fopen(c_path.as_ptr(), c"rb".as_ptr()) };
            assert!(!file.is_null(), "Failed to open the test model {path}");
            let by_file = unsafe { LmModel::load_from_file_ptr(&LM_BACKEND, file.cast(), &params) };
            assert_eq!(
                unsafe { libc::fclose(file) },
                0,
                "Failed to close the test model"
            );
            let by_file = by_file.expect("Failed to load the test model through a FILE pointer");

            assert_eq!(
                by_file.n_params(),
                by_path.n_params(),
                "use_mmap {use_mmap}"
            );
            assert_eq!(by_file.size(), by_path.size(), "use_mmap {use_mmap}");
            assert_eq!(by_file.n_vocab(), by_path.n_vocab(), "use_mmap {use_mmap}");
            assert_eq!(
                by_file.n_ctx_train(),
                by_path.n_ctx_train(),
                "use_mmap {use_mmap}"
            );
        }
    }

    /// specs/0003, LOG-6: a model whose load cannot be recorded is not
    /// handed out, and a refusal that cannot be recorded reports both.
    #[test]
    fn model_is_not_handed_out_when_the_load_cannot_be_recorded() {
        let test_store = crate::test_utils::signed_test_store();
        let bundle = test_store
            .store
            .verified_bundle(test_store.digest)
            .expect("Failed to verify the test bundle");
        // A directory where the key state's temporary file goes stops the
        // log from evolving its key, so the next record fails.
        std::fs::create_dir(test_store.log_directory.join("key.state.tmp"))
            .expect("Failed to block the security log");

        let result = get_model(
            &test_store.access.product,
            bundle,
            ComputeDevice::Cpu { repack: true },
            crate::test_utils::test_thread_count(),
            &crate::test_utils::test_budget(),
        );
        assert!(
            matches!(result, Err(LoadModelError::SecurityLog(_))),
            "{result:?}"
        );
    }

    /// specs/0004, CAP-2: more threads than the budget allows are refused
    /// before anything is loaded or reserved.
    #[test]
    fn threads_above_the_budget_are_refused() {
        let test_store = crate::test_utils::signed_test_store();
        let bundle = test_store
            .store
            .verified_bundle(test_store.digest)
            .expect("Failed to verify the test bundle");
        let budget = EngineBudget::new(16 << 30, NonZeroU32::new(1).unwrap())
            .expect("Failed to make a one-thread budget");
        let result = get_model(
            &test_store.access.product,
            bundle,
            ComputeDevice::Cpu { repack: true },
            NonZeroU32::new(2).unwrap(),
            &budget,
        );
        assert!(
            matches!(
                result,
                Err(LoadModelError::Budget(
                    crate::errors::BudgetError::ThreadsExceeded {
                        requested: 2,
                        allowed: 1
                    }
                ))
            ),
            "{result:?}"
        );
        assert_eq!(budget.reserved_bytes(), 0);
    }

    /// specs/0022, MEM-6: a CPU load reserves the estimated weights and
    /// repack copies plus the margin, refuses a budget one byte short of
    /// that, and returns the bytes on drop. It keeps each repacked weight
    /// once (specs/0163), and where it reads a sealed copy it reserves the
    /// copy too while loading (specs/0126, MOE-19).
    #[test]
    fn model_reservation_is_taken_refused_and_returned() {
        let test_store = crate::test_utils::signed_test_store();
        let reservation = crate::test_utils::test_model_load_peak(true);
        let held = crate::test_utils::test_model_reservation(true);

        let short_budget = EngineBudget::new(reservation - 1, NonZeroU32::new(1).unwrap())
            .expect("Failed to make the short budget");
        let bundle = test_store
            .store
            .verified_bundle(test_store.digest)
            .expect("Failed to verify the test bundle");
        let result = get_model(
            &test_store.access.product,
            bundle,
            ComputeDevice::Cpu { repack: true },
            NonZeroU32::new(1).unwrap(),
            &short_budget,
        );
        assert!(
            matches!(
                &result,
                Err(LoadModelError::Budget(
                    crate::errors::BudgetError::MemoryExceeded {
                        requested,
                        reserved: 0,
                        limit,
                        ..
                    }
                )) if *requested == reservation && *limit == reservation - 1
            ),
            "{result:?}"
        );
        assert_eq!(short_budget.reserved_bytes(), 0);

        let exact_budget = EngineBudget::new(reservation, NonZeroU32::new(1).unwrap())
            .expect("Failed to make the exact budget");
        let bundle = test_store
            .store
            .verified_bundle(test_store.digest)
            .expect("Failed to verify the test bundle again");
        let model = get_model(
            &test_store.access.product,
            bundle,
            ComputeDevice::Cpu { repack: true },
            NonZeroU32::new(1).unwrap(),
            &exact_budget,
        )
        .expect("Failed to load the test model within its exact budget");
        assert_eq!(exact_budget.reserved_bytes(), held);
        // specs/0012, EXP-11: the model names the bundle it came from.
        assert_eq!(model.digest(), test_store.digest);
        assert_eq!(model.version(), 1);
        drop(model);
        assert_eq!(exact_budget.reserved_bytes(), 0);
    }

    /// specs/0002, WIN-9 and WIN-10: on Windows `get_model` reads the model
    /// through its verified handle, and the bundle the model keeps holds the
    /// stored file pinned until the model is dropped.
    #[cfg(windows)]
    #[test]
    fn loaded_model_keeps_its_stored_file_pinned() {
        let test_store = crate::test_utils::signed_test_store();
        let stored_model = test_store
            .store_root
            .join("bundles")
            .join(test_store.digest.to_string())
            .join("model.gguf");
        let moved_model = stored_model.with_extension("moved");
        let bundle = test_store
            .store
            .verified_bundle(test_store.digest)
            .expect("Failed to verify the test bundle");
        let model = get_model(
            &test_store.access.product,
            bundle,
            ComputeDevice::Cpu { repack: true },
            crate::test_utils::test_thread_count(),
            &crate::test_utils::test_budget(),
        )
        .expect("Failed to load the test model through its verified handle");
        assert!(model.max_ctx() > 0);

        assert!(
            std::fs::rename(&stored_model, &moved_model).is_err(),
            "The file of a loaded model was renamed"
        );
        drop(model);
        std::fs::rename(&stored_model, &moved_model)
            .expect("The file stayed pinned after the model was dropped");
    }
}
