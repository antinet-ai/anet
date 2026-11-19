use crate::budget::{EngineBudget, MemoryReservation};
use crate::errors::{
    GrammarEngineError, InitWorkerError, LoadModelError, MemoryError, ProjectorError, ReadError,
};
use crate::grammar_engine::GrammarEngine;
use crate::memory;
use crate::tokenizer::{ProjectorCapabilities, Tokenizer, TokenizerChunk, TokenizerChunks};
use anet_trust::errors::SecurityLogError;
use anet_trust::{
    Action, BundleKind, ModelRole, Resource, SecurityEvent, SecurityEventKind, SecurityLog,
    Session, Sha256Digest, VerifiedBundle,
};
use lazy_static::lazy_static;
use llama_cpp_2::context::kv_cache::KvCacheConversionError;
use llama_cpp_2::context::params::{LlamaContextParams, LlamaPoolingType};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::token::LlamaToken;
use std::num::NonZeroU32;
use std::pin::pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
use tracing::{debug, debug_span, error, info, info_span, warn};

#[derive(Debug)]
pub(crate) struct GlobalInferenceLockToken;
lazy_static! {
    pub(crate) static ref GLOBAL_INFERENCE_LOCK: Mutex<GlobalInferenceLockToken> =
        Mutex::new(GlobalInferenceLockToken);
}

pub(crate) static LLAMA_BACKEND: LazyLock<LlamaBackend> =
    LazyLock::new(|| LlamaBackend::init().expect("Failed to initialize llama backend"));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeDevice {
    /// `repack` lets llama.cpp's CPU backend repack weights into its own
    /// layout for speed, at the cost of a second copy of every repacked
    /// tensor (specs/0022, MEM-8).
    Cpu {
        repack: bool,
    },
    Gpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placement {
    Cpu,
    Gpu { device_index: usize },
}

/// Whether a context uses llama.cpp's flash attention (specs/0063, KVM-2).
/// It is switched on for the CPU, where the benchmark at the pinned
/// llama.cpp measured it faster. For a GPU no run of ours has compared the
/// two, so llama.cpp keeps choosing by what the device's backend supports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlashAttention {
    On,
    ChosenByRuntime,
}

impl FlashAttention {
    pub(crate) fn for_placement(placement: Placement) -> Self {
        match placement {
            Placement::Cpu => Self::On,
            Placement::Gpu { .. } => Self::ChosenByRuntime,
        }
    }

    pub(crate) fn policy(self) -> llama_cpp_sys_2::llama_flash_attn_type {
        match self {
            Self::On => llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_ENABLED,
            Self::ChosenByRuntime => llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_AUTO,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::ChosenByRuntime => "chosen by the runtime",
        }
    }
}

#[derive(Debug)]
pub struct Model {
    pub(crate) language_model: LlamaModel,
    /// The bundle's `mmproj.gguf`, opened beside the model (specs/0026).
    projector: Option<Projector>,
    digest: Sha256Digest,
    version: u64,
    pub(crate) placement: Placement,
    pub(crate) n_threads: i32,
    pub(crate) budget: Arc<EngineBudget>,
    shape: memory::ModelShape,
    model_memory: memory::ModelMemory,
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
    context: llama_cpp_2::mtmd::MtmdContext,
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

/// What a projector's header and llama.cpp say about it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectorInfo {
    pub digest: Sha256Digest,
    pub projector_type: String,
    pub tensor_bytes: u64,
    pub capabilities: ProjectorCapabilities,
}

/// The name of the projector file a bundle may list beside its entry.
pub const PROJECTOR_FILE_NAME: &str = "mmproj.gguf";
/// Reserved for the projector's encoder buffers beside its weights, until
/// the specs/0026 records set a per-family figure.
const PROJECTOR_ENCODER_ALLOWANCE: u64 = 256 << 20;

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
            tensor_bytes.saturating_add(anet_gguf::tensor_bytes(tensor.ggml_type, &tensor.dims)?);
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

    /// The projector the bundle carries, if any (specs/0026, VIS-8).
    pub fn projector(&self) -> Option<&ProjectorInfo> {
        self.projector.as_ref().map(|projector| &projector.info)
    }

    pub(crate) fn projector_context(
        &self,
    ) -> Option<(&llama_cpp_2::mtmd::MtmdContext, ProjectorCapabilities)> {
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
            projector: self.projector().cloned(),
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

    /// The weights and repack copies the load was estimated at (MEM-2,
    /// MEM-3).
    pub fn model_memory(&self) -> &memory::ModelMemory {
        &self.model_memory
    }

    /// The bytes the load reserved from the budget (MEM-6).
    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    /// What a context of `n_ctx` tokens on this model will reserve.
    pub fn context_memory(&self, n_ctx: u32) -> Result<memory::ContextMemory, MemoryError> {
        memory::context_memory(
            &self.shape,
            n_ctx,
            memory::runtime_ubatch(n_ctx),
            1,
            memory::RUNTIME_SWA_FULL,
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

    /// The bytes of the model's tensors as llama.cpp counts them.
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
            let token = LlamaToken::new(id);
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

/// A CPU load holds the weights once, mapped or sealed, plus the copies
/// llama.cpp's CPU kernels repack, estimated from the header for the way
/// the pinned llama.cpp was built (specs/0022, MEM-6). A GPU load holds the
/// sealed copy while loading and whatever stays on the host afterwards,
/// which the file bounds (specs/0004).
fn model_memory_for(
    header: &anet_gguf::GgufHeader,
    files: &dyn ModelFiles,
    device: ComputeDevice,
) -> Result<(memory::ModelMemory, u64), LoadModelError> {
    match device {
        ComputeDevice::Cpu { repack } => {
            let estimate = memory::model_memory(header, &memory::RepackCpu::of_build(), repack)?;
            Ok((estimate, estimate.reservation()))
        }
        ComputeDevice::Gpu => {
            let entry_bytes = entry_bytes_of(files)?;
            let estimate = memory::ModelMemory {
                weights: header.tensors.iter().map(|tensor| tensor.bytes).sum(),
                repack: 0,
                repacked_tensors: 0,
            };
            Ok((estimate, entry_bytes))
        }
    }
}

/// The header is read through the handle the file was verified through
/// where the platform has one (specs/0002, WIN-10), and by its verified
/// path elsewhere.
fn read_header(files: &dyn ModelFiles) -> Result<anet_gguf::GgufHeader, LoadModelError> {
    #[cfg(windows)]
    let header = anet_gguf::read_file(files.entry_file());
    #[cfg(not(windows))]
    let header = anet_gguf::read(files.entry_path());
    Ok(header.map_err(MemoryError::Header)?)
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
    /// The size of the entry file, which a GPU load reserves.
    fn entry_bytes(&self) -> std::io::Result<u64>;
    fn projector(&self) -> Option<ProjectorFile<'_>>;
    fn is_sealed_in_memory(&self) -> bool;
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

    fn entry_bytes(&self) -> std::io::Result<u64> {
        Ok(std::fs::metadata(VerifiedBundle::entry_path(self))?.len())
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

    fn is_sealed_in_memory(&self) -> bool {
        VerifiedBundle::is_sealed_in_memory(self)
    }
}

/// What a context is opened for, which decides its micro-batch and so its
/// memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextUse {
    /// A chat context whose cache is shared by this many sequences: those
    /// that compute requests and those that keep prefixes (specs/0063).
    Chat {
        sequences: std::num::NonZeroU32,
    },
    Embedding,
}

/// What loading the files and opening one context will reserve from the
/// budget at most, read from the headers alone, so a process that does not
/// load the model can hold the same bytes (specs/0028, WRK-4). An embedding
/// context is capped by the model's own context, so it may reserve less.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadReservation {
    pub model_bytes: u64,
    pub context_bytes: u64,
}

impl LoadReservation {
    pub fn total(&self) -> u64 {
        self.model_bytes.saturating_add(self.context_bytes)
    }
}

pub fn load_reservation(
    files: &dyn ModelFiles,
    device: ComputeDevice,
    context_tokens: u32,
    context_use: ContextUse,
) -> Result<LoadReservation, LoadModelError> {
    let plan = plan_model(files, device)?;
    let context = match context_use {
        ContextUse::Chat { sequences } => memory::shared_context_memory(
            &plan.shape,
            context_tokens,
            memory::runtime_ubatch(context_tokens),
            sequences,
        )?,
        ContextUse::Embedding => memory::shared_context_memory(
            &plan.shape,
            context_tokens,
            context_tokens,
            crate::embed::EMBEDDING_SEQUENCES,
        )?,
    };
    Ok(LoadReservation {
        model_bytes: plan.reserved_bytes,
        context_bytes: context.reservation(),
    })
}

fn entry_bytes_of(files: &dyn ModelFiles) -> Result<u64, MemoryError> {
    files
        .entry_bytes()
        .map_err(|source| MemoryError::ModelFileUnreadable {
            path: files.entry_path().display().to_string(),
            source,
        })
}

/// The header facts a load rests on, read before anything is reserved.
struct ModelPlan {
    shape: memory::ModelShape,
    model_memory: memory::ModelMemory,
    projector_header: Option<ProjectorHeader>,
    /// The model's weights and repack copies, and the projector's weights
    /// twice (its file and the CPU plan) with its encoder buffers
    /// (specs/0022, MEM-6; specs/0026, VIS-1).
    reserved_bytes: u64,
}

fn plan_model(files: &dyn ModelFiles, device: ComputeDevice) -> Result<ModelPlan, LoadModelError> {
    let header = read_header(files)?;
    let shape = memory::ModelShape::from_header(&header)?;
    let (model_memory, model_reserved_bytes) = model_memory_for(&header, files, device)?;
    drop(header);
    let projector_header = read_projector_header(files)?;
    let projector_reserved_bytes = projector_header.as_ref().map_or(0, |projector| {
        projector
            .tensor_bytes
            .saturating_mul(2)
            .saturating_add(PROJECTOR_ENCODER_ALLOWANCE)
    });
    Ok(ModelPlan {
        shape,
        model_memory,
        projector_header,
        reserved_bytes: model_reserved_bytes.saturating_add(projector_reserved_bytes),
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
    pub projector: Option<ProjectorInfo>,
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
            .field("flash_attention", facts.flash_attention.as_str());
        if let Some(projector) = &facts.projector {
            event = event
                .field("projector", projector.digest)
                .field("projector_type", projector.projector_type.as_str())
                .field("vision", projector.capabilities.vision)
                .field("audio", projector.capabilities.audio);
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
    authorize_load(session, &bundle)?;
    let record = LoadRecord::of(&bundle);
    let model = load_files(Box::new(bundle), device, n_threads, budget)?;
    // The load is recorded before the model is handed out, and a record
    // that cannot be written drops the model (specs/0003, LOG-6).
    record.record_loaded(&model.loaded_facts(), None)?;
    Ok(model)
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
    let real_model_path = files.entry_path();
    let n_threads = validated_thread_count(n_threads)?;
    // Reserved before any llama.cpp code runs, so a refused load costs
    // nothing (specs/0004, CAP-3; specs/0022, MEM-6).
    let ModelPlan {
        shape,
        model_memory,
        projector_header,
        reserved_bytes,
    } = plan_model(files.as_ref(), device)?;
    let memory = budget.reserve(reserved_bytes, "The language model")?;

    let (placement, model_params) = match device {
        ComputeDevice::Cpu { repack } => (
            Placement::Cpu,
            LlamaModelParams::default()
                .with_devices(&[])?
                .with_n_gpu_layers(0)
                .with_use_extra_bufts(repack),
        ),
        ComputeDevice::Gpu => {
            let offload = memory::plan_gpu_offload(entry_bytes_of(files.as_ref())?)?;
            // After offloading, llama.cpp keeps the CPU-side tensors mapped,
            // and a mapped fragment keeps the whole sealed copy resident.
            // Without mmap the weights are read into their own buffers and
            // the file is closed, so the copy is freed when the files drop.
            // Loading then briefly holds the copy plus the CPU-side tensors,
            // which llama.cpp puts in page-locked host buffers.
            let use_mmap = !files.is_sealed_in_memory();
            (
                Placement::Gpu {
                    device_index: offload.device_index,
                },
                LlamaModelParams::default()
                    .with_devices(&[offload.device_index])?
                    .with_n_gpu_layers(offload.gpu_layers)
                    .with_use_mmap(use_mmap),
            )
        }
    };

    info!(
        ?placement,
        n_threads,
        weights = model_memory.weights,
        repack = model_memory.repack,
        reserved = reserved_bytes,
        "Loading model"
    );

    let model_params = pin!(model_params);
    let load_span = info_span!("model_load", path = %real_model_path.display());
    let _guard = load_span.enter();

    #[cfg(not(windows))]
    let loaded = LlamaModel::load_from_file(&LLAMA_BACKEND, real_model_path, &model_params);
    // A second open by path could be redirected by a junction, so Windows
    // loads through the handle the file was verified and pinned through
    // (specs/0002, WIN-10).
    #[cfg(windows)]
    let loaded = {
        let verified_stream = VerifiedCFile::open(files.entry_file())?;
        unsafe {
            LlamaModel::load_from_file_ptr(&LLAMA_BACKEND, verified_stream.0.cast(), &model_params)
        }
    };
    let language_model = loaded.map_err(|e| {
        let error_msg = format!(
            "Bad model path: {} - Llama.cpp error: {}",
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

    Ok(Model {
        language_model,
        projector,
        digest: files.digest(),
        version: files.version(),
        placement,
        n_threads,
        budget: Arc::clone(budget),
        shape,
        model_memory,
        grammar_engine: std::sync::OnceLock::new(),
        reserved_bytes,
        _memory: memory,
        #[cfg(windows)]
        _verified_files: files,
    })
}

const SECURITY_EVENT_SOURCE: &str = env!("CARGO_PKG_NAME");

/// Opens the projector through llama.cpp beside the loaded model, which
/// checks that the two fit (the projector's embedding width against the
/// model's), on the CPU with the worker's thread count.
fn open_projector(
    files: &dyn ModelFiles,
    language_model: &LlamaModel,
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
    let params = llama_cpp_2::mtmd::MtmdContextParams {
        use_gpu: false,
        print_timings: false,
        n_threads,
        ..llama_cpp_2::mtmd::MtmdContextParams::default()
    };
    let context = llama_cpp_2::mtmd::MtmdContext::init_from_file(path, language_model, &params)?;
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
        // which verification left wherever its last read ended; llama.cpp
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

#[derive(Debug)]
pub(crate) struct Worker<'a, S> {
    pub(crate) n_past: i32,
    /// The micro-batch a media chunk is decoded in (specs/0026, VIS-4).
    pub(crate) n_ubatch: i32,
    pub(crate) ctx: LlamaContext<'a>,
    pub(crate) big_batch: LlamaBatch<'a>,
    pub(crate) small_batch: LlamaBatch<'a>,
    pub(crate) tokenizer: Tokenizer<'a>,
    /// The loaded model, for what its context does not hold: its
    /// grammars.
    pub(crate) model: &'a Model,

    pub(crate) extra: S,
    // Returned to the budget when the worker ends (specs/0004, CAP-4).
    _memory: MemoryReservation,
}

/// What a context is created for: a chat decodes token by token with a
/// cache, an embedding context pools a whole input (specs/0023, VEN-24).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ContextKind {
    Chat,
    Embedding,
}

impl ContextKind {
    fn reservation_name(self) -> &'static str {
        match self {
            ContextKind::Chat => "The chat context",
            ContextKind::Embedding => "The embedding context",
        }
    }
}

#[derive(Debug)]
pub enum WriteOutput {
    Token(String),
    Done(String),
    /// The answer so far, ended because no context cell was left for its
    /// next token (specs/0063, SCH-10).
    DoneAtContextLimit(String),
    Refused(crate::errors::Refusal),
    Failed(crate::errors::GenerationFailure),
    /// How many of the answer's tokens were a thinking block withheld from
    /// its text under a grammar; sent just before the end (specs/0077,
    /// EFM-9).
    ReasoningTokens(u32),
}

// Common methods for any workstate type
impl<'a, T> Worker<'a, T> {
    pub(crate) fn new_with_type(
        model: &'a Model,
        n_ctx: u32,
        extra: T,
        kind: ContextKind,
    ) -> Result<Worker<'a, T>, InitWorkerError> {
        info!("Initializing worker");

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

        // An embedding model reads a whole input in one micro-batch, since
        // pooled, non-causal attention cannot span two (llama.cpp refuses
        // a sequence longer than the micro-batch), so its micro-batch is
        // the context.
        let n_ubatch = match kind {
            ContextKind::Chat => memory::runtime_ubatch(n_ctx),
            ContextKind::Embedding => n_ctx,
        };
        // An embedding context reads several inputs in one decode, one
        // sequence each (specs/0063, KVM-1); a chat worker's has one.
        let sequences = match kind {
            ContextKind::Chat => std::num::NonZeroU32::MIN,
            ContextKind::Embedding => crate::embed::EMBEDDING_SEQUENCES,
        };
        let (ctx_plan, context_memory) =
            memory::plan_shared_context(n_ctx, n_ubatch, sequences, model.placement, &model.shape)?;
        let memory = model
            .budget
            .reserve(context_memory.reservation(), kind.reservation_name())?;
        info!(
            n_ctx = ctx_plan.n_ctx,
            kv = context_memory.kv,
            recurrent = context_memory.recurrent,
            compute = context_memory.compute,
            output = context_memory.output,
            reserved = context_memory.reservation(),
            "Reserved the context"
        );

        let ctx = {
            let n_ctx = ctx_plan.n_ctx;
            let n_ubatch = ctx_plan.n_ubatch;

            let ctx_params = LlamaContextParams::default()
                .with_n_ctx(std::num::NonZero::new(n_ctx))
                .with_n_batch(n_ctx) // n_batch sets the max size of a batch (i.e. max prompt size)
                .with_n_ubatch(n_ubatch)
                .with_n_threads(model.n_threads)
                .with_n_threads_batch(model.n_threads)
                .with_op_offload(matches!(model.placement, Placement::Gpu { .. }))
                .with_n_seq_max(sequences.get())
                .with_kv_unified(sequences.get() > 1)
                .with_flash_attention_policy(
                    FlashAttention::for_placement(model.placement).policy(),
                )
                .with_embeddings(matches!(kind, ContextKind::Embedding))
                .with_pooling_type(match kind {
                    ContextKind::Chat => LlamaPoolingType::None,
                    // The model's own pooling, from its metadata (VEN-24).
                    ContextKind::Embedding => LlamaPoolingType::Unspecified,
                });

            // Create inference context and sampler
            model
                .language_model
                .new_context(&LLAMA_BACKEND, ctx_params)?
        };

        let big_batch = LlamaBatch::new(ctx.n_ctx() as usize, 1);
        let small_batch = LlamaBatch::new(1, 1);

        let tokenizer =
            Tokenizer::new(&model.language_model).with_projector(model.projector_context());
        let n_ubatch =
            i32::try_from(ctx.n_ubatch()).map_err(|_| InitWorkerError::ContextSizeZero)?;

        let state = Worker {
            n_past: 0,
            n_ubatch,
            ctx,
            big_batch,
            small_batch,
            extra,
            tokenizer,
            model,
            _memory: memory,
        };
        Ok(state)
    }

    #[tracing::instrument(level = "trace", skip(self))]
    pub fn reset_context(&mut self) -> &mut Self {
        self.ctx.clear_kv_cache();
        self.n_past = 0;
        self
    }

    pub fn read_chunks(
        &mut self,
        chunks: TokenizerChunks,
        inference_lock_token: &MutexGuard<'_, GlobalInferenceLockToken>,
    ) -> Result<&mut Self, ReadError> {
        for chunk in chunks.into_iter() {
            match chunk {
                TokenizerChunk::Text(tokens, _) => {
                    self.read_text_tokens(tokens, inference_lock_token)?;
                }
                TokenizerChunk::Media(media, _) => {
                    self.read_media_chunk(&media, inference_lock_token)?;
                }
            }
        }

        Ok(self)
    }

    /// Encodes a medium through the projector and decodes its embeddings
    /// into the context, in micro-batches, moving `n_past` past it
    /// (specs/0026, VIS-4).
    fn read_media_chunk(
        &mut self,
        media: &crate::tokenizer::MediaChunk,
        _inference_lock_token: &MutexGuard<'_, GlobalInferenceLockToken>,
    ) -> Result<&mut Self, ReadError> {
        let (projector, _) = self
            .tokenizer
            .projector()
            .ok_or(ReadError::MediaWithoutProjector)?;
        let decode_span = debug_span!("read media", n_positions = media.n_positions());
        let decode_guard = decode_span.enter();
        let new_n_past = media.chunk().eval_single(
            projector,
            &self.ctx,
            self.n_past,
            0,
            self.n_ubatch,
            false,
        )?;
        drop(decode_guard);
        self.n_past = new_n_past;
        debug!("Completed read media operation, n_past: {}", self.n_past);
        Ok(self)
    }

    // ---------- IMPORTANT ----------
    // Should only be used under a global inference lock
    // This is a safety meassure to prevent bugs from multiple
    // contexts with the same model. It might not be necessary
    // but assume it is.
    #[tracing::instrument(level = "trace", skip(self))]
    fn read_text_tokens(
        &mut self,
        tokens: Vec<LlamaToken>,
        inference_lock_token: &MutexGuard<'_, GlobalInferenceLockToken>,
    ) -> Result<&mut Self, ReadError> {
        let n_tokens = tokens.len();
        debug!(n_tokens, "Reading tokens:");

        // can't read nothing
        debug_assert!(!tokens.is_empty());
        // can't read more than the context size
        debug_assert!(tokens.len() < self.ctx.n_ctx() as usize);

        {
            debug!("Populating batch");
            // make batch
            self.big_batch.clear();
            let seq_ids = &[0];
            for (i, token) in (0..).zip(tokens.iter()) {
                // Only the last token's logits are needed (sampling).
                let output_logits = i == n_tokens - 1;
                self.big_batch
                    .add(*token, self.n_past + i as i32, seq_ids, output_logits)?;
            }
        }

        // llm go brr
        let decode_span = debug_span!("read decode", n_tokens = n_tokens);
        let decode_guard = decode_span.enter();
        self.ctx.decode(&mut self.big_batch)?;
        drop(decode_guard);
        // brrr

        self.n_past += tokens.len() as i32;

        debug!("Completed read tokens operation, n_past: {}", self.n_past);

        Ok(self)
    }

    #[tracing::instrument(level = "trace", skip(self))]
    pub fn remove_all_tokens_from_index_from_ctx(
        &mut self,
        index: usize,
    ) -> Result<(), KvCacheConversionError> {
        if self.n_past <= index as i32 {
            return Ok(());
        }

        let seq_rm_success = self
            .ctx
            .clear_kv_cache_seq(Some(0), Some(index as u32), None)?;

        if seq_rm_success {
            self.n_past = index as i32;
        } else {
            // Partial sequence removal is not supported by this model's memory type
            // (e.g. hybrid models with recurrent components). Fall back to full reset.
            warn!(
                index,
                n_past = self.n_past,
                "Partial KV cache removal not supported, falling back to full context reset"
            );
            self.reset_context();
        }

        Ok(())
    }
}

/// Owns a background worker thread's resources and ensures clean shutdown.
///
/// When dropped: sets the optional stop flag, closes the message channel (causing the
/// worker's `recv()` to return `Err`), then joins the thread. This ordering guarantees
/// the worker has fully exited before any statics (e.g. `LLAMA_BACKEND`) are destroyed.
pub(crate) struct WorkerGuard<T> {
    pub(crate) msg_tx: Option<std::sync::mpsc::Sender<T>>,
    join_handle: Option<std::thread::JoinHandle<()>>,
    should_stop: Option<Arc<AtomicBool>>,
}

impl<T> WorkerGuard<T> {
    pub(crate) fn new(
        msg_tx: std::sync::mpsc::Sender<T>,
        join_handle: std::thread::JoinHandle<()>,
        should_stop: Option<Arc<AtomicBool>>,
    ) -> Self {
        Self {
            msg_tx: Some(msg_tx),
            join_handle: Some(join_handle),
            should_stop,
        }
    }

    /// Send a message to the worker. Returns false if the worker is gone.
    pub(crate) fn send(&self, msg: T) -> bool {
        self.msg_tx.as_ref().is_some_and(|tx| tx.send(msg).is_ok())
    }

    /// Signal the worker to stop mid-generation (no-op if no stop flag).
    pub(crate) fn stop(&self) {
        if let Some(ref flag) = self.should_stop {
            flag.store(true, Ordering::Relaxed);
        }
    }
}

impl<T> Drop for WorkerGuard<T> {
    fn drop(&mut self) {
        if let Some(ref stop) = self.should_stop {
            stop.store(true, Ordering::Relaxed);
        }
        drop(self.msg_tx.take());
        if let Some(handle) = self.join_handle.take() {
            if let Err(e) = handle.join() {
                error!("Worker panicked: {:?}", e);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    /// Windows hands llama.cpp the verified file as an open `FILE*` instead
    /// of a path (specs/0002). This loads the real test model that way, with
    /// and without memory mapping, and checks it matches a load by path.
    #[test]
    fn model_loads_through_an_open_file_pointer() {
        let path = crate::test_utils::test_model_path();
        let c_path = CString::new(path.clone()).expect("Test model path contains a NUL byte");
        for use_mmap in [true, false] {
            let params = LlamaModelParams::default()
                .with_devices(&[])
                .expect("Failed to select the CPU device")
                .with_n_gpu_layers(0)
                .with_use_mmap(use_mmap);
            let by_path = LlamaModel::load_from_file(&LLAMA_BACKEND, &path, &params)
                .expect("Failed to load the test model by path");

            let file = unsafe { libc::fopen(c_path.as_ptr(), c"rb".as_ptr()) };
            assert!(!file.is_null(), "Failed to open the test model {path}");
            let by_file =
                unsafe { LlamaModel::load_from_file_ptr(&LLAMA_BACKEND, file.cast(), &params) };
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
    /// that, and returns the bytes on drop.
    #[test]
    fn model_reservation_is_taken_refused_and_returned() {
        let test_store = crate::test_utils::signed_test_store();
        let reservation = crate::test_utils::test_model_reservation(true);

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
        assert_eq!(exact_budget.reserved_bytes(), reservation);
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
