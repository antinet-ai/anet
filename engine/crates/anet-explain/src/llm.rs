use crate::budget::{EngineBudget, MemoryReservation};
use crate::errors::{InitWorkerError, LoadModelError, MemoryError, ReadError, UnsupportedCpuError};
use crate::memory;
use crate::tokenizer::{Tokenizer, TokenizerChunk, TokenizerChunks};
use anet_trust::{BundleKind, ModelRole, SecurityEvent, SecurityEventKind, VerifiedBundle};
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

static LLAMA_BACKEND: LazyLock<LlamaBackend> =
    LazyLock::new(|| LlamaBackend::init().expect("Failed to initialize llama backend"));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeDevice {
    Cpu,
    Gpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placement {
    Cpu,
    Gpu { device_index: usize },
}

#[derive(Debug)]
pub struct Model {
    pub(crate) language_model: LlamaModel,
    pub(crate) placement: Placement,
    pub(crate) n_threads: i32,
    pub(crate) budget: Arc<EngineBudget>,
    // Dropped after the model, so the bytes go back once they are free
    // (specs/0004, CAP-3).
    _memory: MemoryReservation,
    // Fields drop in order, so the model is gone before its file is
    // unpinned, and nobody can write the file while the model maps it
    // (specs/0002, WIN-9).
    #[cfg(windows)]
    _verified_bundle: Box<VerifiedBundle>,
}

impl Model {
    pub fn max_ctx(&self) -> u32 {
        self.language_model.n_ctx_train()
    }

    pub fn budget(&self) -> &Arc<EngineBudget> {
        &self.budget
    }
}

/// A CPU load holds the mapped or sealed file plus the copy llama.cpp
/// repacks for its CPU kernels, measured at up to twice the file; a GPU load
/// holds the sealed copy while loading and whatever stays on the host
/// afterwards, which the file bounds (specs/0004).
fn model_reservation_bytes(
    entry_path: &std::path::Path,
    device: ComputeDevice,
) -> Result<u64, LoadModelError> {
    let entry_bytes = std::fs::metadata(entry_path)
        .map_err(|source| MemoryError::ModelFileUnreadable {
            path: entry_path.display().to_string(),
            source,
        })?
        .len();
    let factor = match device {
        ComputeDevice::Cpu => 2,
        ComputeDevice::Gpu => 1,
    };
    Ok(entry_bytes * factor)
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

// `is_x86_feature_detected!` answers true without asking the CPU for any
// feature enabled at compile time, and the compiler may use such a feature
// before the check runs, so the check below only works when none of them is.
// x86_64 Android is exempt for SSE4.2 and POPCNT because its ABI requires them.
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(
        all(
            any(target_feature = "sse4.2", target_feature = "popcnt"),
            not(all(target_arch = "x86_64", target_os = "android")),
        ),
        target_feature = "avx",
        target_feature = "avx2",
        target_feature = "fma",
        target_feature = "f16c",
        target_feature = "bmi1",
        target_feature = "bmi2",
        target_feature = "lzcnt",
    ),
))]
compile_error!(
    "anet-explain must be compiled for the target's default x86 CPU. Remove any \
     -C target-cpu or -C target-feature flag that enables SSE4.2, POPCNT, AVX, \
     AVX2, FMA, F16C, BMI1, BMI2 or LZCNT: it would compile out the CPU check and \
     override the llama.cpp instruction-set pins (specs/0001-cpu-floor)"
);

/// llama.cpp is built for exactly these instruction sets (see
/// engine/.cargo/config.toml), so on an older CPU its first vector
/// instruction would kill the process instead of returning an error. POPCNT,
/// BMI1 and LZCNT are listed because MSVC's /arch:AVX2 may also emit them.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn ensure_supported_cpu() -> Result<(), UnsupportedCpuError> {
    let instruction_sets = [
        ("SSE4.2", std::arch::is_x86_feature_detected!("sse4.2")),
        ("POPCNT", std::arch::is_x86_feature_detected!("popcnt")),
        ("AVX", std::arch::is_x86_feature_detected!("avx")),
        ("AVX2", std::arch::is_x86_feature_detected!("avx2")),
        ("FMA", std::arch::is_x86_feature_detected!("fma")),
        ("F16C", std::arch::is_x86_feature_detected!("f16c")),
        ("BMI1", std::arch::is_x86_feature_detected!("bmi1")),
        ("BMI2", std::arch::is_x86_feature_detected!("bmi2")),
        ("LZCNT", std::arch::is_x86_feature_detected!("lzcnt")),
    ];
    let missing: Vec<&'static str> = instruction_sets
        .iter()
        .filter(|(_, detected)| !detected)
        .map(|(name, _)| *name)
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    Err(UnsupportedCpuError { missing })
}

// The pinned instruction sets are x86 ones. Builds for other architectures
// use that architecture's baseline, which every supported CPU has.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn ensure_supported_cpu() -> Result<(), UnsupportedCpuError> {
    Ok(())
}

#[tracing::instrument(level = "info", skip(bundle, budget), fields(bundle = %bundle.digest()))]
pub fn get_model(
    bundle: VerifiedBundle,
    device: ComputeDevice,
    n_threads: NonZeroU32,
    budget: &Arc<EngineBudget>,
) -> Result<Model, LoadModelError> {
    if bundle.role() != ModelRole::Explanation || bundle.kind() != BundleKind::Base {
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
    ensure_supported_cpu()?;
    budget.check_threads(n_threads)?;
    let real_model_path = bundle.entry_path();
    let n_threads = validated_thread_count(n_threads)?;
    // Reserved before any llama.cpp code runs, so a refused load costs
    // nothing (specs/0004, CAP-3).
    let memory = budget.reserve(
        model_reservation_bytes(real_model_path, device)?,
        "The explanation model",
    )?;

    let (placement, model_params) = match device {
        ComputeDevice::Cpu => (
            Placement::Cpu,
            LlamaModelParams::default()
                .with_devices(&[])?
                .with_n_gpu_layers(0),
        ),
        ComputeDevice::Gpu => {
            let offload = memory::plan_gpu_offload(real_model_path)?;
            // After offloading, llama.cpp keeps the CPU-side tensors mapped,
            // and a mapped fragment keeps the whole sealed copy resident.
            // Without mmap the weights are read into their own buffers and
            // the file is closed, so the copy is freed when the bundle drops.
            // Loading then briefly holds the copy plus the CPU-side tensors,
            // which llama.cpp puts in page-locked host buffers.
            let use_mmap = !bundle.is_sealed_in_memory();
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

    info!(?placement, n_threads, "Loading model");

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
        let verified_stream = VerifiedCFile::open(bundle.entry_file())?;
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

    // The load is recorded before the model is handed out, and a record
    // that cannot be written drops the model (specs/0003, LOG-6).
    let event = SecurityEvent::new(SecurityEventKind::ModelLoaded, SECURITY_EVENT_SOURCE)
        .field("bundle", bundle.digest())
        .display_field("role", format_args!("{:?}", bundle.role()))
        .display_field("kind", format_args!("{:?}", bundle.kind()))
        .field("version", bundle.version())
        .field("signer", bundle.signer())
        .display_field("device", format_args!("{placement:?}"));
    bundle.security_log().record(event)?;

    Ok(Model {
        language_model,
        placement,
        n_threads,
        budget: Arc::clone(budget),
        _memory: memory,
        #[cfg(windows)]
        _verified_bundle: Box::new(bundle),
    })
}

const SECURITY_EVENT_SOURCE: &str = env!("CARGO_PKG_NAME");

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
#[tracing::instrument(level = "info", skip(bundle, budget), fields(bundle = %bundle.digest()))]
pub async fn get_model_async(
    bundle: VerifiedBundle,
    device: ComputeDevice,
    n_threads: NonZeroU32,
    budget: Arc<EngineBudget>,
) -> Result<Model, LoadModelError> {
    let (output_tx, mut output_rx) = tokio::sync::mpsc::channel(4096);
    std::thread::spawn(move || {
        output_tx.blocking_send(get_model(bundle, device, n_threads, &budget))
    });

    match output_rx.recv().await {
        Some(model) => model,
        None => Err(LoadModelError::ModelChannelError),
    }
}

#[derive(Debug)]
pub(crate) struct Worker<'a, S> {
    pub(crate) n_past: i32,
    pub(crate) ctx: LlamaContext<'a>,
    pub(crate) big_batch: LlamaBatch<'a>,
    pub(crate) small_batch: LlamaBatch<'a>,
    pub(crate) tokenizer: Tokenizer<'a>,

    pub(crate) extra: S,
    // Returned to the budget when the worker ends (specs/0004, CAP-4).
    _memory: MemoryReservation,
}

#[derive(Debug)]
pub enum WriteOutput {
    Token(String),
    Done(String),
}

// Common methods for any workstate type
impl<'a, T> Worker<'a, T> {
    pub(crate) fn new_with_type(
        model: &'a Model,
        n_ctx: u32,
        extra: T,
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

        let architecture = memory::ModelArchitecture {
            n_layers: model.language_model.n_layer(),
            n_embd: model.language_model.n_embd() as u32,
            n_head: model.language_model.n_head(),
            n_head_kv: model.language_model.n_head_kv(),
        };
        let ctx_plan = memory::plan_context(n_ctx, model.placement, &architecture)?;
        let context_bytes = memory::estimate_context_bytes(
            &architecture,
            ctx_plan.n_ctx,
            ctx_plan.n_ubatch,
            model.language_model.n_vocab() as u32,
        )?;
        let memory = model.budget.reserve(context_bytes, "The chat context")?;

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
                .with_embeddings(false)
                .with_pooling_type(LlamaPoolingType::None);

            // Create inference context and sampler
            model
                .language_model
                .new_context(&LLAMA_BACKEND, ctx_params)?
        };

        let big_batch = LlamaBatch::new(ctx.n_ctx() as usize, 1);
        let small_batch = LlamaBatch::new(1, 1);

        let tokenizer = Tokenizer::new(&model.language_model);

        let state = Worker {
            n_past: 0,
            ctx,
            big_batch,
            small_batch,
            extra,
            tokenizer,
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
            let TokenizerChunk::Text(tokens, _) = chunk;
            self.read_text_tokens(tokens, inference_lock_token)?;
        }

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
            bundle,
            ComputeDevice::Cpu,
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
            bundle,
            ComputeDevice::Cpu,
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

    /// specs/0004, CAP-3: a CPU load reserves twice the model file, refuses
    /// a budget one byte short of that, and returns the bytes on drop.
    #[test]
    fn model_reservation_is_taken_refused_and_returned() {
        let test_store = crate::test_utils::signed_test_store();
        let entry_bytes = std::fs::metadata(crate::test_utils::test_model_path())
            .expect("Failed to read the test model's size")
            .len();
        let reservation = 2 * entry_bytes;

        let short_budget = EngineBudget::new(reservation - 1, NonZeroU32::new(1).unwrap())
            .expect("Failed to make the short budget");
        let bundle = test_store
            .store
            .verified_bundle(test_store.digest)
            .expect("Failed to verify the test bundle");
        let result = get_model(
            bundle,
            ComputeDevice::Cpu,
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
            bundle,
            ComputeDevice::Cpu,
            NonZeroU32::new(1).unwrap(),
            &exact_budget,
        )
        .expect("Failed to load the test model within its exact budget");
        assert_eq!(exact_budget.reserved_bytes(), reservation);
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
            bundle,
            ComputeDevice::Cpu,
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
