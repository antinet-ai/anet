//! The projector beside a model and media in a conversation (specs/0026,
//! VIS-1, VIS-3, VIS-4). Needs `TEST_MODEL` (the text-only chat model) and
//! `ANET_TEST_VISION_MODEL`, a GGUF vision model whose projector sits
//! beside it as `<stem>.mmproj.gguf`.

use anet_explain::chat::{Completion, CompletionRequest, MediaItem, MediaKind};
use anet_explain::engine_loop::{EngineSettings, ModelEngine, RequestClass};
use anet_explain::errors::{LoadModelError, ProjectorError, Refusal, RequestError};
use anet_explain::llm::{get_model, ComputeDevice, Model};
use anet_explain::sampler_config::SamplerPresets;
use anet_explain::tokenizer::Tokenizer;
use anet_explain::EngineBudget;
use anet_test_support::{OpenedSite, SignedModelSite, PERSON_PASSWORD};
use anet_trust::sign::{sign_bundle_directory, BundleSpec};
use anet_trust::{BundleKind, ModelRole, Password, Sha256Digest, PROJECTOR_FILE_NAME};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[path = "vision/leaving.rs"]
mod leaving;

const VISION_MODEL_VARIABLE: &str = "ANET_TEST_VISION_MODEL";

fn vision_model_path() -> PathBuf {
    PathBuf::from(std::env::var_os(VISION_MODEL_VARIABLE).unwrap_or_else(|| {
        panic!("Set {VISION_MODEL_VARIABLE} to a vision model's GGUF file with its projector beside it")
    }))
    .canonicalize()
    .unwrap()
}

fn projector_path() -> PathBuf {
    let model = vision_model_path();
    let stem = model.file_stem().unwrap().to_str().unwrap();
    model.with_file_name(format!("{stem}.mmproj.gguf"))
}

fn link_or_copy(source: &Path, target: &Path) {
    std::fs::hard_link(source, target)
        .or_else(|_| std::fs::copy(source, target).map(|_| ()))
        .unwrap();
}

/// Signs `model` (with the projector beside it when asked) as version
/// `version` of the explanation role and imports it into the site.
fn import_model(
    site: &SignedModelSite,
    opened: &OpenedSite,
    name: &str,
    model: &Path,
    projector: Option<&Path>,
    version: u64,
) -> Sha256Digest {
    let source = site.workspace.path().join(format!("source-{name}"));
    std::fs::create_dir(&source).unwrap();
    let entry = format!("{name}.gguf");
    link_or_copy(model, &source.join(&entry));
    if let Some(projector) = projector {
        link_or_copy(projector, &source.join(PROJECTOR_FILE_NAME));
    }
    sign_bundle_directory(
        &source,
        &BundleSpec {
            role: ModelRole::explanation(),
            kind: BundleKind::Base,
            version,
            base_bundle: None,
            entry,
        },
        &site.vendor_keys,
    )
    .unwrap();
    let engineer = opened
        .access
        .login_person("engineer", &Password::new(PERSON_PASSWORD))
        .unwrap();
    opened.store.import(&engineer, &source).unwrap()
}

/// Loads through the one opened site of a test: on Windows a loaded model
/// keeps its bundle pinned, and with it the store's log, which a second
/// opener in the same process is refused.
fn load(opened: &OpenedSite, digest: Sha256Digest) -> Result<Model, LoadModelError> {
    let budget = EngineBudget::new(16 << 30, NonZeroU32::new(2).unwrap()).unwrap();
    get_model(
        &opened.product,
        opened.store.verified_bundle(digest).unwrap(),
        ComputeDevice::Cpu { repack: true },
        NonZeroU32::new(2).unwrap(),
        &budget,
    )
}

/// A 32 by 32 gradient, the same bytes every run.
fn image() -> MediaItem {
    image_with_blue(128)
}

fn image_with_blue(blue: u8) -> MediaItem {
    let side = 32u32;
    let mut rgb = Vec::with_capacity((side * side * 3) as usize);
    for y in 0..side {
        for x in 0..side {
            rgb.extend_from_slice(&[(x * 8) as u8, (y * 8) as u8, blue]);
        }
    }
    MediaItem {
        sha256: Sha256Digest::of_bytes(&rgb).to_string(),
        kind: MediaKind::Image {
            width: side,
            height: side,
            rgb,
        },
    }
}

fn engine(model: Arc<Model>, context_cells: u32) -> ModelEngine {
    engine_with_store(model, context_cells, 0, 0)
}

fn engine_with_store(
    model: Arc<Model>,
    context_cells: u32,
    stored_prefixes: u32,
    prefix_store_bytes: u64,
) -> ModelEngine {
    ModelEngine::start(
        model,
        EngineSettings {
            context_cells,
            sequence_count: NonZeroU32::MIN,
            stored_prefixes,
            prefix_store_bytes,
            max_waiting: 4,
            waiting_limit: std::time::Duration::from_secs(30),
            output_reserve_cells: 6,
            prompt_chunk_beside_answers: 256,
            max_draft_tokens: 0,
            cache: anet_explain::memory::CacheChoice::FULL,
            completion_only: false,
        },
    )
    .unwrap()
}

fn complete(engine: &ModelEngine, request: CompletionRequest) -> Completion {
    engine.complete(request, RequestClass::Standard).completion
}

fn request(user_message: String, media: Vec<MediaItem>) -> CompletionRequest {
    CompletionRequest {
        system_prompt: None,
        history: Vec::new(),
        user_message,
        tools: None,
        media,
        sampler_config: SamplerPresets::greedy(),
        max_response_tokens: Some(NonZeroU32::new(6).unwrap()),
        template_variables: Some(std::collections::HashMap::from([(
            "enable_thinking".to_string(),
            false,
        )])),
        fresh_context: false,
        refuse_without_room_for: None,
        owner: "test".to_string(),
    }
}

/// VIS-1: the projector loads beside its model and says what it reads;
/// the text model carries none and refuses media; a projector beside a
/// model of another family is refused at load.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn projectors_load_beside_their_models_and_mismatches_are_refused() {
    let site = SignedModelSite::prepare(|_| {});
    let opened = site.open();
    let vision_digest = import_model(
        &site,
        &opened,
        "vision",
        &vision_model_path(),
        Some(&projector_path()),
        2,
    );
    let vision = load(&opened, vision_digest).unwrap();
    let projector = vision
        .projector()
        .expect("the vision model carries a projector");
    assert!(projector.capabilities.vision, "{projector:?}");
    assert!(projector.tensor_bytes > 0, "{projector:?}");

    let text = load(&opened, site.digest).unwrap();
    assert!(text.projector().is_none());
    let chat = engine(Arc::new(text), 1024);
    let marker = Tokenizer::media_marker();
    let mut completion = complete(
        &chat,
        request(format!("{marker}What is this?"), vec![image()]),
    );
    let started = (&mut completion.started).await.unwrap();
    assert!(
        matches!(
            started,
            Err(RequestError::Refused(Refusal::MediaNotSupported))
        ),
        "{started:?}"
    );

    let mismatched_digest = import_model(
        &site,
        &opened,
        "mismatch",
        &site.model_path,
        Some(&projector_path()),
        3,
    );
    let mismatched = load(&opened, mismatched_digest);
    assert!(
        matches!(
            mismatched,
            Err(LoadModelError::Projector(ProjectorError::Init(_)))
        ),
        "{:?}",
        mismatched.err()
    );
}

/// VIS-3, VIS-4: a medium becomes chunks behind its marker and the same
/// medium costs the same positions on a second turn; a marker without a
/// medium is refused; more media than the context holds is refused rather
/// than shifted.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn media_become_chunks_and_never_shift_out_of_the_context() {
    let site = SignedModelSite::prepare(|_| {});
    let opened = site.open();
    let vision_digest = import_model(
        &site,
        &opened,
        "vision",
        &vision_model_path(),
        Some(&projector_path()),
        2,
    );
    let vision = Arc::new(load(&opened, vision_digest).unwrap());
    let marker = Tokenizer::media_marker();
    let chat = engine(Arc::clone(&vision), 1024);

    let mut text_only = complete(&chat, request("What is this?".to_string(), Vec::new()));
    let text_tokens = (&mut text_only.started)
        .await
        .unwrap()
        .unwrap()
        .prompt_tokens;
    text_only.stream.completed().await.unwrap();

    let mut first = complete(
        &chat,
        request(format!("{marker}What is this?"), vec![image()]),
    );
    let first_tokens = (&mut first.started).await.unwrap().unwrap().prompt_tokens;
    first.stream.completed().await.unwrap();
    assert!(
        first_tokens > text_tokens,
        "{first_tokens} against {text_tokens}"
    );

    let mut second = complete(
        &chat,
        request(format!("{marker}What is this?"), vec![image()]),
    );
    let second_tokens = (&mut second.started).await.unwrap().unwrap().prompt_tokens;
    second.stream.completed().await.unwrap();
    assert_eq!(second_tokens, first_tokens);

    let mut unmatched = complete(&chat, request(format!("{marker}What is this?"), Vec::new()));
    let outcome = (&mut unmatched.started).await.unwrap();
    assert!(outcome.is_err(), "a marker without a medium was accepted");

    let small = engine(Arc::clone(&vision), 256);
    let media_positions = first_tokens - text_tokens;
    let count = 256 / media_positions + 1;
    let markers: String = std::iter::repeat_n(marker, count as usize).collect();
    let mut too_many = complete(
        &small,
        request(
            format!("{markers}Describe them."),
            (0..count).map(|_| image()).collect(),
        ),
    );
    let outcome = (&mut too_many.started).await.unwrap();
    assert!(
        outcome.is_err(),
        "{count} media of {media_positions} positions fitted a context of 256"
    );
}
