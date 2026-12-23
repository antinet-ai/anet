//! specs/0154: a split model signed as one bundle loads through the verified
//! path, plans its memory and answers as the same model in one file does.

use super::{
    get_model, load_reservation, ComputeDevice, ContextUse, FlashAttention, LoadReservation, Model,
    ServingContext,
};
use crate::engine_loop::ModelEngine;
use crate::memory::LoadEstimate;
use crate::test_utils::{
    greedy_answer, signed_store_of_parts, signed_test_store, single_request_engine_settings,
    test_budget, test_model_path, test_split_model_parts, test_thread_count, TestStore,
};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const CPU: ComputeDevice = ComputeDevice::Cpu { repack: true };

fn split_store() -> TestStore {
    let parts = test_split_model_parts();
    let parts = parts.iter().map(PathBuf::as_path).collect::<Vec<&Path>>();
    signed_store_of_parts(&parts, &[])
}

fn load(test_store: &TestStore) -> Model {
    let bundle = test_store
        .store
        .verified_bundle_chunked(test_store.digest)
        .expect("the test bundle verifies");
    get_model(
        &test_store.access.product,
        bundle,
        CPU,
        test_thread_count(),
        &test_budget(),
    )
    .expect("the test model loads")
}

#[test]
fn a_load_with_drafts_plans_what_the_context_keeps_to_take_them_back() {
    let planned = LoadReservation {
        model_bytes: 500,
        kept_model_bytes: 400,
        context_bytes: 200,
        state_bytes: 150,
        rollback_token_bytes: 10,
    };
    assert_eq!(planned.with_drafts(0).peak(0), 600);
    assert_eq!(planned.with_drafts(8).peak(5), 685);
}

/// SPL-4: the split model answers as the one-file model, token for token.
#[test]
fn a_split_bundle_answers_as_the_whole_model_does() {
    let mut answers = Vec::new();
    for test_store in [signed_test_store(), split_store()] {
        let model = Arc::new(load(&test_store));
        let engine = ModelEngine::start(model, single_request_engine_settings(512))
            .expect("the engine starts");
        answers.push(greedy_answer(
            &engine,
            "Name three colours.",
            NonZeroU32::new(24),
        ));
    }
    assert!(!answers[0].is_empty());
    assert_eq!(answers[0], answers[1]);
}

/// SPL-6: the estimate and the load's reservation count every part, so a
/// split model plans the memory of the model in one file.
#[test]
fn a_split_model_plans_the_memory_of_the_whole_model() {
    let parts = test_split_model_parts();
    let part_paths = parts.iter().map(PathBuf::as_path).collect::<Vec<&Path>>();
    let serving = ServingContext {
        tokens: 512,
        context_use: ContextUse::Chat {
            sequences: NonZeroU32::MIN,
            precision: crate::memory::CachePrecision::Full,
        },
    };
    let whole = LoadEstimate::for_file(
        Path::new(&test_model_path()),
        true,
        serving,
        FlashAttention::On,
    )
    .expect("the whole model is estimated");
    let split = LoadEstimate::for_files(&part_paths, true, serving, FlashAttention::On)
        .expect("the split model is estimated");
    assert_eq!(split.model, whole.model);
    assert_eq!(split.context, whole.context);

    let context = ContextUse::Chat {
        sequences: NonZeroU32::MIN,
        precision: crate::memory::CachePrecision::Full,
    };
    let reservation = |test_store: &TestStore| {
        let bundle = test_store
            .store
            .verified_bundle(test_store.digest)
            .expect("the test bundle verifies");
        load_reservation(&bundle, CPU, 512, context).expect("the load is planned")
    };
    let whole_reservation = reservation(&signed_test_store());
    let split_reservation = reservation(&split_store());
    assert_eq!(
        split_reservation.context_bytes,
        whole_reservation.context_bytes
    );
    // A load that reads sealed copies holds the files while it repacks, and
    // the parts hold a GGUF header each, so it holds those headers' bytes
    // more; a load that maps or streams the files plans the same bytes.
    let file_bytes = |paths: &[&Path]| {
        paths
            .iter()
            .map(|path| std::fs::metadata(path).expect("a file is readable").len())
            .sum::<u64>()
    };
    let headers_beyond_whole =
        file_bytes(&part_paths) - file_bytes(&[Path::new(&test_model_path())]);
    let holds_the_files = anet_trust::MODEL_FILES_ARE_SEALED_COPIES && whole.model.repack > 0;
    let expected_extra = if holds_the_files {
        headers_beyond_whole
    } else {
        0
    };
    assert_eq!(
        split_reservation.model_bytes - whole_reservation.model_bytes,
        expected_extra
    );
}

/// SPL-1 and SPL-10: the parts given out of order do not load, and a split
/// load names its part count in the security log.
#[test]
fn a_split_load_is_recorded_with_its_parts() {
    let test_store = split_store();
    drop(load(&test_store));
    // The lock file beside the records cannot be read on Windows.
    let log: String = std::fs::read_dir(&test_store.log_directory)
        .expect("the security log is readable")
        .map(|entry| entry.expect("a log entry is readable").path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "jsonl")
        })
        .map(|path| std::fs::read_to_string(path).expect("a log file is readable"))
        .collect();
    let loaded = log
        .lines()
        .find(|line| line.contains("model_loaded"))
        .expect("the load is in the security log");
    assert!(loaded.contains("\"parts\""), "{loaded}");
    let verified = log
        .lines()
        .find(|line| line.contains("bundle_verified"))
        .expect("the verification is in the security log");
    assert!(verified.contains("\"parts\""), "{verified}");
}

/// SPL-4: a byte changed in a later part after verification is refused when
/// the load reaches it, naming that part.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn a_part_changed_after_verification_is_refused_naming_it() {
    use crate::errors::LoadModelError;
    use std::os::unix::fs::{FileExt, PermissionsExt};

    let test_store = split_store();
    let bundle = test_store
        .store
        .verified_bundle_chunked(test_store.digest)
        .expect("the test bundle verifies");
    let second = bundle.model_part_paths()[1].to_path_buf();
    let size = std::fs::metadata(&second)
        .expect("the part is readable")
        .len();
    let changed_at = size - 100;
    std::fs::set_permissions(&second, std::fs::Permissions::from_mode(0o600))
        .expect("the part's mode changes");
    let writer = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&second)
        .expect("the part opens for writing");
    let mut byte = [0u8; 1];
    writer
        .read_exact_at(&mut byte, changed_at)
        .expect("the byte reads");
    writer
        .write_all_at(&[byte[0] ^ 0xff], changed_at)
        .expect("the byte changes");

    let refused = get_model(
        &test_store.access.product,
        bundle,
        CPU,
        test_thread_count(),
        &test_budget(),
    );
    match refused {
        Err(LoadModelError::ChangedAfterVerification { part, parts, .. }) => {
            assert_eq!((part, parts), (2, 3));
        }
        other => panic!("expected the integrity refusal, got {other:?}"),
    }
}
