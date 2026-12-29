//! Loads of the test model through verified chunks (specs/0137, CVL-2 to
//! CVL-4 and CVL-7), on Linux, where the store otherwise hands sealed copies.

use crate::errors::LoadModelError;
use crate::llm::{get_model, load_reservation, ComputeDevice, Model};
use crate::memory::{ContextUse, ServingContext};
use crate::shared_steps::{LogitsWanted, SharedStepContext, StepEntry};
use crate::test_utils::{
    signed_store_of, test_budget, test_model_path, test_thread_count, TestStore,
};
use anet_trust::VerifiedChunks;
use anet_lm::model::AddBos;
use std::num::NonZeroU32;
use std::os::unix::fs::{FileExt, PermissionsExt};

const CPU: ComputeDevice = ComputeDevice::Cpu { repack: true };

fn test_store() -> TestStore {
    signed_store_of(std::path::Path::new(&test_model_path()))
}

fn load(test_store: &TestStore, chunked: bool) -> Result<Model, LoadModelError> {
    let bundle = if chunked {
        test_store.store.verified_bundle_chunked(test_store.digest)
    } else {
        test_store.store.verified_bundle(test_store.digest)
    }
    .expect("the test model verifies");
    get_model(
        &test_store.access.product,
        bundle,
        CPU,
        test_thread_count(),
        &test_budget(),
    )
}

/// The model's greedy continuation of `prompt`, token by token.
fn greedy_tokens(model: &Model, prompt: &str, count: usize) -> Vec<i32> {
    let mut context =
        SharedStepContext::new(model, 512, NonZeroU32::MIN).expect("the step context starts");
    let mut tokens: Vec<i32> = model
        .language_model
        .str_to_token(prompt, AddBos::Always)
        .expect("the prompt tokenizes")
        .into_iter()
        .map(|token| token.0)
        .collect();
    let mut position = 0u32;
    let mut pending = tokens.clone();
    let mut chosen = Vec::with_capacity(count);
    for _ in 0..count {
        let rows = context
            .run_step(&[StepEntry {
                sequence: 0,
                first_position: position,
                tokens: &pending,
                logits: LogitsWanted::AfterLastToken,
            }])
            .expect("the step runs");
        position += pending.len() as u32;
        let logits = context.logits(rows[0][0]);
        let best = logits
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .map(|(index, _)| index as i32)
            .expect("the vocabulary is not empty");
        chosen.push(best);
        tokens.push(best);
        pending = vec![best];
    }
    chosen
}

/// CVL-2 and CVL-7: the chunk-verified load answers, with the same tokens
/// as a load through the sealed copy.
#[test]
fn a_chunk_verified_load_answers_as_the_sealed_copy_does() {
    let test_store = test_store();
    let prompt = "The three primary colours are";
    let through_copy = greedy_tokens(&load(&test_store, false).unwrap(), prompt, 12);
    let through_chunks = greedy_tokens(&load(&test_store, true).unwrap(), prompt, 12);
    assert_eq!(through_chunks, through_copy);
}

/// CVL-4: while it loads, a chunk-verified load reserves the held weights,
/// one chunk and the digest list, and not the whole file beside them.
#[test]
fn a_chunk_verified_load_reserves_no_copy_of_the_file() {
    let test_store = test_store();
    let serving = ServingContext {
        tokens: 512,
        context_use: ContextUse::Chat {
            sequences: NonZeroU32::MIN,
            precision: crate::memory::CachePrecision::Full,
            draft_tokens: 0,
        },
    };
    let sealed = test_store.store.verified_bundle(test_store.digest).unwrap();
    let chunked = test_store
        .store
        .verified_bundle_chunked(test_store.digest)
        .unwrap();
    let file_bytes = chunked
        .entry_chunks()
        .expect("the entry is chunk-verified")
        .size();
    let through_copy = load_reservation(&sealed, CPU, serving).unwrap();
    let through_chunks = load_reservation(&chunked, CPU, serving).unwrap();

    assert_eq!(
        through_copy.model_bytes - through_chunks.model_bytes,
        file_bytes - VerifiedChunks::memory_bytes_for(file_bytes),
        "the chunk-verified load holds one chunk and the digests instead of the copy"
    );
    assert_eq!(through_chunks.context_bytes, through_copy.context_bytes);
}

/// CVL-3: a stored file changed after its verification is refused when the
/// load reaches the changed chunk, and the refusal is logged with it.
#[test]
fn a_file_changed_after_verification_is_refused_and_logged() {
    let test_store = test_store();
    let bundle = test_store
        .store
        .verified_bundle_chunked(test_store.digest)
        .unwrap();
    let stored = bundle.entry_path().to_path_buf();
    let size = bundle.entry_chunks().unwrap().size();
    // A byte in the last chunk, which holds tensor data the load must read.
    let changed_at = size - 100;
    std::fs::set_permissions(&stored, std::fs::Permissions::from_mode(0o600)).unwrap();
    let writer = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&stored)
        .unwrap();
    let mut byte = [0u8; 1];
    writer.read_exact_at(&mut byte, changed_at).unwrap();
    writer.write_all_at(&[byte[0] ^ 0xff], changed_at).unwrap();

    let refused = get_model(
        &test_store.access.product,
        bundle,
        CPU,
        test_thread_count(),
        &test_budget(),
    );

    let last_chunk = (size - 1) / anet_trust::VERIFIED_CHUNK_BYTES;
    match refused {
        Err(LoadModelError::ChangedAfterVerification { failure, .. }) => {
            assert_eq!(failure.chunk_index(), last_chunk);
        }
        other => panic!("expected the integrity refusal, got {other:?}"),
    }
    let log: String = std::fs::read_dir(&test_store.log_directory)
        .unwrap()
        .map(|entry| std::fs::read_to_string(entry.unwrap().path()).unwrap_or_default())
        .collect();
    let refusal = log
        .lines()
        .find(|line| line.contains("model_load_refused"))
        .expect("the refusal is in the security log");
    assert!(refusal.contains(&last_chunk.to_string()), "{refusal}");
}
