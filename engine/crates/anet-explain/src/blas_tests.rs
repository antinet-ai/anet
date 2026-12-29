//! specs/0155: large matrix multiplies through Accelerate on macOS, held to
//! the engine's threads, counted in the memory estimate and recorded.

use super::FlashAttention;
use super::{cpu_blas_registered, cpu_matrix_library, get_model, ComputeDevice};
use crate::embed::EmbeddingHandle;
use crate::measure::{measure, ContextPair, MeasuredModel, Question, WeightsPlace};
use crate::memory::{runtime_ubatch, ContextLayout};
use crate::rank::RankRequest;
use crate::test_utils::{signed_store_of, signed_test_store, test_budget, test_thread_count};
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::Arc;

fn rerank_model_path() -> PathBuf {
    PathBuf::from(
        std::env::var_os("ANET_TEST_RERANK_MODEL")
            .expect("Set ANET_TEST_RERANK_MODEL to an F16 reranker's GGUF file"),
    )
}

/// ACC-1 and ACC-7: on macOS 15 and later the runtime registers its BLAS
/// device, and a load records that its multiplies ran through Accelerate.
#[test]
fn the_blas_device_is_registered_and_its_use_recorded() {
    assert!(cpu_blas_registered(), "no BLAS device on this macOS");
    assert_eq!(cpu_matrix_library(), "accelerate on the calling thread");
    let test_store = signed_test_store();
    let bundle = test_store
        .store
        .verified_bundle(test_store.digest)
        .expect("the test model verifies");
    drop(
        get_model(
            &test_store.access.product,
            bundle,
            ComputeDevice::Cpu { repack: true },
            test_thread_count(),
            &test_budget(),
        )
        .expect("the test model loads"),
    );
    let log: String = std::fs::read_dir(&test_store.log_directory)
        .expect("the security log is readable")
        .map(|entry| {
            std::fs::read_to_string(entry.expect("a log entry is readable").path())
                .expect("a log file is readable")
        })
        .collect();
    let loaded = log
        .lines()
        .find(|line| line.contains("model_loaded"))
        .expect("the load is in the security log");
    assert!(
        loaded.contains("\"matrix_library\":\"accelerate on the calling thread\""),
        "{loaded}"
    );
}

/// ACC-3 and specs/0191, MSR-4: an F16 model is measured with the buffer
/// Accelerate's back end turns its largest weight to F32 in, and a
/// quantized model with less than that.
#[test]
fn the_measurement_holds_the_blas_work_buffer() {
    assert!(cpu_blas_registered());
    let work_of = |path: &std::path::Path| {
        let header = anet_gguf::read(path).expect("the header reads");
        let layout = ContextLayout::chat(2_048, NonZeroU32::MIN, FlashAttention::On);
        assert_eq!(layout.micro_batch, runtime_ubatch(2_048));
        let measured = measure(&Question {
            model: MeasuredModel {
                files: header.files.clone(),
                place: WeightsPlace::Cpu { repack: true },
            },
            drafter: None,
            contexts: vec![ContextPair::alone(layout)],
            threads: 2,
        })
        .expect("the model is measured");
        (header, measured.contexts[0].target.work)
    };
    let (header, work) = work_of(&rerank_model_path());
    let largest_layer_weight = header
        .tensors
        .iter()
        .filter(|tensor| {
            tensor.anet_type == anet_gguf::TensorType::F16
                && tensor.name.starts_with("blk.")
                && tensor.rank() == 2
        })
        .map(|tensor| tensor.ne(0) * tensor.ne(1) * 4)
        .max()
        .expect("the reranker has F16 weights");
    assert!(
        work >= largest_layer_weight,
        "{work} {largest_layer_weight}"
    );
    let (_, work) = work_of(std::path::Path::new(&crate::test_utils::test_model_path()));
    assert!(work < largest_layer_weight, "{work}");
}

/// ACC-2: with one engine thread, scoring keeps the process to about one
/// core. It reads the whole process's CPU time, so other tests running
/// beside it would count too.
#[test]
#[ignore = "reads the process's CPU time: run alone with -- --ignored --test-threads 1"]
fn accelerate_stays_within_the_engines_threads() {
    let test_store = signed_store_of(&rerank_model_path());
    let bundle = test_store
        .store
        .verified_bundle(test_store.digest)
        .expect("the reranker verifies");
    let model = get_model(
        &test_store.access.product,
        bundle,
        ComputeDevice::Cpu { repack: true },
        NonZeroU32::MIN,
        &test_budget(),
    )
    .expect("the reranker loads on one thread");
    let handle =
        EmbeddingHandle::start_reranker(Arc::new(model), 2048).expect("the reranker starts");
    let documents = (0..24)
        .map(|index| {
            format!(
                "Line {index} of the plant's maintenance log: the pump was checked, its seals \
                 replaced and the pressure held steady through the night shift."
            )
        })
        .collect::<Vec<_>>();
    let request = || RankRequest {
        query: "When were the pump seals replaced?".to_string(),
        documents: documents.clone(),
        max_tokens_per_doc: None,
        truncate: false,
    };
    handle
        .rank(request())
        .expect("the warm-up pairs are scored");
    let cpu_seconds = || {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        assert_eq!(
            unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) },
            0
        );
        let usage = unsafe { usage.assume_init() };
        let seconds = |time: libc::timeval| time.tv_sec as f64 + time.tv_usec as f64 / 1e6;
        seconds(usage.ru_utime) + seconds(usage.ru_stime)
    };
    let cpu_before = cpu_seconds();
    let started = std::time::Instant::now();
    for _ in 0..3 {
        handle.rank(request()).expect("the pairs are scored");
    }
    let wall = started.elapsed().as_secs_f64();
    let cores = (cpu_seconds() - cpu_before) / wall;
    eprintln!("scoring with one engine thread used {cores:.2} cores");
    assert!(
        cores < 1.5,
        "scoring with one engine thread used {cores:.2} cores"
    );
}
