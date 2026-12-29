//! Real loads of a mixture-of-experts model (specs/0126). They need the
//! model named by `ANET_TEST_EXPERT_MODEL`; the split load also needs a GPU
//! (`ANET_TEST_GPU`).

use super::*;
use crate::test_utils::{greedy_answer, signed_store_of, single_request_engine_settings};
use std::collections::BTreeSet;
use std::sync::Mutex;
use tracing_subscriber::layer::SubscriberExt;

/// The runtime's messages, as the tracing bridge of the bindings emits them.
#[derive(Clone, Default)]
struct RuntimeMessages(Arc<Mutex<Vec<String>>>);

struct MessageText(Option<String>);

impl tracing::field::Visit for MessageText {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.0 = Some(format!("{value:?}"));
        }
    }
}

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for RuntimeMessages {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        let mut text = MessageText(None);
        event.record(&mut text);
        if let Some(message) = text.0 {
            self.0.lock().expect("the message list").push(message);
        }
    }
}

/// The tensors the runtime reports moving with an override, from its line
/// `tensor <name> (<size> MiB <type>) buffer type overridden to <type>`.
fn overridden_tensors(messages: &[String]) -> BTreeSet<String> {
    messages
        .iter()
        .filter(|message| message.contains("buffer type overridden"))
        .filter_map(|message| {
            let after = message.split("tensor ").nth(1)?;
            Some(after.split_whitespace().next()?.to_string())
        })
        .collect()
}

fn expert_model_path() -> Option<std::path::PathBuf> {
    std::env::var_os("ANET_TEST_EXPERT_MODEL").map(std::path::PathBuf::from)
}

/// MOE-8, MOE-12, MOE-13 and MOE-14 on a real GPU: a plan that keeps the
/// experts of the first half of the layers on the host is loaded through
/// the production path; the runtime's own pattern engine must move exactly
/// the tensors `expert_tensor_layer` gives those layers, and the model must
/// answer.
#[test]
fn a_split_load_moves_exactly_the_planned_experts_and_answers() {
    let _one_at_a_time = crate::test_utils::EXPERT_MODEL_TESTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(path) = expert_model_path() else {
        return;
    };
    if std::env::var_os("ANET_TEST_GPU").is_none() {
        return;
    }
    crate::send_runtime_logs_to_tracing();
    let header = anet_gguf::read(&path).expect("the expert model's header");
    let layers_with_experts = header
        .tensors
        .iter()
        .filter_map(|tensor| anet_gguf::experts::expert_tensor_layer(&tensor.name))
        .max()
        .expect("the model has experts")
        + 1;
    let host_expert_layers = layers_with_experts / 2;
    let on_host = |name: &str| {
        anet_gguf::experts::expert_tensor_layer(name)
            .is_some_and(|layer| layer < host_expert_layers)
    };
    let expected: BTreeSet<String> = header
        .tensors
        .iter()
        .filter(|tensor| on_host(&tensor.name))
        .map(|tensor| tensor.name.clone())
        .collect();
    assert!(!expected.is_empty());

    let test_store = signed_store_of(&path);
    let bundle = test_store
        .store
        .verified_bundle(test_store.digest)
        .expect("the bundle verifies");
    let mut plan = plan_model(&bundle, test_gpu_device()).expect("a plan");
    let PlannedDevice::Gpu { device_index, .. } = plan.device else {
        panic!("a GPU plan");
    };
    let host_bytes: u64 = header
        .tensors
        .iter()
        .filter(|tensor| on_host(&tensor.name) || tensor.name == "token_embd.weight")
        .map(|tensor| tensor.bytes)
        .sum();
    let forced = memory::placement::GpuPlacement {
        host_expert_layers,
        card_bytes: plan.shape.model_memory().weights - host_bytes,
        host_bytes,
    };
    plan.device = PlannedDevice::Gpu {
        device_index,
        placement: forced,
    };
    plan.use_mmap = false;

    let messages = RuntimeMessages::default();
    let subscriber = tracing_subscriber::registry().with(messages.clone());
    let budget =
        EngineBudget::new(16 << 30, crate::test_utils::test_thread_count()).expect("a budget");
    let model = tracing::subscriber::with_default(subscriber, || {
        load_planned(
            Box::new(bundle),
            plan,
            validated_thread_count(crate::test_utils::test_thread_count()).expect("threads"),
            &budget,
        )
    })
    .expect("the split load");

    let moved = overridden_tensors(&messages.0.lock().expect("the message list"));
    assert_eq!(
        moved, expected,
        "the runtime moved other tensors than planned"
    );
    let facts = model.loaded_facts();
    assert_eq!(facts.gpu_placement, Some(forced));
    assert!(facts.files_released, "a split load reads the file");

    let engine = crate::engine_loop::ModelEngine::start(
        Arc::new(model),
        single_request_engine_settings(512),
    )
    .expect("an engine");
    let answer = greedy_answer(
        &engine,
        "What is 2 + 2? Answer with the number only.",
        std::num::NonZeroU32::new(16),
    );
    println!("split answer: {answer:?}; moved {} tensors", moved.len());
    assert!(answer.contains('4'), "{answer:?}");
}

/// The `RssShmem` line of `/proc/self/status`, in bytes: memory the process
/// maps from shared files, which a mapped sealed copy is.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn shared_memory_bytes() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").expect("the process status");
    let kibibytes: u64 = status
        .lines()
        .find_map(|line| line.strip_prefix("RssShmem:"))
        .and_then(|value| value.split_whitespace().next()?.parse().ok())
        .expect("an RssShmem line");
    kibibytes << 10
}

/// MOE-17 and MOE-19 on Linux: a CPU load of a sealed copy with repacked
/// weights reads the copy, maps none of it once loaded, and keeps only the
/// held figure of the budget. Runs on the expert model when one is set and
/// on the test model otherwise; the rule is the same for both.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn a_sealed_cpu_load_reads_the_copy_and_lets_it_go() {
    use std::os::unix::fs::MetadataExt;
    let _one_at_a_time = crate::test_utils::EXPERT_MODEL_TESTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = expert_model_path()
        .unwrap_or_else(|| std::path::PathBuf::from(crate::test_utils::test_model_path()));
    let test_store = signed_store_of(&path);
    let bundle = test_store
        .store
        .verified_bundle(test_store.digest)
        .expect("the bundle verifies");
    assert!(bundle.is_sealed_in_memory());
    // Tests running beside this one hold sealed copies of their own.
    let copy_inode = std::fs::metadata(bundle.entry_path())
        .expect("the copy's inode")
        .ino()
        .to_string();
    let file_bytes = std::fs::metadata(&path).expect("the model's size").len();
    let mut plan = plan_model(&bundle, ComputeDevice::Cpu { repack: true }).expect("a plan");
    let weights = plan.shape.model_memory();
    if !weights.reads_the_files() {
        // This build has no repack kernel for the model's types, so the
        // rule maps the copy, the only hold of the weights (MOE-17). The
        // read path is then shown with a read plan forced on the same
        // production load code: what a build that repacks would choose.
        assert!(
            plan.use_mmap,
            "a sealed copy with nothing repacked is mapped"
        );
        assert_eq!(plan.reserved_bytes, plan.held_bytes);
        println!("this build repacks none of the model's weights; forcing the read plan");
        plan.use_mmap = false;
        plan.held_bytes = weights.kept_reservation();
        plan.reserved_bytes = file_bytes + plan.held_bytes;
    }
    assert!(
        !plan.use_mmap,
        "a sealed copy with repacked weights is read"
    );
    assert_eq!(plan.held_bytes, weights.kept_reservation());
    let largest_tensor = if weights.reads_the_files() {
        weights.largest_tensor
    } else {
        0
    };
    assert_eq!(
        plan.reserved_bytes,
        file_bytes + plan.held_bytes + largest_tensor
    );
    let held_bytes = plan.held_bytes;

    let budget =
        EngineBudget::new(16 << 30, crate::test_utils::test_thread_count()).expect("a budget");
    let shared_before = shared_memory_bytes();
    let model = load_planned(
        Box::new(bundle),
        plan,
        validated_thread_count(crate::test_utils::test_thread_count()).expect("threads"),
        &budget,
    )
    .expect("the load");

    assert_eq!(budget.reserved_bytes(), held_bytes);
    assert!(model.loaded_facts().files_released);
    let maps = std::fs::read_to_string("/proc/self/maps").expect("the process maps");
    assert!(
        !maps.lines().any(|line| {
            line.contains("anet-bundle-file")
                && line.split_whitespace().any(|field| field == copy_inode)
        }),
        "a sealed copy is still mapped:\n{maps}"
    );
    let shared_growth = shared_memory_bytes().saturating_sub(shared_before);
    println!(
        "file {file_bytes} bytes, held {held_bytes}, shared memory growth {shared_growth}, private {}",
        anet_host::private_memory_bytes().expect("private memory")
    );
    assert!(
        shared_growth < file_bytes / 10,
        "{shared_growth} bytes of shared memory remain after a {file_bytes}-byte load"
    );
    drop(model);
    assert_eq!(budget.reserved_bytes(), 0);
}
