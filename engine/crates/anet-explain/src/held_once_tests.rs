//! Weights held once by a CPU load that repacks (specs/0163), on every
//! platform. Needs `TEST_MODEL`.

use super::{load_planned, plan_model, validated_thread_count, ComputeDevice, Model};
use crate::memory;
use crate::test_utils::{
    greedy_answer, signed_test_store, single_request_engine_settings, test_thread_count, TestStore,
};
use crate::EngineBudget;
use std::sync::Arc;

fn load(test_store: &TestStore, keep_the_file_mapped: bool, budget: &Arc<EngineBudget>) -> Model {
    let bundle = test_store
        .store
        .verified_bundle(test_store.digest)
        .expect("the test model verifies");
    let mut plan = plan_model(&bundle, ComputeDevice::Cpu { repack: true }).expect("a plan");
    assert!(
        plan.model_memory.repack > 0,
        "the test needs a model whose weights this build repacks"
    );
    assert!(!plan.use_mmap, "a load that repacks reads the file");
    plan.use_mmap = keep_the_file_mapped;
    load_planned(
        Box::new(bundle),
        plan,
        validated_thread_count(test_thread_count()).expect("threads"),
        budget,
    )
    .expect("the load")
}

fn answer_of(model: Model) -> String {
    let engine = crate::engine_loop::ModelEngine::start(
        Arc::new(model),
        single_request_engine_settings(512),
    )
    .expect("an engine");
    greedy_answer(
        &engine,
        "Name three metals and one use of each.",
        std::num::NonZeroU32::new(48),
    )
}

/// WHO-1, WHO-2 and WHO-5: the file is let go, each weight is charged
/// once, and the answer is the one the mapped file gives.
#[test]
fn a_repacked_model_is_charged_once_and_answers_the_same() {
    let test_store = signed_test_store();
    let budget = EngineBudget::new(16 << 30, test_thread_count()).expect("a budget");
    let model = load(&test_store, false, &budget);
    assert!(model.loaded_facts().files_released);
    assert_eq!(
        budget.reserved_bytes(),
        memory::with_margin(model.model_memory().held_once())
    );
    let read = answer_of(model);
    let mapped = answer_of(load(&test_store, true, &budget));
    assert!(!read.trim().is_empty());
    assert_eq!(read, mapped);
}
