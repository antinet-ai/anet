//! What was measured for a context against what the runtime allocated for
//! it (specs/0191, MSR-3 and MSR-6; specs/0173, KVC-1 to KVC-3).

use std::num::NonZeroU32;
use std::sync::Arc;

use crate::context_facts::CellFacts;
use crate::errors::InitWorkerError;
use crate::llm::{ComputeDevice, FlashAttention, Model};
use crate::memory::{
    check_as_measured, context_memory, CachePrecision, ContextLayout, ContextUse, ServingContext,
};
use crate::shared_steps::SharedStepContext;
use crate::small_models::{
    all_loaded_on, models_with_windows_of_their_own, window_and_expert_model,
    window_and_recurrent_model, window_model, SMALL_WINDOW,
};

fn sequences(count: u32) -> NonZeroU32 {
    NonZeroU32::new(count).expect("at least one sequence")
}

/// Compares what was measured with the runtime's figures for each model, at a
/// short context and at one of `longest` tokens, with one sequence and with
/// four.
fn assert_measurements_hold(models: &[Arc<Model>], longest: u32) {
    for model in models {
        for tokens in [2_048, model.max_ctx().min(longest)] {
            for (sequence_count, precision) in [
                (1, CachePrecision::Full),
                (4, CachePrecision::Full),
                (1, CachePrecision::EightBit),
                (4, CachePrecision::EightBit),
            ] {
                let flash_attention = FlashAttention::for_placement(model.placement);
                let layout =
                    ContextLayout::chat(tokens, sequences(sequence_count), flash_attention)
                        .with_precision(precision);
                let estimate = context_memory(model.shape(), &layout).unwrap();
                let facts = SharedStepContext::with_layout(model, &layout)
                    .expect("the context is made")
                    .facts();
                let case = format!(
                    "{} at {tokens} tokens with {sequence_count} sequences in {} precision: \
                     {estimate:?} {facts:?}",
                    model.shape().architecture,
                    precision.as_str()
                );
                println!("{case}");
                assert!(facts.flash_attention, "{case}");
                assert_eq!(estimate.cache(), facts.cache_bytes, "{case}");
                assert!(estimate.compute >= facts.compute_bytes, "{case}");
                assert_eq!(
                    facts.cells,
                    CellFacts::Alike {
                        keys: crate::memory::precision::cell_type(precision),
                        values: Some(crate::memory::precision::cell_type(precision)),
                        rotated: precision == CachePrecision::EightBit,
                    },
                    "{case}"
                );
            }
        }
    }
}

#[test]
fn a_context_on_the_cpu_takes_what_was_measured() {
    let models = [
        window_model(),
        window_and_recurrent_model(),
        window_and_expert_model(),
        crate::test_utils::load_test_model(),
    ];
    assert_measurements_hold(&models, 32_768);
}

/// Whether a layer has a window is the runtime's rule for each architecture,
/// not only what the header says (KVC-3 to KVC-5).
#[test]
fn the_window_is_the_one_the_runtime_uses() {
    let [unused, named] = models_with_windows_of_their_own();
    assert!(!unused.shape().has_window_layers());
    assert_eq!(unused.shape().window_tokens(), 0);
    assert_eq!(named.shape().window_tokens(), SMALL_WINDOW);
    for model in [&unused, &named] {
        for sequence_count in [1, 4] {
            let flash_attention = FlashAttention::for_placement(model.placement);
            let layout =
                ContextLayout::chat(model.max_ctx(), sequences(sequence_count), flash_attention);
            let estimate = context_memory(model.shape(), &layout).unwrap();
            let facts = SharedStepContext::with_layout(model, &layout)
                .expect("the context is made")
                .facts();
            let architecture = &model.shape().architecture;
            assert_eq!(
                facts.window_tokens,
                model.shape().window_tokens(),
                "{architecture}"
            );
            assert_eq!(estimate.cache(), facts.cache_bytes, "{architecture}");
        }
    }
}

/// Runs only where `ANET_TEST_GPU` is set, on a machine whose GPU the
/// runtime's backend can see.
#[test]
fn a_context_on_a_gpu_takes_what_was_measured() {
    if std::env::var_os("ANET_TEST_GPU").is_none() {
        return;
    }
    let device = ComputeDevice::Gpu {
        serving: ServingContext {
            tokens: 2_048,
            context_use: ContextUse::Chat {
                sequences: sequences(1),
                precision: CachePrecision::Full,
                draft_tokens: 0,
            },
        },
    };
    let mut models = all_loaded_on(device);
    models.push(crate::test_utils::load_model_on(
        device,
        std::path::Path::new(&crate::test_utils::test_model_path()),
        "the test model",
    ));
    // Fits a card of 4 GB.
    assert_measurements_hold(&models, 8_192);
}

/// KVC-2: a context without flash attention is measured, and reserved for,
/// with the scores it stores.
#[test]
fn a_context_without_flash_attention_is_measured_with_its_scores() {
    let model = all_loaded_on(ComputeDevice::Cpu { repack: true }).swap_remove(1);
    let before = model.budget().reserved_bytes();
    let layout = |flash_attention| ContextLayout::chat(8_192, sequences(1), flash_attention);
    let without = layout(FlashAttention::Off);
    let measured = context_memory(model.shape(), &without).unwrap();
    let with_it = context_memory(model.shape(), &layout(FlashAttention::On)).unwrap();
    assert!(measured.compute > with_it.compute);
    let context = SharedStepContext::with_layout(&model, &without).expect("the scores fit");
    assert!(!context.facts().flash_attention);
    assert_eq!(measured.compute, context.facts().compute_bytes);
    let taken = model.budget().reserved_bytes() - before;
    assert_eq!(taken, measured.reservation());
    drop(context);
    assert_eq!(model.budget().reserved_bytes(), before);
}

/// specs/0191, MSR-6: a context that takes more than was measured for it is
/// refused with both figures.
#[test]
fn a_context_larger_than_measured_is_refused_with_both_figures() {
    let model = window_model();
    let layout = |tokens| ContextLayout::chat(tokens, sequences(1), FlashAttention::On);
    let measured = |tokens| context_memory(model.shape(), &layout(tokens)).unwrap();
    let mut context = model
        .language_model
        .new_context(
            &crate::llm::LM_BACKEND,
            layout(4_096).parameters(model.n_threads, false),
        )
        .expect("the context is made");
    check_as_measured(&mut context, &layout(4_096), &measured(4_096)).expect("as measured");
    let refusal = check_as_measured(&mut context, &layout(4_096), &measured(2_048))
        .expect_err("it takes more than half of it");
    let InitWorkerError::NotAsMeasured {
        measured_bytes,
        found_bytes,
    } = &refusal
    else {
        panic!("{refusal}");
    };
    assert!(found_bytes > measured_bytes);
    let text = refusal.to_string();
    for figure in [measured_bytes, found_bytes] {
        assert!(text.contains(&figure.to_string()), "{text}");
    }
}
