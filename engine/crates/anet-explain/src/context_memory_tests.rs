//! The memory estimate of a context against what the runtime allocated for
//! it (specs/0022, MEM-7; specs/0173, KVC-1 to KVC-3).

use std::num::NonZeroU32;
use std::sync::Arc;

use anet_gguf::TensorType;

use crate::context_facts::CellFacts;
use crate::errors::InitWorkerError;
use crate::llm::{ComputeDevice, FlashAttention, Model};
use crate::memory::precision::tensor_type;
use crate::memory::{
    context_memory, gpu_card, CachePrecision, ContextLayout, ContextUse, ModelShape, ServingContext,
};
use crate::shared_steps::SharedStepContext;
use crate::small_models::{
    all_loaded_on, models_with_windows_of_their_own, window_and_expert_model,
    window_and_recurrent_model, window_model, SMALL_WINDOW,
};

fn sequences(count: u32) -> NonZeroU32 {
    NonZeroU32::new(count).expect("at least one sequence")
}

/// `MATRIX_ROW_PADDING` of the runtime's CUDA backend, in values.
const CUDA_ROW_VALUES: u64 = 512;
/// What the CUDA backend rounds the size of every tensor up to, in bytes.
const CUDA_TENSOR_ALIGNMENT: u64 = 128;

/// What the CUDA backend allocates for a cache tensor beyond its cells:
/// room to read the last row of a quantized tensor as if it were a multiple
/// of [`CUDA_ROW_VALUES`] long (`anet_backend_cuda_buffer_type_get_alloc_size`).
/// The cells themselves come in blocks of 256 rows and are aligned already.
fn cuda_padding(cell_type: TensorType, row_values: u64) -> u64 {
    if cell_type == TensorType::F16 {
        return 0;
    }
    let missing_values = row_values.next_multiple_of(CUDA_ROW_VALUES) - row_values;
    cell_type
        .row_size(missing_values)
        .expect("whole blocks are missing")
        .next_multiple_of(CUDA_TENSOR_ALIGNMENT)
}

fn cuda_cache_padding(shape: &ModelShape, precision: CachePrecision) -> u64 {
    let cell_type = tensor_type(precision);
    (0..shape.n_layer)
        .filter(|layer| shape.kv_layer(*layer))
        .map(|layer| {
            let heads = u64::from(shape.n_head_kv[layer as usize]);
            [shape.head_k(layer), shape.head_v(layer)]
                .map(|head| cuda_padding(cell_type, u64::from(head) * heads))
                .iter()
                .sum::<u64>()
        })
        .sum()
}

#[test]
fn the_cuda_padding_fills_the_last_row_of_a_quantized_tensor() {
    for (row_values, padding) in [(64, 512), (128, 512), (256, 384), (512, 0), (1_536, 0)] {
        assert_eq!(cuda_padding(TensorType::Q8_0, row_values), padding);
        assert_eq!(cuda_padding(TensorType::F16, row_values), 0);
    }
}

/// Compares the estimate with the runtime's figures for each model, at a
/// short and a long context, with one sequence and with four.
fn assert_estimates_hold(models: &[Arc<Model>], is_on_cuda: bool) {
    for model in models {
        for tokens in [2_048, model.max_ctx().min(32_768)] {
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
                let facts = SharedStepContext::with_layout(model, &layout, 0, flash_attention)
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
                let padding = if is_on_cuda {
                    cuda_cache_padding(model.shape(), precision)
                } else {
                    0
                };
                assert_eq!(estimate.cache() + padding, facts.cache_bytes, "{case}");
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
fn a_context_on_the_cpu_takes_what_was_estimated() {
    assert_estimates_hold(
        &[
            window_model(),
            window_and_recurrent_model(),
            window_and_expert_model(),
            crate::test_utils::load_test_model(),
        ],
        false,
    );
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
            let facts = SharedStepContext::with_layout(model, &layout, 0, flash_attention)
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
fn a_context_on_a_gpu_takes_what_was_estimated() {
    if std::env::var_os("ANET_TEST_GPU").is_none() {
        return;
    }
    let device = ComputeDevice::Gpu {
        serving: ServingContext {
            tokens: 2_048,
            context_use: ContextUse::Chat {
                sequences: sequences(1),
                precision: CachePrecision::Full,
            },
        },
    };
    let mut models = all_loaded_on(device);
    models.push(crate::test_utils::load_model_on(
        device,
        std::path::Path::new(&crate::test_utils::test_model_path()),
        "the test model",
    ));
    let backend = gpu_card().expect("the GPU is found").backend;
    assert_estimates_hold(&models, backend == "CUDA");
}

fn without_flash_attention(model: &Model) -> Result<SharedStepContext<'_>, InitWorkerError> {
    let planned = ContextLayout::chat(
        CONTEXT_WITHOUT_FLASH_ATTENTION,
        sequences(1),
        FlashAttention::On,
    );
    SharedStepContext::with_layout(model, &planned, 0, FlashAttention::Off)
}

const CONTEXT_WITHOUT_FLASH_ATTENTION: u32 = 8_192;

/// KVC-2: a context that turns out to run without flash attention takes the
/// room for its attention scores before its first step, or is refused.
#[test]
fn a_context_without_flash_attention_reserves_its_scores_or_is_refused() {
    let model = all_loaded_on(ComputeDevice::Cpu { repack: true }).swap_remove(1);
    let budget = model.budget();
    let before = budget.reserved_bytes();
    let context = without_flash_attention(&model).expect("the scores fit");
    assert!(!context.facts().flash_attention);
    let layout = ContextLayout::chat(
        CONTEXT_WITHOUT_FLASH_ATTENTION,
        sequences(1),
        FlashAttention::Off,
    );
    let with_scores = context_memory(model.shape(), &layout).unwrap();
    assert!(with_scores.compute >= context.facts().compute_bytes);
    let taken = budget.reserved_bytes() - before;
    assert!(taken >= with_scores.reservation(), "{taken}");
    drop(context);
    assert_eq!(budget.reserved_bytes(), before);

    let planned = model
        .context_memory(CONTEXT_WITHOUT_FLASH_ATTENTION)
        .unwrap()
        .reservation();
    let filler = budget
        .reserve(
            budget.memory_bytes() - before - planned,
            "all but the planned context",
        )
        .expect("the filler fits");
    let refusal = without_flash_attention(&model)
        .err()
        .expect("the scores have no room");
    assert!(
        matches!(refusal, InitWorkerError::FlashAttentionOff(_)),
        "{refusal}"
    );
    assert!(refusal.to_string().contains("flash attention"));
    drop(filler);
    assert_eq!(budget.reserved_bytes(), before);
}
