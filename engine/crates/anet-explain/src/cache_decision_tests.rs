use super::*;
use crate::memory::{model_memory, CpuWeights, ModelShape, RepackCpu, WeightFiles, WindowCells};
use crate::small_models;

const CONTEXT: u32 = 16_384;
const PROJECTOR_BYTES: u64 = 30 << 20;

fn cpu_load(header: &anet_gguf::GgufHeader, projector: Option<u64>) -> CpuLoad {
    let estimate = model_memory(header, &RepackCpu::of_build(), true).unwrap();
    CpuLoad {
        shape: ModelShape::from_header(header).unwrap(),
        has_experts: anet_gguf::experts::expert_layout(header).unwrap().is_some(),
        has_drafter: false,
        weights: CpuWeights::of(&estimate, WeightFiles::InPlace),
        projector_tensor_bytes: projector,
    }
}

fn request(setting: CachePrecisionSetting, budget_bytes: u64) -> CacheRequest {
    CacheRequest {
        setting,
        context_tokens: CONTEXT,
        sequences: NonZeroU32::MIN,
        draft_tokens: 8,
        site_prefix_store_bytes: 1 << 20,
        budget_bytes,
    }
}

fn peak(load: &CpuLoad, precision: CachePrecision) -> u64 {
    let request = request(CachePrecisionSetting::Automatic, 0);
    request.peak(
        load.reservation(request.serving_context(precision))
            .unwrap(),
    )
}

/// KVC-6 and KVC-8: precision is given up at the byte where the load stops
/// fitting the budget, and not where it fits in neither.
#[test]
fn a_cpu_load_changes_precision_at_the_edge_of_the_budget() {
    let headers = small_models::headers();
    for header in [
        &headers.dense,
        &headers.window,
        &headers.hybrid,
        &headers.experts,
    ] {
        for projector in [None, Some(PROJECTOR_BYTES)] {
            let load = cpu_load(header, projector);
            let measured = [MeasuredKind {
                kind: load.kind(),
                record_sha256: "a test record",
            }];
            let decided = |budget| {
                let request = request(CachePrecisionSetting::Automatic, budget);
                decide_on_cpu_among(&measured, &load, &request).unwrap()
            };
            let full = peak(&load, CachePrecision::Full);
            let eight_bit = peak(&load, CachePrecision::EightBit);
            let case = format!("{} {projector:?}", load.shape.architecture);
            assert!(eight_bit < full, "{case}: {eight_bit} {full}");
            for (budget, expected) in [
                (full, CacheChoice::full(PrecisionReason::FitsInFull)),
                (
                    full - 1,
                    CacheChoice::eight_bit(PrecisionReason::NeededToFit),
                ),
                (
                    eight_bit,
                    CacheChoice::eight_bit(PrecisionReason::NeededToFit),
                ),
                (
                    eight_bit - 1,
                    CacheChoice::full(PrecisionReason::FitsInNeither),
                ),
            ] {
                assert_eq!(decided(budget), expected, "{case} with {budget}");
            }
            let shipped = request(CachePrecisionSetting::Automatic, full - 1);
            assert_eq!(
                decide_on_cpu(&load, &shipped).unwrap(),
                CacheChoice::full(PrecisionReason::KindNotMeasured),
                "{case}"
            );
        }
    }
}

/// KVC-8 (b): the cache has to fit what the card has free beside the
/// weights, and a placement the card has no room for counts as not fitting.
#[test]
fn a_card_one_byte_too_small_does_not_fit() {
    let shape = ModelShape::from_header(&small_models::headers().dense).unwrap();
    let request = request(CachePrecisionSetting::Automatic, u64::MAX);
    let cache = |precision| {
        memory::plan_serving_context(
            &shape,
            request.serving_context(precision),
            FlashAttention::ChosenByRuntime,
        )
        .unwrap()
        .memory
        .cache()
    };
    const WEIGHTS: u64 = 1 << 20;
    let fits = |card_free_bytes, precision| {
        let plan = llm::GpuPlan {
            shape: shape.clone(),
            model_bytes: WEIGHTS,
            kept_model_bytes: WEIGHTS,
            card_weight_bytes: WEIGHTS,
            card_free_bytes,
        };
        fits_on_gpu(Ok(plan), &request, precision).unwrap()
    };
    for precision in [CachePrecision::Full, CachePrecision::EightBit] {
        let needed = WEIGHTS + cache(precision);
        assert!(fits(needed, precision));
        assert!(!fits(needed - 1, precision));
    }
    assert!(fits(
        WEIGHTS + cache(CachePrecision::Full) - 1,
        CachePrecision::EightBit
    ));
}

/// The layout the decision is made for is the one the context is made with.
#[test]
fn the_decision_plans_the_window_layers_for_their_window() {
    let shape = ModelShape::from_header(&small_models::headers().window).unwrap();
    let request = request(CachePrecisionSetting::Automatic, u64::MAX);
    let planned = memory::plan_serving_context(
        &shape,
        request.serving_context(CachePrecision::EightBit),
        FlashAttention::On,
    )
    .unwrap();
    let layout = memory::ContextLayout::chat(CONTEXT, NonZeroU32::MIN, FlashAttention::On)
        .with_precision(CachePrecision::EightBit);
    assert_eq!(layout.window_cells, WindowCells::WindowOnly);
    assert_eq!(
        planned.memory,
        memory::context_memory(&shape, &layout).unwrap()
    );
}
