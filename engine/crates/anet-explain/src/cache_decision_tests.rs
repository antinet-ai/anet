use super::*;
use crate::measure::WeightsPlace;
use crate::memory::{
    context_memory, plan_serving_context, ContextLayout, CpuWeights, ModelShape, WeightFiles,
    WindowCells,
};
use crate::llm::FlashAttention;
use crate::small_models;

const ON_THE_PROCESSOR: WeightsPlace = WeightsPlace::Cpu { repack: true };

const CONTEXT: u32 = 16_384;
const PROJECTOR_BYTES: u64 = 30 << 20;

fn cpu_load(header: &anet_gguf::GgufHeader, projector: Option<u64>) -> CpuLoad {
    let shape = ModelShape::of(header, ON_THE_PROCESSOR).unwrap();
    CpuLoad {
        has_experts: anet_gguf::experts::expert_layout(header).unwrap().is_some(),
        weights: CpuWeights::of(&shape.model_memory(), WeightFiles::InPlace),
        projector_tensor_bytes: projector,
        shape,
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
            // The hybrid's cache is so small that the tables which rotate its
            // cells and the longer graphs take more than eight bits save.
            if load.kind().attention == crate::memory::precision::AttentionKind::Hybrid {
                assert_eq!(
                    decided(full - 1),
                    CacheChoice::full(PrecisionReason::FitsInNeither),
                    "{case}"
                );
                continue;
            }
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

/// KVC-8 (b): a load the card has no room for does not fit, and neither
/// does one the budget has no room for.
#[test]
fn a_load_the_card_or_the_budget_refuses_does_not_fit() {
    let shape = ModelShape::of(&small_models::headers().dense, ON_THE_PROCESSOR).unwrap();
    let asked = |budget_bytes| request(CachePrecisionSetting::Automatic, budget_bytes);
    let context =
        plan_serving_context(&shape, asked(0).serving_context(CachePrecision::Full)).unwrap();
    let planned = LoadReservation::of(1 << 20, 1 << 20, &context);
    let needed = asked(0).peak(planned);
    assert!(fits_on_gpu(Ok(planned), &asked(needed)).unwrap());
    assert!(!fits_on_gpu(Ok(planned), &asked(needed - 1)).unwrap());
    let refused = MemoryError::InsufficientGpuMemory {
        required_gb: 2.0,
        available_gb: 1.0,
    };
    assert!(!fits_on_gpu(Err(refused.into()), &asked(u64::MAX)).unwrap());
    assert!(fits_on_gpu(Err(MemoryError::NoGpuDevice.into()), &asked(u64::MAX)).is_err());
}

/// The layout the decision is made for is the one the context is made with.
#[test]
fn the_decision_plans_the_window_layers_for_their_window() {
    let shape = ModelShape::of(&small_models::headers().window, ON_THE_PROCESSOR).unwrap();
    let request = request(CachePrecisionSetting::Automatic, u64::MAX);
    let planned =
        plan_serving_context(&shape, request.serving_context(CachePrecision::EightBit)).unwrap();
    let layout = ContextLayout::chat(CONTEXT, NonZeroU32::MIN, FlashAttention::On)
        .with_precision(CachePrecision::EightBit)
        .with_drafts(request.draft_tokens, 0);
    assert_eq!(layout.window_cells, WindowCells::WindowOnly);
    assert_eq!(
        planned.memory,
        context_memory(&shape, &layout).unwrap()
    );
}
