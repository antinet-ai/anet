use anet_trust::CachePrecisionSetting;

use super::*;
use crate::small_models;

const DENSE: ModelKind = ModelKind {
    attention: AttentionKind::Dense,
    has_experts: false,
};
const DENSE_IS_MEASURED: &[MeasuredKind] = &[MeasuredKind {
    kind: DENSE,
    record_sha256: "a test record",
}];

fn choose(
    measured: &[MeasuredKind],
    setting: CachePrecisionSetting,
    need_for_full: Option<PrecisionReason>,
    fitting: &[CachePrecision],
) -> CacheChoice {
    choose_among(measured, setting, DENSE, need_for_full, |precision| {
        Ok::<bool, std::convert::Infallible>(fitting.contains(&precision))
    })
    .expect("nothing fails")
}

#[test]
fn full_and_eight_bit_follow_the_setting_whatever_fits() {
    for fitting in [&[][..], &[CachePrecision::EightBit]] {
        assert_eq!(
            choose(
                DENSE_IS_MEASURED,
                CachePrecisionSetting::Full,
                None,
                fitting
            ),
            CacheChoice::FULL
        );
        assert_eq!(
            choose(&[], CachePrecisionSetting::EightBit, None, fitting),
            CacheChoice::eight_bit(PrecisionReason::Setting)
        );
        assert_eq!(
            choose(
                &[],
                CachePrecisionSetting::EightBit,
                Some(PrecisionReason::HeadSize),
                fitting
            ),
            CacheChoice::full(PrecisionReason::HeadSize)
        );
    }
}

#[test]
fn automatic_gives_up_precision_only_where_nothing_else_fits() {
    let automatic = |measured, need, fitting: &[CachePrecision]| {
        choose(measured, CachePrecisionSetting::Automatic, need, fitting)
    };
    let both = [CachePrecision::Full, CachePrecision::EightBit];
    let eight_bit = [CachePrecision::EightBit];
    assert_eq!(
        automatic(DENSE_IS_MEASURED, None, &both),
        CacheChoice::full(PrecisionReason::FitsInFull)
    );
    assert_eq!(
        automatic(DENSE_IS_MEASURED, None, &eight_bit),
        CacheChoice::eight_bit(PrecisionReason::NeededToFit)
    );
    assert_eq!(
        automatic(DENSE_IS_MEASURED, None, &[]),
        CacheChoice::full(PrecisionReason::FitsInNeither)
    );
    assert_eq!(
        automatic(&[], None, &eight_bit),
        CacheChoice::full(PrecisionReason::KindNotMeasured)
    );
    assert_eq!(
        automatic(
            DENSE_IS_MEASURED,
            Some(PrecisionReason::Drafter),
            &eight_bit
        ),
        CacheChoice::full(PrecisionReason::Drafter)
    );
}

#[test]
fn a_model_is_of_the_kind_its_layers_make_it() {
    let headers = small_models::headers();
    for (header, has_experts, attention) in [
        (&headers.dense, false, AttentionKind::Dense),
        (&headers.window, false, AttentionKind::SlidingWindow),
        (&headers.hybrid, false, AttentionKind::Hybrid),
        (&headers.experts, true, AttentionKind::SlidingWindow),
    ] {
        let shape = ModelShape::from_header(header).unwrap();
        assert_eq!(
            ModelKind::of(&shape, has_experts),
            ModelKind {
                attention,
                has_experts,
            }
        );
    }
}

#[test]
fn each_exclusion_keeps_the_model_in_full_precision() {
    let headers = small_models::headers();
    let sound = ModelShape::from_header(&headers.window).unwrap();
    let need = |shape: &ModelShape| need_for_full_precision(shape, false, Some(CPU_BACKEND));
    for header in [
        &headers.dense,
        &headers.window,
        &headers.hybrid,
        &headers.experts,
    ] {
        assert_eq!(need(&ModelShape::from_header(header).unwrap()), None);
    }
    let changed = |change: fn(&mut ModelShape)| {
        let mut shape = sound.clone();
        change(&mut shape);
        need(&shape)
    };
    assert_eq!(
        changed(|shape| shape.head_k_full = 80),
        Some(PrecisionReason::HeadSize)
    );
    assert_eq!(
        changed(|shape| shape.head_v_swa = 96),
        Some(PrecisionReason::HeadSize)
    );
    assert_eq!(
        changed(|shape| shape.head_k_swa = 128),
        None,
        "window layers have a cache of their own, with heads of one size"
    );
    assert_eq!(
        changed(|shape| shape.mla = true),
        Some(PrecisionReason::LatentAttention)
    );
    assert_eq!(
        changed(|shape| shape.architecture = "unknown".to_string()),
        Some(PrecisionReason::Architecture)
    );
    assert_eq!(
        changed(|shape| shape.has_memory = false),
        Some(PrecisionReason::NoAttentionCells)
    );
    assert_eq!(
        need_for_full_precision(&sound, true, Some(CPU_BACKEND)),
        Some(PrecisionReason::Drafter)
    );
    assert_eq!(
        need_for_full_precision(&sound, false, Some("Vulkan")),
        Some(PrecisionReason::Backend)
    );
    assert_eq!(
        need_for_full_precision(&sound, false, Some(CUDA_BACKEND)),
        None
    );
    assert_eq!(need_for_full_precision(&sound, false, None), None);
}
