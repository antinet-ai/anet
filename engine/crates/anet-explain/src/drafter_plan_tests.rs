use super::*;
use crate::drafter_fit::drafter_kind;
use crate::memory::{CacheChoice, ContextUse};
use crate::small_models::{block_drafter_header, headers};
use crate::test_utils::single_request_engine_settings;

const ON_THE_PROCESSOR: WeightsPlace = WeightsPlace::Cpu { repack: true };

fn shape_of(header: &GgufHeader) -> ModelShape {
    ModelShape::of(header, ON_THE_PROCESSOR).expect("a shape")
}

fn plan(target: &GgufHeader, drafter: &GgufHeader) -> DrafterPlan {
    DrafterPlan {
        kind: drafter_kind(target, drafter).expect("the pair fits"),
        weights: DrafterWeights {
            loading_bytes: 1_500,
            held_bytes: 1_000,
            card_bytes: 0,
        },
        device: DrafterDevice::Cpu { repack: false },
    }
}

fn setting(target: &ModelShape, change: impl FnOnce(&mut EngineSettings)) -> DrafterSetting {
    let mut settings = single_request_engine_settings(1_024);
    settings.max_draft_tokens = 4;
    change(&mut settings);
    DrafterSetting::of(target, &settings, Placement::Cpu)
}

/// DRM-27 and DRM-39: neither the pair nor the free memory matters.
#[test]
fn a_site_without_drafts_or_with_eight_bit_cells_loads_no_drafter() {
    let target = headers().dense;
    let shape = shape_of(&target);
    let plan = plan(&target, &headers().dense);
    let reason =
        |change: fn(&mut EngineSettings)| plan.check_room(&setting(&shape, change), u64::MAX, 0);
    assert_eq!(
        reason(|settings| settings.max_draft_tokens = 0),
        Err(DrafterLeftOut::DraftingIsOff)
    );
    assert_eq!(
        reason(|settings| settings.cache =
            CacheChoice::eight_bit(crate::memory::PrecisionReason::Setting)),
        Err(DrafterLeftOut::EightBitCells)
    );
    assert_eq!(reason(|_| {}), Ok(()));
}

/// DRM-4: a drafter would hold its memory and never be asked.
#[test]
fn a_model_that_cannot_take_drafts_back_gets_no_drafter() {
    let target = headers().dense;
    let shape = shape_of(&target);
    let plan = plan(&target, &headers().dense);
    let outcome = |shape: &ModelShape| plan.check_room(&setting(shape, |_| {}), u64::MAX, 0);
    assert_eq!(outcome(&shape), Ok(()));
    let mut shape = shape_of(&headers().hybrid);
    assert!(shape.takes_drafts_back());
    shape.facts.architecture = "one that was not checked".to_string();
    assert_eq!(
        outcome(&shape),
        Err(DrafterLeftOut::DraftsCannotBeTakenBack)
    );
}

/// DRM-23 and DRM-24: the target's own bytes come first, and one byte too
/// few leaves the drafter out with both sizes.
#[test]
fn a_drafter_gets_what_the_target_leaves() {
    let target = headers().dense;
    let shape = shape_of(&target);
    for drafter in [headers().dense, block_drafter_header()] {
        let plan = plan(&target, &drafter);
        let setting = setting(&shape, |_| {});
        let needed_bytes = plan.needed_bytes(&setting).expect("it is wanted");
        let context = setting
            .context_beside_the_target(&plan.kind)
            .expect("a context");
        let further = setting
            .further_target_bytes(&plan.kind)
            .expect("the target's context");
        assert_eq!(needed_bytes, 1_000 + context.reservation() + further);

        const FOR_THE_TARGET: u64 = 5_000;
        let free_bytes = FOR_THE_TARGET + needed_bytes;
        assert_eq!(
            plan.check_room(&setting, free_bytes, FOR_THE_TARGET),
            Ok(())
        );
        assert_eq!(
            plan.check_room(&setting, free_bytes - 1, FOR_THE_TARGET),
            Err(DrafterLeftOut::NoRoom {
                needed_bytes,
                free_bytes: needed_bytes - 1,
            })
        );
    }
}

/// A model that takes back a whole block keeps more snapshots than the site
/// asks for, and they count as the drafter's.
#[test]
fn the_snapshots_kept_for_a_block_are_the_drafter_s_bytes() {
    let target = headers().hybrid;
    let shape = shape_of(&target);
    let plan = plan(&target, &block_drafter_header());
    let block_size = plan.kind.block_size().expect("a block");
    let further = |longest_draft| {
        let setting = setting(&shape, |settings| settings.max_draft_tokens = longest_draft);
        let states = |block_size| {
            memory::context_memory(&shape, &setting.target_layout(block_size))
                .expect("the target's context")
                .recurrent
        };
        states(plan.kind.block_size()) - states(None)
    };
    assert_eq!(further(block_size), 0);
    let for_one_token = further(block_size - 1);
    assert!(for_one_token > 0);
    assert_eq!(further(block_size - 2), 2 * for_one_token);
}

/// specs/0191, MSR-7: a block drafter has the target hand over whole layers
/// for every token of a step, which no rule counted before.
#[test]
fn a_block_drafter_is_charged_for_the_layers_it_reads() {
    let target = headers().dense;
    let shape = shape_of(&target);
    let kind = drafter_kind(&target, &block_drafter_header()).expect("the pair fits");
    let setting = setting(&shape, |_| {});
    let beside = setting
        .context_beside_the_target(&kind)
        .expect("the pair is measured");
    let one_layer = u64::from(shape.n_embd) * u64::from(setting.target_layout.tokens) * 4;
    assert!(beside.output >= one_layer, "{beside:?}");
}

/// DRM-24: a drafter is judged before it is fetched as the load judges it
/// afterwards.
#[test]
fn a_drafter_to_be_fetched_needs_what_its_load_needs() {
    let target = headers().dense;
    let shape = shape_of(&target);
    let setting = setting(&shape, |_| {});
    for header in [headers().dense, block_drafter_header()] {
        const FILE_BYTES: u64 = 90_000;
        let reading = WeightFiles::SealedCopies { bytes: FILE_BYTES };
        let kind = drafter_kind(&target, &header).expect("the pair fits");
        let weights = measured_weights(&shape, &kind).expect("the weights are measured");
        let weights = DrafterWeights::of(weights, &header, FILE_BYTES, reading, None);
        let needed_bytes = needed_bytes(&kind, &weights, &setting).expect("it is wanted");
        let judged_with = |free_bytes, longest_draft| {
            let place = DrafterPlace {
                target: &shape,
                serving: ServingContext {
                    tokens: setting.target_layout.tokens,
                    context_use: ContextUse::Chat {
                        sequences: NonZeroU32::MIN,
                        precision: CachePrecision::Full,
                        draft_tokens: longest_draft,
                    },
                },
                longest_draft,
                shares_host_memory: None,
                free_bytes,
            };
            place.check(&header, FILE_BYTES, reading)
        };
        assert_eq!(judged_with(needed_bytes, setting.longest_draft), Ok(()));
        assert_eq!(
            judged_with(needed_bytes - 1, setting.longest_draft),
            Err(DrafterLeftOut::NoRoom {
                needed_bytes,
                free_bytes: needed_bytes - 1,
            })
        );
        assert_eq!(judged_with(u64::MAX, 0), Err(DrafterLeftOut::DraftingIsOff));
    }
}
