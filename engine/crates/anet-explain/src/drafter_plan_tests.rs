use super::*;
use crate::memory::CacheChoice;
use crate::small_models::{block_drafter_header, headers};
use crate::test_utils::single_request_engine_settings;

fn plan(target: &GgufHeader, drafter: &GgufHeader) -> DrafterPlan {
    DrafterPlan {
        kind: drafter_kind(target, drafter).expect("the pair fits"),
        weights: DrafterWeights {
            loading_bytes: 1_500,
            held_bytes: 1_000,
            tensor_bytes: 900,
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
    let shape = ModelShape::from_header(&target).expect("a shape");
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
    let mut shape = ModelShape::from_header(&target).expect("a shape");
    let plan = plan(&target, &headers().dense);
    let outcome = |shape: &ModelShape| plan.check_room(&setting(shape, |_| {}), u64::MAX, 0);
    assert_eq!(outcome(&shape), Ok(()));
    shape.recurrent_layers = vec![true; shape.recurrent_layers.len().max(1)];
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
    let shape = ModelShape::from_header(&target).expect("a shape");
    for drafter in [headers().dense, block_drafter_header()] {
        let plan = plan(&target, &drafter);
        let setting = setting(&shape, |_| {});
        let needed_bytes = plan.needed_bytes(&setting).expect("it is wanted");
        let layout = setting.layout(&plan.kind).expect("a layout");
        let context = memory::context_memory(plan.kind.shape(), &layout).expect("a context");
        assert_eq!(needed_bytes, 1_000 + context.reservation());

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
    let shape = ModelShape::from_header(&target).expect("a shape");
    let plan = plan(&target, &block_drafter_header());
    let block_size = plan.kind.block_size().expect("a block");
    let further = |longest_draft| {
        let setting = setting(&shape, |settings| settings.max_draft_tokens = longest_draft);
        further_snapshot_bytes(&plan.kind, &setting)
    };
    assert_eq!(further(block_size), 0);
    let for_one_token = further(block_size - 1);
    assert!(for_one_token > 0);
    assert_eq!(further(block_size - 2), 2 * for_one_token);
}

/// D-51: the head size of the file and not the width divided by the heads.
#[test]
fn a_block_drafter_s_cache_counts_the_head_size_of_its_file() {
    let mut drafter = block_drafter_header();
    let target = headers().dense;
    let shape = ModelShape::from_header(&target).expect("a shape");
    let cache = |drafter: &GgufHeader| {
        let plan = plan(&target, drafter);
        context_memory(&plan.kind, &setting(&shape, |_| {}))
            .expect("a context")
            .kv
    };
    let before = cache(&drafter);
    for key in [
        "dflash.attention.key_length",
        "dflash.attention.value_length",
    ] {
        let length = drafter.u32(key).unwrap().expect("a head size");
        drafter
            .metadata
            .insert(key.to_string(), anet_gguf::MetadataValue::U32(2 * length));
    }
    assert_eq!(cache(&drafter), 2 * before);
}

/// DRM-24: a drafter is judged before it is fetched as the load judges it
/// afterwards.
#[test]
fn a_drafter_to_be_fetched_needs_what_its_load_needs() {
    let target = headers().dense;
    let shape = ModelShape::from_header(&target).expect("a shape");
    let setting = setting(&shape, |_| {});
    let cpu = RepackCpu::of_build();
    for header in [headers().dense, block_drafter_header()] {
        const FILE_BYTES: u64 = 90_000;
        let reading = WeightFiles::SealedCopies { bytes: FILE_BYTES };
        let weights_on = WeightsOn::Cpu {
            cpu: &cpu,
            repack: true,
        };
        let kind = drafter_kind(&target, &header).expect("the pair fits");
        let weights = DrafterWeights::of(&kind, &header, FILE_BYTES, reading, weights_on)
            .expect("the weights are planned");
        let needed_bytes = needed_bytes(&kind, &weights, &setting).expect("it is wanted");
        let judged_with = |free_bytes, longest_draft| {
            let place = DrafterPlace {
                target: setting.target,
                context_tokens: setting.target_cells,
                longest_draft,
                weights_on,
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
