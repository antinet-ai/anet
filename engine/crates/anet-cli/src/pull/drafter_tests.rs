use super::*;
use crate::pull::tests::{file, fit};
use anet_serve::fit::LoadSettings;
use serde_json::json;

const DRAFTER: &str = "b";

fn drafter() -> PinnedFile {
    PinnedFile {
        sha256: DRAFTER.repeat(64),
        ..file(400 << 20)
    }
}

fn listed(sha256: Option<String>, precision: &str) -> Value {
    json!({
        "id": "m",
        "drafter": {
            "sha256": sha256,
            "room": {
                "sequences": 4,
                "takes_drafts_back": true,
                "snapshot_token_bytes": 0,
                "cache_precision": precision,
                "free_bytes": 1 << 30,
            },
        },
    })
}

fn verdict(model: &Value, wanted: Option<PinnedFile>, status: &Value) -> HeldModel {
    judge_held(model, wanted, status, &fit(8 << 30)).unwrap()
}

/// DRM-22: only a model without the drafter this pull brings gets it.
#[test]
fn a_held_model_gets_the_drafter_it_lacks_and_keeps_the_one_it_has() {
    let site = json!({});
    let lacks = listed(None, "full");
    match verdict(&lacks, Some(drafter()), &site) {
        HeldModel::Lacks(wanted, room) => {
            assert_eq!(wanted, drafter());
            assert_eq!(room.free_bytes, 1 << 30);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(verdict(&lacks, None, &site), HeldModel::UpToDate);

    let has_it = listed(Some(DRAFTER.repeat(64)), "full");
    assert_eq!(
        verdict(&has_it, Some(drafter()), &site),
        HeldModel::UpToDate
    );
    assert_eq!(verdict(&has_it, None, &site), HeldModel::KeepsItsDrafter);
    let has_another = listed(Some("c".repeat(64)), "full");
    assert_eq!(
        verdict(&has_another, Some(drafter()), &site),
        HeldModel::KeepsItsDrafter
    );
}

/// DRM-46: a site that would load no drafter is asked for nothing and told
/// nothing about one.
#[test]
fn a_held_model_is_up_to_date_where_no_drafter_is_loaded() {
    for sha256 in [None, Some("c".repeat(64))] {
        let model = listed(sha256.clone(), "full");
        let workers = json!({ "runs_models_in_workers": true });
        assert_eq!(
            verdict(&model, Some(drafter()), &workers),
            HeldModel::UpToDate
        );
        let eight_bit = listed(sha256, "eight_bit");
        assert_eq!(
            verdict(&eight_bit, Some(drafter()), &json!({})),
            HeldModel::UpToDate
        );
        let mut drafts_nothing = fit(8 << 30);
        drafts_nothing.load.draft_tokens = 0;
        assert_eq!(
            judge_held(&model, Some(drafter()), &json!({}), &drafts_nothing).unwrap(),
            HeldModel::UpToDate
        );
    }
}

fn wanted_with(arguments: &[&str], status: &Value) -> Option<PinnedFile> {
    let arguments: Vec<String> = arguments.iter().map(|text| text.to_string()).collect();
    let options = Options::parse(&arguments).unwrap();
    let reference = ModelReference::parse("qwen3:4b").unwrap();
    wanted(&options, &reference, status).unwrap()
}

/// DRM-19 to DRM-21 and DRM-46: what the release's catalog names for a kind
/// of machine is wanted there, and nowhere else.
#[test]
fn the_catalogs_drafter_is_wanted_unless_the_person_or_the_site_wants_none() {
    let reference = ModelReference::parse("qwen3:4b").unwrap();
    for machine in [MachineKind::X86_64Cpu, MachineKind::Cuda] {
        let named = anet_pull::drafter_for(&reference, machine).unwrap();
        let status = json!({ "load": { "machine": machine } });
        assert_eq!(wanted_with(&["qwen3:4b"], &status), named);
        assert_eq!(wanted_with(&["qwen3:4b", "--no-drafter"], &status), None);
        let workers = json!({ "load": { "machine": machine }, "runs_models_in_workers": true });
        assert_eq!(wanted_with(&["qwen3:4b"], &workers), None);
    }
}

#[test]
fn a_service_from_before_drafters_is_sent_none() {
    for status in [json!({}), json!({ "load": { "context_tokens": 4096 } })] {
        assert_eq!(wanted_with(&["qwen3:4b"], &status), None);
    }
    let settings: LoadSettings = {
        let mut stated = serde_json::to_value(fit(1).load).unwrap();
        for added in ["machine", "prefix_store_follows_the_model"] {
            stated.as_object_mut().unwrap().remove(added);
        }
        serde_json::from_value(stated).unwrap()
    };
    assert_eq!(settings.machine, None);
}

/// DRM-24: a person reads how much is needed and how much there is.
#[test]
fn what_is_left_out_is_told_with_both_sizes() {
    let no_room = DrafterLeftOut::NoRoom {
        needed_bytes: (1000 << 20) + 1,
        free_bytes: (800 << 20) + 1,
    };
    assert_eq!(
        in_mebibytes(&no_room),
        "it needs 1001 MiB of memory, and the model leaves 800 MiB of the engine's"
    );
    assert_eq!(
        no_disk("the store's disk", 6 << 30, 3 << 30),
        "the store's disk needs 6144 MiB for it and has 3072 MiB free"
    );
}
