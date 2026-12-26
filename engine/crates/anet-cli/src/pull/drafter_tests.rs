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

/// What is wanted where the catalog names [`drafter`] for x86-64 CPUs only.
fn wanted_with(arguments: &[&str], status: &Value) -> Option<PinnedFile> {
    let arguments: Vec<String> = arguments.iter().map(|text| text.to_string()).collect();
    let options = Options::parse(&arguments).unwrap();
    wanted_of(&options, status, |machine| {
        Ok((machine == MachineKind::X86_64Cpu).then(drafter))
    })
    .unwrap()
}

/// DRM-19 to DRM-21 and DRM-46: what the release's catalog names for a kind
/// of machine is wanted there, and nowhere else.
#[test]
fn the_catalogs_drafter_is_wanted_unless_the_person_or_the_site_wants_none() {
    let on = |machine: &str| json!({ "load": { "machine": machine } });
    let status = on("x86-64-cpu");
    assert_eq!(wanted_with(&["qwen3:4b"], &status), Some(drafter()));
    assert_eq!(wanted_with(&["qwen3:4b", "--no-drafter"], &status), None);
    assert_eq!(wanted_with(&["qwen3:4b"], &on("cuda")), None);
    assert_eq!(wanted_with(&["qwen3:4b"], &on("a-later-kind")), None);
    let mut workers = status;
    workers["runs_models_in_workers"] = json!(true);
    assert_eq!(wanted_with(&["qwen3:4b"], &workers), None);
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

/// DRM-24: the site's limit and the store's disk are asked before anything
/// is fetched, and the disk keeps some room for everything else.
#[test]
fn a_drafter_the_service_would_not_take_is_left_out_with_the_reason() {
    let needs = StoreNeeds {
        import_bytes: 3 << 30,
        disk_bytes: 6 << 30,
    };
    let status = |free: Option<u64>, limit: u64| json!({ "store_free_bytes": free, "model_max_import_bytes": limit });
    let enough = (6 << 30) + KEPT_FREE_BYTES;
    assert_eq!(needs.check(&status(Some(enough), 3 << 30), 0), Ok(()));
    let refused = |status: &Value, still_to_come| needs.check(status, still_to_come).unwrap_err();
    assert_eq!(
        refused(&status(Some(enough), 3 << 30), 1),
        "the store's disk needs 7169 MiB for it and has 7168 MiB free"
    );
    assert_eq!(
        refused(&status(Some(u64::MAX), (3 << 30) - 1), 0),
        "with it the model has 3072 MiB, and the site takes 3071 MiB (model_max_import_bytes)"
    );
    assert!(refused(&status(None, u64::MAX), 0).contains("could not measure"));
}

/// Where the drafter is published decides nothing about the model; a fault
/// of this machine does.
#[test]
fn a_drafter_that_cannot_be_had_does_not_fail_the_pull() {
    let gone = PullError::Status {
        url: "https://hub.example/d".to_string(),
        status: 404,
    };
    let changed = PullError::Digest {
        expected: "a".to_string(),
        actual: "b".to_string(),
    };
    for error in [gone, changed] {
        assert!(is_about_the_source(&error), "{error}");
    }
    let here = PullError::Io {
        path: PathBuf::from("d.partial"),
        source: std::io::Error::other("the disk failed"),
    };
    assert!(!is_about_the_source(&here));
}

/// DRM-60: only what may pass is worth another try, with what arrived kept.
#[test]
fn a_drafter_that_is_gone_for_good_is_not_tried_again() {
    let status = |status| PullError::Status {
        url: "https://hub.example/d".to_string(),
        status,
    };
    for passing in [status(503), PullError::UnderWay("d".to_string())] {
        assert!(passing.may_pass(), "{passing}");
    }
    assert!(!status(404).may_pass());
}

/// DRM-60: the model the store holds stays as it is where the service would
/// not add the drafter to it.
#[test]
fn a_refused_drafter_does_not_fail_the_pull_of_a_held_model() {
    let refusal = |status, code: &str| {
        CliError::Client(AnetError::Refused {
            status,
            code: Some(code.to_string()),
            message: "no".to_string(),
        })
    };
    for about_it in [
        refusal(400, "model_import_refused"),
        refusal(409, "not_the_served_version"),
    ] {
        assert!(is_about_the_drafter(&about_it), "{about_it}");
    }
    for other in [
        refusal(401, "unbound_peer"),
        refusal(409, "import_under_way"),
    ] {
        assert!(!is_about_the_drafter(&other), "{other}");
    }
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
