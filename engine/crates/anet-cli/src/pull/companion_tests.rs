use super::*;
use anet_pull::PullError;
use serde_json::json;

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
        CliError::Client(AntinetError::Refused {
            status,
            code: Some(code.to_string()),
            message: "no".to_string(),
        })
    };
    for about_it in [
        refusal(400, "model_import_refused"),
        refusal(409, "not_the_served_version"),
    ] {
        assert!(is_about_the_companion(&about_it), "{about_it}");
    }
    for other in [
        refusal(401, "unbound_peer"),
        refusal(409, "import_under_way"),
    ] {
        assert!(!is_about_the_companion(&other), "{other}");
    }
}

/// WPM-17 and WPM-20: what a second file takes while it is brought. A
/// stored model is copied once and the new file arrives beside its copy.
#[test]
fn a_held_model_needs_less_room_than_a_new_one() {
    let new = StoreNeeds::of_new(4 << 30, 1 << 30);
    let held = StoreNeeds::of_held(4 << 30, 1 << 30);
    assert_eq!((new.import_bytes, new.disk_bytes), (5 << 30, 10 << 30));
    assert_eq!((held.import_bytes, held.disk_bytes), (5 << 30, 6 << 30));
}
