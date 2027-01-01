//! Who may manage the connections of an enterprise site, and what a caller is told of them
//! (specs/0170, CNX-1, CNX-13, CNX-14). Needs `TEST_MODEL`.

mod common;

use anet_serve::Service;
use anet_test_support::{SignedModelSite as Site, private_temp_dir};
use common::connected_site::no_helpers;
use common::{Running, config, events_named, records};
use serde_json::{Value, json};

const BUDGET: u64 = 16 << 30;
const NOTES: &str = "/v1/connections/notes";

async fn running(site: &Site) -> Running {
    let service = Service::open(config(site, BUDGET))
        .unwrap()
        .with_connections(no_helpers())
        .unwrap();
    Running::run(service, site.socket_path.clone()).await
}

#[tokio::test(flavor = "multi_thread")]
async fn an_administrator_connects_a_folder_for_those_named_and_others_may_not() {
    let site = Site::prepare(|_| {});
    let running = running(&site).await;
    let place = private_temp_dir();
    let folder = place.path().join("very-private-folder");
    std::fs::create_dir(&folder).unwrap();
    std::fs::write(folder.join("flat.txt"), "The deposit is 900.").unwrap();
    // A checkout whose rules name one file and one folder, and a rule file
    // below that is no file.
    std::fs::create_dir(folder.join(".git")).unwrap();
    std::fs::write(folder.join(".gitignore"), "*.tmp\nbuild/\n").unwrap();
    std::fs::write(folder.join("draft.tmp"), "passed over").unwrap();
    std::fs::create_dir_all(folder.join("build/deep")).unwrap();
    std::fs::write(folder.join("build/deep/out.txt"), "not entered").unwrap();
    std::fs::create_dir_all(folder.join("sub/.gitignore")).unwrap();
    let wanted = json!({ "path": folder });

    let mut stranger = running.connect().await;
    for name in ["operator", "engineer"] {
        stranger.login(name).await;
        for (method, path, body) in [
            ("GET", "/v1/connections", None),
            ("PUT", NOTES, Some(wanted.clone())),
            ("DELETE", NOTES, None),
        ] {
            let (status, answer) = stranger.request(method, path, body).await;
            assert_eq!(status, 403, "{name} {method}: {answer}");
        }
    }
    // The refusal is the same whether or not the path is there.
    let nowhere = json!({ "path": place.path().join("nowhere") });
    let (_, there) = stranger.request("PUT", NOTES, Some(wanted.clone())).await;
    let (_, not_there) = stranger.request("PUT", NOTES, Some(nowhere)).await;
    assert_eq!(there, not_there);

    let mut admin = running.connect().await;
    admin.login("configure-admin").await;
    let (status, made) = admin.request("PUT", NOTES, Some(wanted.clone())).await;
    assert_eq!(status, 200, "{made}");
    assert_eq!(made["users"], json!(["configure-admin"]));
    assert_eq!(
        made["files"],
        json!({
            "text": 1,
            "documents": 0,
            "documents_are_read": true,
            "other": 0,
            "all_counted": true,
            "ignored_files": 1,
            "ignored_folders": 1,
            "rule_files_not_applied": 1,
            "rules_above_not_read": false,
        })
    );
    let for_two = json!({ "path": folder, "users": ["operator", "vendor-product"] });
    let (status, changed) = admin.request("PUT", NOTES, Some(for_two)).await;
    assert_eq!(status, 200, "{changed}");
    let (_, unchanged) = admin.request("PUT", NOTES, Some(wanted.clone())).await;
    assert_eq!(unchanged["users"], json!(["operator", "vendor-product"]));

    for (body, status, kind) in [
        (json!({ "path": "notes" }), 400, "connection_unusable"),
        (
            json!({ "path": place.path().join("nowhere") }),
            400,
            "connection_unusable",
        ),
        (
            json!({ "path": folder, "users": ["nobody-here"] }),
            404,
            "unknown_account",
        ),
        (
            json!({ "path": place.path() }),
            409,
            "connection_name_taken",
        ),
        (json!({ "path": folder, "role": "admin" }), 400, "malformed"),
        (json!({ "path": folder, "users": "all" }), 400, "malformed"),
    ] {
        let (answered, refused) = admin.request("PUT", NOTES, Some(body.clone())).await;
        assert_eq!(
            (answered, &refused["error"]["type"]),
            (status, &json!(kind)),
            "{body}: {refused}"
        );
    }

    let (_, listed) = admin.request("GET", "/v1/connections", None).await;
    assert_eq!(listed["data"].as_array().unwrap().len(), 1, "{listed}");
    assert_eq!(listed["data"][0]["tools"][0]["name"], "search");
    assert_eq!(listed["data"][0].get("problem"), None::<&Value>);
    let (status, _) = admin.request("DELETE", NOTES, None).await;
    assert_eq!(status, 200);
    let (status, _) = admin.request("DELETE", NOTES, None).await;
    assert_eq!(status, 404);

    for (event, count) in [
        ("connection_added", 1),
        ("connection_changed", 1),
        ("connection_removed", 1),
    ] {
        assert_eq!(
            events_named(&site, &running.log, event).len(),
            count,
            "{event}"
        );
    }
    let log = json!(records(&site, &running.log)).to_string();
    for private in ["very-private-folder", "flat.txt", "deposit"] {
        assert!(!log.contains(private), "{private}");
    }
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_product_that_offers_no_connections_says_so() {
    let site = Site::prepare(|_| {});
    let running = Running::start(config(&site, BUDGET)).await;
    let mut admin = running.connect().await;
    admin.login("configure-admin").await;
    let (status, answer) = admin.request("GET", "/v1/connections", None).await;
    assert_eq!(status, 503, "{answer}");
    assert_eq!(answer["error"]["type"], "connections_not_configured");
    running.stop().await;
}
