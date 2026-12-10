//! `POST /v1/bundles` (specs/0086, PSM-1 to PSM-4): signed bundles that are
//! not vision bundles imported over the service. Needs `TEST_MODEL`, like
//! every suite on a signed site.

mod common;

use anet_test_support::SignedModelSite as Site;
use anet_trust::sign::{BundleSpec, sign_bundle_directory};
use anet_trust::{BundleKind, ModelRole, SignerKeyPair, TrustAnchor};
use common::{Connection, Running, config, events_named, site_directory};
use std::path::{Path, PathBuf};

const SENSOR_ROLE: &str = "sensor-pattern";
const DETECTOR_ROLE: &str = "object-detection";

/// Writes `files` into a new directory and signs it as a base bundle.
fn signed_bundle(
    site: &Site,
    name: &str,
    role: &str,
    files: &[(&str, &[u8])],
    signer: &SignerKeyPair,
) -> PathBuf {
    let directory = site_directory(site, name);
    for (file_name, bytes) in files {
        std::fs::write(directory.join(file_name), bytes).unwrap();
    }
    sign_bundle_directory(
        &directory,
        &BundleSpec {
            role: ModelRole::new(role.to_string()).unwrap(),
            kind: BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry: files[0].0.to_string(),
        },
        signer,
    )
    .unwrap();
    directory
}

/// The body the route reads: the envelope, then each listed file in order.
fn import_body(directory: &Path) -> (Vec<u8>, usize) {
    let envelope = std::fs::read(directory.join(anet_trust::ENVELOPE_FILE_NAME)).unwrap();
    let manifest = anet_trust::envelope::unverified_manifest(&envelope).unwrap();
    let mut body = envelope.clone();
    for file in &manifest.files {
        body.extend_from_slice(&std::fs::read(directory.join(&file.name)).unwrap());
    }
    (body, envelope.len())
}

async fn send(
    connection: &mut Connection,
    body: Vec<u8>,
    envelope_bytes: usize,
) -> (u16, serde_json::Value) {
    let (status, _, value) = connection
        .bytes(
            "POST",
            "/v1/bundles",
            &[
                ("content-type", "application/octet-stream".to_string()),
                ("x-anet-envelope-bytes", envelope_bytes.to_string()),
            ],
            body,
        )
        .await;
    (status, value)
}

fn message(value: &serde_json::Value) -> &str {
    value["error"]["message"].as_str().unwrap_or_default()
}

fn staging_is_empty(site: &Site) -> bool {
    let imports = site.store_root.join("imports");
    !imports.exists() || std::fs::read_dir(&imports).unwrap().next().is_none()
}

#[tokio::test(flavor = "multi_thread")]
async fn signed_bundles_are_imported_over_the_service_and_refusals_recorded() {
    let site = Site::prepare(|_| {});
    // A second vendor trusted for the sensor role only, so a bundle it
    // signs for another role is refused by the store's anchors.
    let limited_keys = SignerKeyPair::generate().unwrap();
    let mut serve_config = config(&site, 512 << 20);
    serve_config.vendor_anchors.push(
        TrustAnchor::new(
            "limited",
            limited_keys.public_keys().unwrap(),
            [BundleKind::Base],
            anet_trust::RolePatterns::exactly([ModelRole::new(SENSOR_ROLE.to_string()).unwrap()])
                .unwrap(),
        )
        .unwrap(),
    );
    let running = Running::start(serve_config).await;

    let sensor = signed_bundle(
        &site,
        "sensor",
        SENSOR_ROLE,
        &[("model.xml", b"<net/>"), ("model.bin", &[1, 2, 3, 4])],
        &site.vendor_keys,
    );

    // PSM-2: an Operator may not import; nothing is read or stored.
    let mut operator = running.connect().await;
    operator.login("operator").await;
    let (body, envelope_bytes) = import_body(&sensor);
    let (status, value) = send(&mut operator, body, envelope_bytes).await;
    assert_eq!(status, 403, "{value}");

    // PSM-1: the Engineer imports it; a second send is already imported.
    let mut engineer = running.connect().await;
    engineer.login("engineer").await;
    let (body, envelope_bytes) = import_body(&sensor);
    let (status, value) = send(&mut engineer, body.clone(), envelope_bytes).await;
    assert_eq!(status, 200, "{value}");
    assert_eq!(value["role"], SENSOR_ROLE);
    assert_eq!(value["version"], 1);
    assert_eq!(value["signer"], "vendor");
    assert_eq!(value["already_imported"], false);
    let digest = value["digest"].as_str().unwrap().to_string();
    let (status, value) = send(&mut engineer, body, envelope_bytes).await;
    assert_eq!(status, 200, "{value}");
    assert_eq!(value["already_imported"], true);
    assert_eq!(value["digest"], digest.as_str());
    let imported_events = events_named(&site, &running.log, "bundle_imported");
    assert!(
        imported_events
            .iter()
            .any(|event| event.to_string().contains(&digest)),
        "the import is recorded"
    );

    // PSM-3: an unknown signer is refused from the envelope alone.
    let stranger = SignerKeyPair::generate().unwrap();
    let unknown = signed_bundle(
        &site,
        "unknown",
        SENSOR_ROLE,
        &[("model.xml", b"<net/>")],
        &stranger,
    );
    let (body, envelope_bytes) = import_body(&unknown);
    let envelope_only = body[..envelope_bytes].to_vec();
    let (status, value) = send(&mut engineer, envelope_only, envelope_bytes).await;
    assert_eq!(status, 400, "{value}");

    // PSM-3: a role outside the signer's anchor is refused by the store.
    let outside = signed_bundle(
        &site,
        "outside",
        DETECTOR_ROLE,
        &[("model.onnx", &[0x3A, 0x00])],
        &limited_keys,
    );
    let (body, envelope_bytes) = import_body(&outside);
    let (status, value) = send(&mut engineer, body, envelope_bytes).await;
    assert_ne!(status, 200, "{value}");

    // PSM-3: a short body, a long body and an ONNX file naming data
    // outside itself are refused.
    let detector = signed_bundle(
        &site,
        "detector",
        DETECTOR_ROLE,
        &[("model.onnx", &[0x3A, 0x00, 0x3A, 0x00])],
        &site.vendor_keys,
    );
    let (body, envelope_bytes) = import_body(&detector);
    let (status, value) = send(
        &mut engineer,
        body[..body.len() - 1].to_vec(),
        envelope_bytes,
    )
    .await;
    assert_eq!(status, 400, "{value}");
    assert!(message(&value).contains("ended"), "{value}");
    let mut long = body.clone();
    long.extend_from_slice(b"more");
    let (status, value) = send(&mut engineer, long, envelope_bytes).await;
    assert_eq!(status, 400, "{value}");
    assert!(message(&value).contains("longer"), "{value}");
    let external = signed_bundle(
        &site,
        "external",
        DETECTOR_ROLE,
        &[("model.onnx", &[0x3A, 0x04, 0x2A, 0x02, 0x70, 0x01])],
        &site.vendor_keys,
    );
    let (body, envelope_bytes) = import_body(&external);
    let (status, value) = send(&mut engineer, body, envelope_bytes).await;
    assert_eq!(status, 400, "{value}");
    assert!(message(&value).contains("model.onnx"), "{value}");
    assert!(message(&value).contains("outside the file"), "{value}");

    // PSM-4: a vision bundle goes through the vision route.
    let vision = signed_bundle(
        &site,
        "vision",
        "vision-7982161-x86",
        &[("config.json", b"{}")],
        &site.vendor_keys,
    );
    let (body, envelope_bytes) = import_body(&vision);
    let (status, value) = send(&mut engineer, body, envelope_bytes).await;
    assert_eq!(status, 400, "{value}");
    assert!(message(&value).contains("anet vision import"), "{value}");

    // PSM-3: the files together over the site's import bound.
    let mut admin = running.connect().await;
    admin.login("configure-admin").await;
    let (status, mut settings) = admin.request("GET", "/v1/settings", None).await;
    assert_eq!(status, 200, "{settings}");
    settings["serve"]["model_max_import_bytes"] = serde_json::json!(16);
    let (status, value) = admin
        .request("PUT", "/v1/settings", Some(settings.clone()))
        .await;
    assert_eq!(status, 200, "{value}");
    let (body, envelope_bytes) = import_body(&detector);
    let (status, value) = send(&mut engineer, body, envelope_bytes).await;
    assert_eq!(status, 413, "{value}");

    // The detector was never stored: once the bound is lifted it imports as
    // new. The refusals before the store carry what is known of the bundle,
    // and nothing is left staged.
    settings["serve"]["model_max_import_bytes"] = serde_json::json!(256 << 20);
    let (status, value) = admin.request("PUT", "/v1/settings", Some(settings)).await;
    assert_eq!(status, 200, "{value}");
    let (body, envelope_bytes) = import_body(&detector);
    let (status, value) = send(&mut engineer, body, envelope_bytes).await;
    assert_eq!(status, 200, "{value}");
    assert_eq!(value["already_imported"], false);
    let refusals = events_named(&site, &running.log, "bundle_import_refused");
    assert!(refusals.len() >= 6, "{refusals:?}");
    assert!(
        refusals
            .iter()
            .filter(|event| event.to_string().contains(DETECTOR_ROLE))
            .count()
            >= 3,
        "{refusals:?}"
    );
    assert!(staging_is_empty(&site), "the staging directory is emptied");
    running.stop().await;
}

/// `DELETE /v1/bundles/{digest}` (specs/0144, LCF-4): the import's permit
/// removes a stored bundle, a loaded one is refused, and both are recorded.
#[tokio::test(flavor = "multi_thread")]
async fn a_stored_bundle_is_removed_over_the_service_unless_it_is_loaded() {
    let site = Site::prepare(|_| {});
    let running = Running::start(config(&site, 2 << 30)).await;
    let sensor = signed_bundle(
        &site,
        "sensor",
        SENSOR_ROLE,
        &[("model.xml", b"<net/>"), ("model.bin", &[1, 2, 3, 4])],
        &site.vendor_keys,
    );
    let mut engineer = running.connect().await;
    engineer.login("engineer").await;
    let (body, envelope_bytes) = import_body(&sensor);
    let (status, value) = send(&mut engineer, body, envelope_bytes).await;
    assert_eq!(status, 200, "{value}");
    let digest = value["digest"].as_str().unwrap().to_string();
    let path = format!("/v1/bundles/{digest}");

    let mut operator = running.connect().await;
    operator.login("operator").await;
    let (status, value) = operator.request("DELETE", &path, None).await;
    assert_eq!(status, 403, "{value}");

    let (status, value) = engineer
        .request("DELETE", "/v1/bundles/not-a-digest", None)
        .await;
    assert_eq!(status, 400, "{value}");

    let (status, value) = engineer.request("DELETE", &path, None).await;
    assert_eq!(status, 200, "{value}");
    assert_eq!(value["removed"], true);
    let (status, value) = engineer.request("DELETE", &path, None).await;
    assert_eq!(status, 404, "{value}");
    assert_eq!(value["error"]["type"], "bundle_not_found", "{value}");
    let removals = events_named(&site, &running.log, "bundle_removed");
    assert!(
        removals
            .iter()
            .any(|event| event.to_string().contains(&digest)),
        "{removals:?}"
    );

    let (status, value) = engineer
        .request(
            "POST",
            "/v1/models/load",
            Some(serde_json::json!({ "model": anet_test_support::SIGNED_MODEL_NAME })),
        )
        .await;
    assert_eq!(status, 200, "{value}");
    let loaded_path = format!("/v1/bundles/{}", site.digest);
    let (status, value) = engineer.request("DELETE", &loaded_path, None).await;
    assert_eq!(status, 409, "{value}");
    assert_eq!(value["error"]["type"], "bundle_loaded", "{value}");
    assert!(
        events_named(&site, &running.log, "bundle_removal_refused")
            .iter()
            .any(|event| event.to_string().contains(&site.digest.to_string()))
    );
    running.stop().await;
}
