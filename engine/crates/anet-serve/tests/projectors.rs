//! What a pull hands to the service beside whole model files (specs/0178,
//! WPM-12, WPM-20 to WPM-23 and WPM-25): a projector with the model or for
//! one that is stored, and a file joined from raw pieces. Needs
//! `TEST_MODEL`.

mod common;

use anet_test_support::{PERSON_PASSWORD, SignedModelSite as Site};
use anet_trust::Sha256Digest;
use antinet::{
    AntinetError, Client, CompanionImport, ConnectOptions, ModelImport, ModelSource,
    ModelSourcePart, ModelSourcePiece,
};
use common::{Running, events_named};
use serde_json::Value;
use std::path::{Path, PathBuf};

const LARGE_BUDGET: u64 = 16 << 30;
const NAME: &str = "seeing-model";

fn site() -> Site {
    site_with_exact_limits(false)
}

/// With `exact_limits` a model that lacks room is refused, where it would
/// get a shorter context otherwise.
fn site_with_exact_limits(exact_limits: bool) -> Site {
    Site::prepare(|fixture| {
        let mut settings = fixture.control.settings();
        settings.serve.allow_pull = true;
        settings.serve.exact_limits = exact_limits;
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    })
}

/// Signed in on a connection of its own: a refused upload may end the one it
/// came on.
async fn engineer(site: &Site) -> Client {
    let options = ConnectOptions {
        socket: Some(site.socket_path.clone()),
        ..ConnectOptions::default()
    };
    let mut client = Client::connect(&options).await.unwrap();
    client.login("engineer", PERSON_PASSWORD).await.unwrap();
    client
}

fn digest_of(path: &Path) -> String {
    Sha256Digest::of_bytes(&std::fs::read(path).unwrap()).to_string()
}

fn pulled(sha256: &str, projector: Option<&str>) -> ModelSource {
    ModelSource {
        url: "https://hub.example/o/model/resolve/1/model.gguf".to_string(),
        sha256: sha256.to_string(),
        digest_source: "publisher".to_string(),
        licence: None,
        parts: Vec::new(),
        drafter: None,
        projector: projector.map(|sha256| ModelSourcePart {
            url: "https://hub.example/o/model/resolve/1/mmproj.gguf".to_string(),
            sha256: sha256.to_string(),
        }),
        pieces: Vec::new(),
    }
}

async fn import(
    site: &Site,
    projector: Option<&Path>,
    source: ModelSource,
) -> Result<Value, AntinetError> {
    engineer(site)
        .await
        .import_model(&ModelImport {
            model: site.model_path.clone(),
            parts: Vec::new(),
            name: NAME.to_string(),
            version: None,
            role: None,
            projector: projector.map(Path::to_path_buf),
            drafter: None,
            for_board: false,
            ports: None,
            source: Some(source),
        })
        .await
}

async fn add(
    site: &Site,
    bundle: &Value,
    projector: &Path,
    source: ModelSource,
) -> Result<Value, AntinetError> {
    engineer(site)
        .await
        .import_projector(&CompanionImport {
            bundle: bundle.as_str().unwrap().to_string(),
            file: projector.to_path_buf(),
            source,
        })
        .await
}

async fn listed(site: &Site) -> Option<Value> {
    let models = engineer(site).await.models().await.unwrap();
    models.into_iter().find(|model| model["id"] == NAME)
}

fn nothing_is_staged(site: &Site) -> bool {
    std::fs::read_dir(site.store_root.join("imports")).is_ok_and(|staged| staged.count() == 0)
}

struct Projectors {
    _folder: tempfile::TempDir,
    known: PathBuf,
    unknown: PathBuf,
    refused: PathBuf,
}

/// One that opens beside the site's model, one of a type the list does not
/// name, and one the runtime refuses although the list names its type.
fn projectors(site: &Site) -> Projectors {
    let folder = anet_test_support::private_temp_dir_in(&std::env::temp_dir());
    let known = folder.path().join("known.gguf");
    let unknown = folder.path().join("unknown.gguf");
    let refused = folder.path().join("refused.gguf");
    let opens = || common::small_projector(site);
    for (path, projector) in [
        (&known, opens()),
        (&unknown, opens().with_type("a-later-type")),
        (&refused, opens().without_tensor("mm.2.weight")),
    ] {
        std::fs::write(path, projector.whole_file()).unwrap();
    }
    Projectors {
        _folder: folder,
        known,
        unknown,
        refused,
    }
}

/// WPM-22 and WPM-23: a projector is stored where the source names exactly
/// it and this release can open it.
#[tokio::test(flavor = "multi_thread")]
async fn a_pulled_projector_is_the_named_one_and_one_that_opens() {
    let site = site();
    let running = Running::start(common::config(&site, LARGE_BUDGET)).await;
    let files = projectors(&site);
    let model = digest_of(&site.model_path);
    let known = digest_of(&files.known);
    let unknown = digest_of(&files.unknown);
    let refused_digest = digest_of(&files.refused);
    let cases = [
        (Some(&files.known), None, "does not name"),
        (None, Some(&known), "none was sent"),
        (Some(&files.known), Some(&unknown), "projector's SHA-256 is"),
        (Some(&files.unknown), Some(&unknown), "a-later-type"),
        // The list names its type, and the runtime refuses it all the same
        // (specs/0203, PRJ-6).
        (
            Some(&files.refused),
            Some(&refused_digest),
            "unable to find tensor mm.2.weight",
        ),
    ];
    for (sent, named, reason) in cases {
        let source = pulled(&model, named.map(String::as_str));
        let refused = import(&site, sent.map(PathBuf::as_path), source)
            .await
            .unwrap_err()
            .to_string();
        assert!(refused.contains(reason), "{refused}");
    }
    assert!(listed(&site).await.is_none());
    assert!(nothing_is_staged(&site));

    // A copy from another engine's store may leave its projector unnamed.
    let copy = ModelSource {
        url: "local:/models/m".to_string(),
        digest_source: "local-copy".to_string(),
        ..pulled(&model, None)
    };
    import(&site, Some(&files.known), copy).await.unwrap();
    import(&site, Some(&files.known), pulled(&model, Some(&known)))
        .await
        .unwrap();
    let stored = listed(&site).await.unwrap();
    assert_eq!(stored["media"], serde_json::json!(["vision"]), "{stored}");
    let pulls = events_named(&site, &running.log, "model_pulled");
    let last = &pulls.last().unwrap()["fields"];
    assert_eq!(last["projector_sha256"], known.as_str(), "{pulls:?}");
    assert!(
        last["projector_url"]
            .as_str()
            .unwrap()
            .ends_with("mmproj.gguf")
    );
    running.stop().await;
}

/// WPM-20: the next version is the stored files with the projector, and the
/// one before stays.
#[tokio::test(flavor = "multi_thread")]
async fn a_stored_model_gets_a_projector_and_keeps_the_version_before() {
    let site = site();
    let running = Running::start(common::config(&site, LARGE_BUDGET)).await;
    let files = projectors(&site);
    let model = digest_of(&site.model_path);
    let known = digest_of(&files.known);
    let unknown = digest_of(&files.unknown);
    let refused_digest = digest_of(&files.refused);
    let other = "f".repeat(64);
    import(&site, None, pulled(&model, None)).await.unwrap();
    let before = listed(&site).await.unwrap();
    assert_eq!(before["media"], serde_json::json!([]));
    assert!(before["embedding_length"].as_u64().unwrap() > 0);

    let cases = [
        (&files.known, pulled(&model, None), "does not name"),
        (
            &files.known,
            pulled(&other, Some(&known)),
            "model's SHA-256",
        ),
        (
            &files.unknown,
            pulled(&model, Some(&unknown)),
            "a-later-type",
        ),
        (
            &files.refused,
            pulled(&model, Some(&refused_digest)),
            "unable to find tensor mm.2.weight",
        ),
    ];
    let mut names_a_drafter = pulled(&model, Some(&known));
    names_a_drafter.drafter = names_a_drafter.projector.clone();
    let names_both = (&files.known, names_a_drafter, "names a drafter");
    for (file, source, reason) in cases.into_iter().chain([names_both]) {
        let refused = add(&site, &before["digest"], file, source)
            .await
            .unwrap_err()
            .to_string();
        assert!(refused.contains(reason), "{refused}");
    }
    assert_eq!(listed(&site).await.unwrap(), before);

    let named = || pulled(&model, Some(&known));
    let next = add(&site, &before["digest"], &files.known, named())
        .await
        .unwrap();
    assert!(next["version"].as_u64() > before["version"].as_u64());
    let after = listed(&site).await.unwrap();
    assert_eq!(after["digest"], next["digest"]);
    assert_eq!(after["files"], before["files"]);
    assert_eq!(after["media"], serde_json::json!(["vision"]));
    let bundles = site.store_root.join("bundles");
    assert!(bundles.join(before["digest"].as_str().unwrap()).is_dir());
    let refused = add(&site, &after["digest"], &files.known, named())
        .await
        .unwrap_err()
        .to_string();
    assert!(refused.contains("has a projector already"), "{refused}");
    assert!(nothing_is_staged(&site));

    let mut operator = running.connect().await;
    operator.login("operator").await;
    let (status, _, _) = operator
        .raw_bytes("POST", "/v1/models/import/projector", &[], Vec::new())
        .await;
    assert_eq!(status, 403);
    running.stop().await;
}

/// WPM-21: a load holds the projector with the model, so both have to fit.
#[tokio::test(flavor = "multi_thread")]
async fn a_projector_that_leaves_no_room_for_the_model_is_not_added() {
    let site = site_with_exact_limits(true);
    let files = projectors(&site);
    let model = digest_of(&site.model_path);
    let known = digest_of(&files.known);
    let running = Running::start(common::config(&site, LARGE_BUDGET)).await;
    import(&site, None, pulled(&model, None)).await.unwrap();
    let before = listed(&site).await.unwrap();
    running.stop().await;

    let needed = ["needed_bytes_in_full", "needed_bytes_in_eight_bits"]
        .iter()
        .filter_map(|precision| before["cache"][precision].as_u64())
        .min()
        .unwrap();
    let running = Running::start(common::config(&site, needed + (1 << 20))).await;
    let refused = add(
        &site,
        &before["digest"],
        &files.known,
        pulled(&model, Some(&known)),
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(refused.contains("memory budget"), "{refused}");
    assert_eq!(listed(&site).await.unwrap()["digest"], before["digest"]);
    running.stop().await;
}

/// The test model as if it had been published in pieces that end at
/// `ends`.
fn joined(model: &Path, ends: &[usize]) -> ModelSource {
    let bytes = std::fs::read(model).unwrap();
    let mut start = 0;
    let mut pieces = Vec::new();
    for end in ends.iter().copied().chain([bytes.len()]) {
        pieces.push(ModelSourcePiece {
            url: format!("https://hub.example/m.gguf.part{}", pieces.len() + 1),
            sha256: Sha256Digest::of_bytes(&bytes[start..end]).to_string(),
            size: (end - start) as u64,
        });
        start = end;
    }
    ModelSource {
        url: pieces[0].url.clone(),
        pieces,
        ..pulled(&Sha256Digest::of_bytes(&bytes).to_string(), None)
    }
}

/// WPM-12 and WPM-21: each piece is held against what was published, and the
/// stored file counts as one from then on.
#[tokio::test(flavor = "multi_thread")]
async fn a_joined_model_is_checked_piece_by_piece() {
    let site = site();
    let running = Running::start(common::config(&site, LARGE_BUDGET)).await;
    let status = engineer(&site).await.status().await.unwrap();
    assert_eq!(
        status["pull_takes"],
        serde_json::json!(["projector", "pieces", "headers"])
    );
    let right = || joined(&site.model_path, &[1, 70_001, 5 << 20]);
    let changed = |change: fn(&mut ModelSource)| {
        let mut source = right();
        change(&mut source);
        source
    };
    let cases = [
        (
            changed(|source| source.pieces[2].sha256 = "f".repeat(64)),
            "piece 3 of the pulled model",
        ),
        (
            changed(|source| source.pieces[1].size += 1),
            "do not add up",
        ),
        (changed(|source| source.pieces.truncate(1)), "from 2 to"),
        (
            changed(|source| source.pieces[3].url = "http://hub.example/m".to_string()),
            "HTTPS address",
        ),
        (changed(|source| source.sha256 = "f".repeat(64)), "SHA-256"),
    ];
    for (source, reason) in cases {
        let refused = import(&site, None, source).await.unwrap_err().to_string();
        assert!(refused.contains(reason), "{reason}: {refused}");
    }
    assert!(listed(&site).await.is_none());
    assert!(nothing_is_staged(&site));

    import(&site, None, right()).await.unwrap();
    let stored = listed(&site).await.unwrap();
    assert_eq!(stored["files"], serde_json::json!([right().sha256]));
    let pulls = events_named(&site, &running.log, "model_pulled");
    let recorded = pulls.last().unwrap()["fields"]["joined_by_the_pull_from"].clone();
    let recorded = recorded.as_str().unwrap();
    for piece in right().pieces {
        assert!(
            recorded.contains(&piece.sha256) && recorded.contains(&piece.url),
            "{recorded}"
        );
    }

    let files = projectors(&site);
    let known = digest_of(&files.known);
    let with_projector = ModelSource {
        projector: pulled("", Some(&known)).projector,
        ..right()
    };
    let next = add(&site, &stored["digest"], &files.known, with_projector)
        .await
        .unwrap();
    assert_eq!(listed(&site).await.unwrap()["digest"], next["digest"]);
    running.stop().await;
}
