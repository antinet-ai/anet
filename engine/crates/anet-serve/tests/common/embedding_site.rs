//! The site the embedding tests share: the fixture's signed site with an
//! embedding model imported beside the chat model (specs/0023, VEN-20).

use super::{import_bundle, site_directory};
use anet_test_support::SignedModelSite as Site;
use anet_trust::sign::BundleSpec;
use anet_trust::{BundleKind, ModelRole};
use std::path::PathBuf;

const EMBEDDING_MODEL_VARIABLE: &str = "ANET_TEST_EMBEDDING_MODEL";
pub const EMBEDDING_MODEL: &str = "bge-small";

fn embedding_model_path() -> PathBuf {
    PathBuf::from(
        std::env::var_os(EMBEDDING_MODEL_VARIABLE).unwrap_or_else(|| {
            panic!("Set {EMBEDDING_MODEL_VARIABLE} to an embedding model's GGUF file")
        }),
    )
    .canonicalize()
    .unwrap()
}

/// The fixture's site with the embedding model imported beside the chat
/// model, under the role `embedding` (VEN-20).
pub fn site_with_embedding_model() -> Site {
    let site = Site::prepare(|_| {});
    let source = site_directory(&site, "embedding-source");
    let entry = format!("{EMBEDDING_MODEL}.gguf");
    std::fs::hard_link(embedding_model_path(), source.join(&entry))
        .or_else(|_| std::fs::copy(embedding_model_path(), source.join(&entry)).map(|_| ()))
        .unwrap();
    import_bundle(
        &site,
        &source,
        &BundleSpec {
            role: ModelRole::embedding(),
            kind: BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry,
        },
    );
    site
}

pub fn embed_body(input: serde_json::Value) -> serde_json::Value {
    serde_json::json!({ "model": EMBEDDING_MODEL, "input": input })
}
