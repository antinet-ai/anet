//! The site the rerank tests share: the fixture's signed site with a
//! reranker imported beside the chat model (specs/0149).

use super::{import_bundle, site_directory};
use anet_test_support::SignedModelSite as Site;
use anet_trust::sign::BundleSpec;
use anet_trust::{BundleKind, ModelRole};
use std::path::{Path, PathBuf};

const RERANK_MODEL_VARIABLE: &str = "ANET_TEST_RERANK_MODEL";
pub const RERANK_MODEL: &str = "reranker";

pub fn rerank_model_path() -> PathBuf {
    PathBuf::from(
        std::env::var_os(RERANK_MODEL_VARIABLE)
            .unwrap_or_else(|| panic!("Set {RERANK_MODEL_VARIABLE} to a reranker's GGUF file")),
    )
    .canonicalize()
    .unwrap()
}

/// A private copy of `model` in a new directory of the site, linked where
/// the file system allows it.
pub fn linked_copy(site: &Site, model: &Path, directory: &str, entry: &str) -> PathBuf {
    let source = site_directory(site, directory);
    std::fs::hard_link(model, source.join(entry))
        .or_else(|_| std::fs::copy(model, source.join(entry)).map(|_| ()))
        .unwrap();
    source
}

/// Signs the reranker under `name` with the vendor's keys and imports it.
pub fn import_reranker(site: &Site, name: &str) {
    let entry = format!("{name}.gguf");
    let source = linked_copy(
        site,
        &rerank_model_path(),
        &format!("{name}-source"),
        &entry,
    );
    import_bundle(
        site,
        &source,
        &BundleSpec {
            role: ModelRole::reranking(),
            kind: BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry,
        },
    );
}

/// The fixture's site with one reranker beside the chat model.
pub fn site_with_reranker() -> Site {
    let site = Site::prepare(|_| {});
    import_reranker(&site, RERANK_MODEL);
    site
}

pub fn rerank_body(query: &str, documents: serde_json::Value) -> serde_json::Value {
    serde_json::json!({ "model": RERANK_MODEL, "query": query, "documents": documents })
}
