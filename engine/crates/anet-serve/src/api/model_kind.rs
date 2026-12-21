//! What a GGUF model is, read from its header, so an import or a pull
//! needs no role named (specs/0149, RRK-1), and a reranker without a
//! usable scoring head never enters the store (RRK-2).

use crate::errors::ServeError;
use anet_explain::rank::RankHead;
use anet_gguf::GgufHeader;
use anet_trust::ModelRole;
use std::path::Path;

/// The short name of the reranker the release's catalog carries, which a
/// refusal points to (RRK-16).
pub const CATALOG_RERANKER: &str = "bge-reranker-v2-m3";

fn refused(reason: impl Into<String>) -> ServeError {
    ServeError::ModelImportRefused(reason.into())
}

pub fn read_header(model: &Path) -> Result<GgufHeader, ServeError> {
    anet_gguf::read(model).map_err(|error| {
        refused(format!(
            "the model is not a GGUF model anet can read: {error}"
        ))
    })
}

/// A file that scores pairs is a reranker, one with a pooling type an
/// embedding model, and any other a chat model.
pub fn role_of_header(header: &GgufHeader) -> Result<ModelRole, ServeError> {
    let head = rank_head(header)?;
    if head.is_reranker() {
        check_reranker(&head)?;
        return Ok(ModelRole::reranking());
    }
    let architecture = header
        .string("general.architecture")
        .map_err(|error| refused(format!("the model's header: {error}")))?
        .ok_or_else(|| refused("the model's header names no general.architecture"))?;
    if header
        .get(&format!("{architecture}.pooling_type"))
        .is_some()
    {
        Ok(ModelRole::embedding())
    } else {
        Ok(ModelRole::explanation())
    }
}

/// RRK-2 for a file imported as a reranker, whatever named its role.
pub fn check_reranker_header(header: &GgufHeader) -> Result<(), ServeError> {
    check_reranker(&rank_head(header)?)
}

fn rank_head(header: &GgufHeader) -> Result<RankHead, ServeError> {
    RankHead::of(header).map_err(|error| refused(format!("the model's header: {error}")))
}

fn check_reranker(head: &RankHead) -> Result<(), ServeError> {
    head.check().map(drop).map_err(|error| {
        refused(format!(
            "{error}; `anet pull {CATALOG_RERANKER}` gets a reranker that works"
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::CATALOG_RERANKER;

    /// The refusal's advice once named a reranker the catalog did not
    /// hold, so following it failed; the name must resolve alone.
    #[test]
    fn the_advised_reranker_is_in_the_catalog_with_one_tag() {
        let catalog: serde_json::Value =
            serde_json::from_str(include_str!("../../../anet-pull/catalog.json")).unwrap();
        let tags = catalog["models"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|entry| entry["name"] == CATALOG_RERANKER)
            .count();
        assert_eq!(tags, 1, "{CATALOG_RERANKER} has {tags} catalog entries");
    }
}
