//! What a GGUF model is, read from its header, so an import or a pull
//! needs no role named (specs/0149, RRK-1), and a reranker without a
//! usable scoring head never enters the store (RRK-2).

use crate::errors::ServeError;
use anet_explain::rank::RankHead;
use anet_gguf::GgufHeader;
use anet_trust::ModelRole;
use std::path::Path;

/// The short name of the reranker the release's catalog carries, which a
/// refusal points to (RRK-23).
pub const CATALOG_RERANKER: &str = "reranker";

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

/// The header of a model in the weight files `parts`, in order: one file,
/// or every part of a split model, checked as the runtime will check them
/// and merged (specs/0154, SPL-7). A refusal names the part.
pub fn read_model_header(parts: &[&Path]) -> Result<GgufHeader, ServeError> {
    let mut headers = Vec::with_capacity(parts.len());
    for (index, part) in parts.iter().enumerate() {
        let header = anet_gguf::read(part).map_err(|error| {
            refused(format!(
                "part {} of the model is not a GGUF file anet can read: {error}",
                index + 1
            ))
        })?;
        headers.push(header);
    }
    anet_gguf::split::merge_split_parts(headers)
        .map_err(|error| refused(format!("the model's parts: {error}")))
}

/// A file that scores pairs is a reranker, one with a pooling type an
/// embedding model, and any other a chat model.
pub fn role_of_header(header: &GgufHeader) -> Result<ModelRole, ServeError> {
    let head = rank_head(header)?;
    if head.is_reranker() {
        check_reranker(&head)?;
        return Ok(ModelRole::reranking());
    }
    if names_pooling(header)? {
        Ok(ModelRole::embedding())
    } else {
        Ok(ModelRole::explanation())
    }
}

/// Whether a model answers with one vector or score for each input, told
/// from the first part of a split model, whose scoring head may stand in a
/// part that is not there yet.
pub fn first_part_is_pooled(header: &GgufHeader) -> Result<bool, ServeError> {
    Ok(rank_head(header)?.is_reranker() || names_pooling(header)?)
}

fn names_pooling(header: &GgufHeader) -> Result<bool, ServeError> {
    let architecture = header
        .string("general.architecture")
        .map_err(|error| refused(format!("the model's header: {error}")))?
        .ok_or_else(|| refused("the model's header names no general.architecture"))?;
    Ok(header
        .get(&format!("{architecture}.pooling_type"))
        .is_some())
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
    fn the_advised_reranker_is_one_entrys_short_name() {
        let catalog: serde_json::Value =
            serde_json::from_str(include_str!("../../../anet-pull/catalog.json")).unwrap();
        let holders = catalog["models"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|entry| entry["short_names"].as_array())
            .filter(|names| names.iter().any(|name| name == CATALOG_RERANKER))
            .count();
        assert_eq!(holders, 1, "{CATALOG_RERANKER} names {holders} entries");
    }
}
