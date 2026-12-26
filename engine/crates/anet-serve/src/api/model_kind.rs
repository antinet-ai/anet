//! What a GGUF model is, read from its header, so an import or a pull
//! needs no role named (specs/0149, RRK-1), and neither a reranker without a
//! usable scoring head (RRK-2) nor a drafter that cannot draft for its model
//! (specs/0174, DRM-10 and DRM-12) nor a projector the runtime cannot open
//! (specs/0178, WPM-22) enters the store.

use crate::errors::ServeError;
use anet_explain::drafter_fit::drafter_kind;
pub use anet_explain::projector_header::ProjectorHeader;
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

/// Whether the file `drafter` can draft for the model with the header
/// `model`.
pub fn check_drafter(model: &GgufHeader, drafter: &Path) -> Result<(), ServeError> {
    let header = anet_gguf::read(drafter)
        .map_err(|error| refused(format!("the drafter is not a GGUF file: {error}")))?;
    check_drafter_header(model, &header)
}

/// As [`check_drafter`], for a drafter of which only the header arrived.
pub fn check_drafter_header(model: &GgufHeader, drafter: &GgufHeader) -> Result<(), ServeError> {
    drafter_kind(model, drafter)
        .map(drop)
        .map_err(|error| refused(format!("the drafter cannot draft for the model: {error}")))
}

/// WPM-22: whether this release's runtime can open the projector `file`.
pub fn check_projector(file: &Path) -> Result<ProjectorHeader, ServeError> {
    let header = anet_gguf::read(file)
        .map_err(|error| refused(format!("the projector is not a GGUF file: {error}")))?;
    check_projector_header(&header)
}

/// As [`check_projector`], for a projector of which only the header arrived.
pub fn check_projector_header(header: &GgufHeader) -> Result<ProjectorHeader, ServeError> {
    ProjectorHeader::of(header).map_err(|error| refused(error.to_string()))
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
    use super::{CATALOG_RERANKER, check_drafter, read_header};

    #[test]
    fn a_drafter_that_writes_no_text_is_refused_by_name() {
        let directory = anet_test_support::private_temp_dir_in(&std::env::temp_dir());
        let model = directory.path().join("model.gguf");
        anet_test_support::write_gguf_header(&model, "qwen3", &[]);
        let drafter = directory.path().join("draft.gguf");
        anet_test_support::write_gguf_header(&drafter, "bert", &[("bert.pooling_type", 1)]);
        let header = read_header(&model).unwrap();
        let refused = check_drafter(&header, &drafter).unwrap_err().to_string();
        assert!(
            refused.contains("bert, does not generate text"),
            "{refused}"
        );
        anet_test_support::write_gguf_header(&drafter, "dflash", &[]);
        let refused = check_drafter(&header, &drafter).unwrap_err().to_string();
        assert!(refused.contains("block size"), "{refused}");
        std::fs::write(&drafter, b"no model").unwrap();
        let refused = check_drafter(&header, &drafter).unwrap_err().to_string();
        assert!(refused.contains("not a GGUF file"), "{refused}");
    }

    /// The refusal's advice once named a reranker the catalog did not
    /// hold, so following it failed; the name must resolve alone.
    #[test]
    fn the_advised_reranker_is_one_entrys_short_name() {
        let catalog = anet_catalog::Catalog::embedded().unwrap();
        let entry = catalog.entry(CATALOG_RERANKER, None).unwrap();
        assert!(
            entry
                .short_names
                .iter()
                .any(|name| name == CATALOG_RERANKER)
        );
    }
}
