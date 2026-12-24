//! The release's catalog as the service reads it: an entry is found by the
//! digest of the file a site has, whatever name the site gave it
//! (specs/0172, FIM-19, FIM-20 and FIM-24).

use crate::engine::ModelInfo;
use crate::errors::ServeError;
use anet_catalog::{Catalog, CatalogEntry};
use anet_trust::Sha256Digest;
use std::sync::OnceLock;

pub(crate) struct ReleaseCatalog(Catalog);

impl ReleaseCatalog {
    pub(crate) fn get() -> Result<&'static Self, ServeError> {
        static CATALOG: OnceLock<ReleaseCatalog> = OnceLock::new();
        if let Some(catalog) = CATALOG.get() {
            return Ok(catalog);
        }
        let catalog = Self(Catalog::embedded()?);
        Ok(CATALOG.get_or_init(|| catalog))
    }

    pub(crate) fn entry_of(&self, file_digests: &[Sha256Digest]) -> Option<&CatalogEntry> {
        let first = file_digests.first()?.to_string();
        self.0.entries().iter().find(|entry| entry.sha256 == first)
    }

    /// The name a listing gives a model: `name:tag` for one that is stored
    /// as `anet pull` stores that entry, since editors tell a model's family
    /// by the part before the colon (FIM-19).
    fn listed_name(&self, stored_name: &str, file_digests: &[Sha256Digest]) -> String {
        self.entry_of(file_digests)
            .filter(|entry| entry.store_name() == stored_name)
            .map_or_else(
                || stored_name.to_string(),
                |entry| format!("{}:{}", entry.name, entry.tag),
            )
    }
}

pub(crate) fn listed_name(info: &ModelInfo) -> Result<String, ServeError> {
    Ok(ReleaseCatalog::get()?.listed_name(&info.name, &info.file_digests))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::store_model_name;
    use anet_explain::infill::InfillFormat;

    #[test]
    fn every_format_the_catalog_names_is_one_of_this_release() {
        for entry in Catalog::embedded().unwrap().entries() {
            if let Some(format) = &entry.infill_format {
                assert!(
                    InfillFormat::named(format).is_some(),
                    "{}:{} names {format:?}",
                    entry.name,
                    entry.tag
                );
            }
        }
    }

    #[test]
    fn an_entry_is_found_by_the_digest_of_its_first_file() {
        let catalog = ReleaseCatalog::get().unwrap();
        for entry in Catalog::embedded().unwrap().entries() {
            let digest: Sha256Digest = entry.sha256.parse().unwrap();
            let found = catalog.entry_of(&[digest]).expect("the entry is found");
            assert_eq!(found.store_name(), entry.store_name());
        }
        let other = Sha256Digest::of_bytes(b"no model of the catalog");
        assert!(catalog.entry_of(&[other]).is_none());
        assert!(catalog.entry_of(&[]).is_none());
    }

    #[test]
    fn a_listing_keeps_the_colon_of_an_entry_and_every_other_name() {
        let catalog = ReleaseCatalog::get().unwrap();
        for entry in Catalog::embedded().unwrap().entries() {
            let digests = [entry.sha256.parse().unwrap()];
            let listed = catalog.listed_name(&entry.store_name(), &digests);
            assert_eq!(listed, format!("{}:{}", entry.name, entry.tag));
            assert_eq!(store_model_name(&listed), entry.store_name());
            assert_eq!(catalog.listed_name("my-own-name", &digests), "my-own-name");
        }
        let other = [Sha256Digest::of_bytes(b"no model of the catalog")];
        assert_eq!(catalog.listed_name("qwen3-4b", &other), "qwen3-4b");
    }
}
