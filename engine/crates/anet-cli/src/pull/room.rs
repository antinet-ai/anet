//! Whether this machine and the service have room for the files of a pull,
//! asked before any of them is requested (specs/0174, DRM-24; specs/0178,
//! WPM-7).

use crate::CliError;
use serde_json::Value;
use std::path::Path;

/// What a disk keeps free beside a second file, for the logs and records
/// that are written on it.
pub(super) const KEPT_FREE_BYTES: u64 = 1 << 30;

/// What the service needs to take a model with its second file.
pub(super) struct StoreNeeds {
    /// The files of the import.
    pub(super) import_bytes: u64,
    /// What they take of the store's disk until the import is done.
    pub(super) disk_bytes: u64,
}

impl StoreNeeds {
    /// Why the service would not take them. `still_to_come` counts the
    /// second file's download, which may go to the same disk.
    pub(super) fn check(&self, status: &Value, still_to_come: u64) -> Result<(), String> {
        if let Some(limit) = over_the_import_limit(status, self.import_bytes) {
            return Err(format!(
                "with it the model has {} MiB, and the site takes {} MiB (model_max_import_bytes)",
                self.import_bytes.div_ceil(1 << 20),
                limit >> 20
            ));
        }
        let Some(free_bytes) = status["store_free_bytes"].as_u64() else {
            return Err("the service could not measure the store's disk".to_string());
        };
        let needed_bytes = self
            .disk_bytes
            .saturating_add(still_to_come)
            .saturating_add(KEPT_FREE_BYTES);
        if needed_bytes > free_bytes {
            return Err(no_disk("the store's disk", needed_bytes, free_bytes));
        }
        Ok(())
    }
}

/// The site's limit for one import, where `bytes` are more.
fn over_the_import_limit(status: &Value, bytes: u64) -> Option<u64> {
    status["model_max_import_bytes"]
        .as_u64()
        .filter(|limit| bytes > *limit)
}

/// The room a pull's model has to have, whatever comes with it.
pub(super) struct ModelRoom {
    pub(super) model_bytes: u64,
    /// What an earlier pull did not leave of it.
    pub(super) still_to_come: u64,
    /// Free where the download goes.
    pub(super) free_here: u64,
    /// Whether the store lies on the same disk, as on a personal site.
    pub(super) store_is_here: bool,
}

impl ModelRoom {
    /// WPM-7. A store's disk that the service could not measure is left to
    /// the import, which names the disk's own error.
    pub(super) fn check(&self, status: &Value) -> Result<(), CliError> {
        if let Some(limit) = over_the_import_limit(status, self.model_bytes) {
            return Err(CliError::Failed(format!(
                "the model has {} MiB, and the site takes {} MiB in one import; a ConfigureAdmin raises that with serve.model_max_import_bytes",
                self.model_bytes.div_ceil(1 << 20),
                limit >> 20
            )));
        }
        if self.still_to_come > self.free_here {
            return Err(refused(no_disk(
                "this machine's disk",
                self.still_to_come,
                self.free_here,
            )));
        }
        let Some(store_free) = status["store_free_bytes"].as_u64() else {
            return Ok(());
        };
        // The service takes the files in and then copies them into the
        // store.
        let mut needed = self.model_bytes.saturating_mul(2);
        if self.store_is_here {
            needed = needed.saturating_add(self.still_to_come);
        }
        if needed > store_free {
            return Err(refused(no_disk("the store's disk", needed, store_free)));
        }
        Ok(())
    }
}

fn refused(reason: String) -> CliError {
    CliError::Failed(format!("there is no room for the model: {reason}"))
}

pub(super) fn free_here(folder: &Path) -> Result<u64, String> {
    anet_host::free_disk_bytes(folder)
        .map_err(|error| format!("this machine's disk could not be measured: {error}"))
}

pub(super) fn no_disk(which: &str, needed_bytes: u64, free_bytes: u64) -> String {
    format!(
        "{which} needs {} MiB for it and has {} MiB free",
        needed_bytes.div_ceil(1 << 20),
        free_bytes >> 20
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn room(still_to_come: u64, store_is_here: bool) -> ModelRoom {
        ModelRoom {
            model_bytes: 4 << 30,
            still_to_come,
            free_here: 4 << 30,
            store_is_here,
        }
    }

    fn status(free: u64, limit: u64) -> Value {
        json!({ "store_free_bytes": free, "model_max_import_bytes": limit })
    }

    #[test]
    fn a_model_over_the_sites_limit_names_the_setting() {
        assert!(room(0, false).check(&status(8 << 30, 4 << 30)).is_ok());
        let refused = room(0, false)
            .check(&status(8 << 30, (4 << 30) - 1))
            .unwrap_err()
            .to_string();
        for stated in ["4096 MiB", "4095 MiB", "serve.model_max_import_bytes"] {
            assert!(refused.contains(stated), "{refused}");
        }
    }

    /// What an earlier pull left takes no further room.
    #[test]
    fn only_what_is_still_to_come_counts_here() {
        let mut full = room(4 << 30, false);
        assert!(full.check(&status(u64::MAX, u64::MAX)).is_ok());
        full.free_here = 1 << 30;
        let refused = full
            .check(&status(u64::MAX, u64::MAX))
            .unwrap_err()
            .to_string();
        assert!(
            refused.contains("this machine's disk needs 4096 MiB for it and has 1024 MiB free"),
            "{refused}"
        );
        full.still_to_come = 1 << 30;
        assert!(full.check(&status(u64::MAX, u64::MAX)).is_ok());
    }

    #[test]
    fn a_personal_site_counts_the_download_and_the_store_together() {
        let twice = status(8 << 30, u64::MAX);
        assert!(room(4 << 30, false).check(&twice).is_ok());
        assert!(room(0, true).check(&twice).is_ok());
        let refused = room(4 << 30, true).check(&twice).unwrap_err().to_string();
        assert!(
            refused.contains("the store's disk needs 12288 MiB for it and has 8192 MiB free"),
            "{refused}"
        );
        assert!(room(0, true).check(&json!({})).is_ok());
    }
}
