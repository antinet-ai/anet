//! The signed store a model file is loaded from: made for one run, or kept
//! in a directory so that a large model is copied once for many runs. A
//! kept store holds only the public half of its signer's keys, so nothing
//! can be added to it later.

use crate::projector_beside;
use anet_test_support::{AccessFixture, private_directory};
use anet_trust::sign::{BundleSpec, sign_bundle_directory};
use anet_trust::{
    BundleKind, ModelRole, ModelStore, SecurityLog, Sha256Digest, SignerKeyPair, SignerPublicKeys,
    TrustAnchor, TrustAnchors,
};
use std::fmt::Display;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const STORE_DIRECTORY: &str = "store";
const SIGNER_FILE: &str = "signer.json";

/// Who may open the store, and where what happens to it is recorded.
pub(crate) struct Access<'run> {
    pub(crate) fixture: &'run AccessFixture,
    pub(crate) log: &'run Arc<SecurityLog>,
}

fn at<E: Display>(step: &'static str) -> impl Fn(E) -> String {
    move |error| format!("{step}: {error}")
}

/// The store that holds `file`, and the digest of its bundle. With `kept`,
/// it is the one an earlier run left there, or a new one that stays.
pub(crate) fn signed_store(
    file: &Path,
    workspace: &Path,
    kept: Option<&Path>,
    access: &Access<'_>,
) -> Result<(ModelStore, Sha256Digest), String> {
    let place = match kept {
        Some(directory) => directory.join(file.file_name().ok_or("the model file has no name")?),
        None => workspace.join("signed"),
    };
    if !place.exists() {
        let made = make(file, workspace, access)?;
        if made != place {
            std::fs::rename(&made, &place).map_err(at("keep the store"))?;
        }
    }
    let (store, digest, listed) = open(&place, access)?;
    if kept.is_some() {
        let mut model = std::fs::File::open(file).map_err(at("open the model"))?;
        let (sha256, _) =
            Sha256Digest::of_reader(&mut model, u64::MAX).map_err(at("read the model"))?;
        if listed != [sha256] {
            return Err(format!("{} holds another model file", place.display()));
        }
    }
    Ok((store, digest))
}

/// Signs `file` and imports it into a new store inside `workspace`.
fn make(file: &Path, workspace: &Path, access: &Access<'_>) -> Result<PathBuf, String> {
    let source = workspace.join("source");
    std::fs::create_dir(&source).map_err(at("source"))?;
    let entry = format!(
        "{}.gguf",
        file.file_stem()
            .ok_or("the model file has no name")?
            .to_string_lossy()
    );
    link_or_copy(file, &source.join(&entry)).map_err(at("copy"))?;
    if let Some(projector) = projector_beside(file) {
        link_or_copy(&projector, &source.join(anet_trust::PROJECTOR_FILE_NAME))
            .map_err(at("copy projector"))?;
    }
    let signer = SignerKeyPair::generate().map_err(at("signer"))?;
    sign_bundle_directory(
        &source,
        &BundleSpec {
            role: ModelRole::explanation(),
            kind: BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry,
        },
        &signer,
    )
    .map_err(at("sign"))?;
    let made = workspace.join("signed");
    private_directory(&made);
    private_directory(&made.join(STORE_DIRECTORY));
    let keys = signer.public_keys().map_err(at("signer"))?;
    let signer_file = keys.to_json().map_err(at("signer"))?;
    std::fs::write(made.join(SIGNER_FILE), signer_file).map_err(at("signer"))?;
    store_of(&made, keys, access)?
        .import(&access.fixture.engineer, &source)
        .map_err(at("import"))?;
    Ok(made)
}

fn link_or_copy(file: &Path, target: &Path) -> std::io::Result<()> {
    if std::fs::hard_link(file, target).is_err() {
        std::fs::copy(file, target)?;
    }
    Ok(())
}

fn store_of(
    place: &Path,
    keys: SignerPublicKeys,
    access: &Access<'_>,
) -> Result<ModelStore, String> {
    let anchor = TrustAnchor::new(
        "coverage",
        keys,
        [BundleKind::Base],
        anet_trust::RolePatterns::every_role(),
    )
    .map_err(at("anchor"))?;
    ModelStore::new(
        place.join(STORE_DIRECTORY),
        TrustAnchors::new(vec![anchor]).map_err(at("anchor"))?,
        Arc::clone(access.log),
        Arc::clone(&access.fixture.control),
    )
    .map_err(at("store"))
}

/// The store in `place`, its one bundle and the digests of the bundle's
/// weight files.
fn open(
    place: &Path,
    access: &Access<'_>,
) -> Result<(ModelStore, Sha256Digest, Vec<Sha256Digest>), String> {
    let signer_file = std::fs::read(place.join(SIGNER_FILE)).map_err(at("signer"))?;
    let keys = SignerPublicKeys::from_json(&signer_file).map_err(at("signer"))?;
    let store = store_of(place, keys, access)?;
    let bundles = store
        .list(&access.fixture.engineer)
        .map_err(at("list the store"))?;
    let [bundle] = bundles.as_slice() else {
        return Err(format!(
            "{} holds {} models that its signer signed, not one",
            place.display(),
            bundles.len()
        ));
    };
    let (digest, listed) = (bundle.digest, bundle.part_digests.clone());
    Ok((store, digest, listed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use anet_trust::{SecurityLogConfig, SiteKey};

    struct Run {
        workspace: tempfile::TempDir,
        fixture: AccessFixture,
        log: Arc<SecurityLog>,
    }

    impl Run {
        fn new() -> Self {
            let workspace = anet_test_support::private_temp_dir();
            let access_directory = workspace.path().join("access");
            let log_directory = workspace.path().join("log");
            private_directory(&access_directory);
            private_directory(&log_directory);
            let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
            let fixture = AccessFixture::create(
                &access_directory,
                Arc::clone(&log),
                SiteKey::from_bytes([3u8; 32]),
            );
            Self {
                workspace,
                fixture,
                log,
            }
        }

        fn store_of(&self, model: &Path, kept: Option<&Path>) -> Result<Sha256Digest, String> {
            let access = Access {
                fixture: &self.fixture,
                log: &self.log,
            };
            let (store, digest) = signed_store(model, self.workspace.path(), kept, &access)?;
            store
                .verified_bundle(digest)
                .map_err(|error| error.to_string())?;
            Ok(digest)
        }
    }

    #[test]
    fn a_kept_store_is_made_once_and_serves_its_own_model_alone() {
        let place = anet_test_support::private_temp_dir();
        let kept = place.path().join("stores");
        private_directory(&kept);
        let model = place.path().join("small.gguf");
        std::fs::write(&model, b"the first model").unwrap();
        let first = Run::new().store_of(&model, Some(&kept)).unwrap();
        assert_eq!(Run::new().store_of(&model, Some(&kept)), Ok(first));

        std::fs::remove_file(&model).unwrap();
        std::fs::write(&model, b"another model of that name").unwrap();
        let refusal = Run::new().store_of(&model, Some(&kept)).unwrap_err();
        assert!(refusal.contains("holds another model file"), "{refusal}");
        assert_ne!(Run::new().store_of(&model, None).unwrap(), first);
    }
}
