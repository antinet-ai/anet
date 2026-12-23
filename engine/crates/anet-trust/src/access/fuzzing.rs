//! Entry points for the fuzz targets (specs/0067, TMF-13), compiled only
//! under `cfg(fuzzing)` so no normal or release build has them (TMF-14).
//! Each reads its bytes with the parser the access store reads the file
//! with, so a crash here is a crash on a file someone planted or damaged.

use super::bindings::BindingTable;
use super::policy::PolicyEngine;
use super::principals::PrincipalTable;
use super::{site_signing, store, stored_settings};
use crate::keys::SiteKey;
use std::sync::LazyLock;

static SITE_KEY: LazyLock<SiteKey> = LazyLock::new(|| SiteKey::from_bytes([7; 32]));

/// The tagged wrapper every store file has, before its tag is checked.
pub fn tagged_file(bytes: &[u8]) {
    let tag_key = SITE_KEY
        .derive_hmac_key(super::TAG_KEY_INFO)
        .expect("a fixed site key derives a tag key");
    let _ = store::untag(&tag_key, store::PRINCIPALS_FILE, bytes);
}

/// The content of `principals.json`, `bindings.json`, `editor.json` and `settings.json`
/// once their tag has checked out, and the sealed site signing key.
pub fn store_contents(bytes: &[u8]) {
    let _ = PrincipalTable::from_bytes(bytes);
    let _ = BindingTable::from_bytes(bytes);
    let _ = super::editor::EditorFile::from_bytes(bytes);
    if let Ok(stored) = stored_settings::from_bytes(bytes) {
        let _ = stored.settings.validate();
    }
    let _ = site_signing::unseal(&SITE_KEY, bytes);
}

/// A client authority file, read as `anet serve --tls-client-authority` and
/// `anet-access binding set --client-authority` read it (specs/0118).
pub fn client_authority(bytes: &[u8]) {
    let _ = super::bindings::client_authority_digest(bytes);
}

/// The site policies, read as `policies.cedar` is read when the store opens.
pub fn site_policies(bytes: &[u8]) {
    thread_local! {
        static ENGINE: PolicyEngine = PolicyEngine::new().expect("the base policies parse");
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        ENGINE.with(|engine| {
            let _ = engine.combine(text);
        });
    }
}
