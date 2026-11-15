#![no_main]

use anet_trust::envelope::verify_envelope;
use anet_trust::manifest::MANIFEST_PAYLOAD_TYPE;
use anet_trust::{BundleKind, Manifest, Sha256Digest, SignerKeyPair, TrustAnchor, TrustAnchors};
use libfuzzer_sys::fuzz_target;
use std::sync::LazyLock;

static ANCHORS: LazyLock<TrustAnchors> = LazyLock::new(|| {
    let signer = SignerKeyPair::generate().expect("key generation failed");
    let anchor = TrustAnchor::new(
        "fuzz-vendor",
        signer.public_keys().expect("public key export failed"),
        [BundleKind::Base, BundleKind::Adapter], anet_trust::RolePatterns::every_role()
    )
    .expect("anchor construction failed");
    TrustAnchors::new(vec![anchor]).expect("anchor set construction failed")
});

// Bundles arrive from outside the factory (USB, vendor update media), so
// every parser that reads them must survive arbitrary bytes without panicking.
fuzz_target!(|data: &[u8]| {
    let _ = verify_envelope(data, MANIFEST_PAYLOAD_TYPE, &ANCHORS);
    let _ = Manifest::from_json(data);
    if let Ok(text) = std::str::from_utf8(data) {
        let _ = text.parse::<Sha256Digest>();
    }
});
