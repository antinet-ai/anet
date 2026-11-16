//! Embeds Antinet's release public keys (specs/0054, REL-1). With
//! `ANET_RELEASE_KEYS` naming `anet-sign keygen`'s `public-key.json`, the
//! file is copied into the build; without it an empty file marks a
//! development build, which installs and updates nothing.

use std::path::PathBuf;

const ED25519_PUBLIC_KEY_BYTES: usize = 32;
const ML_DSA_65_PUBLIC_KEY_BYTES: usize = 1952;

fn main() {
    println!("cargo:rerun-if-env-changed=ANET_RELEASE_KEYS");
    let out_directory = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let embedded = out_directory.join("release-keys.json");
    let bytes = match std::env::var_os("ANET_RELEASE_KEYS") {
        Some(path) => {
            let path = PathBuf::from(path);
            println!("cargo:rerun-if-changed={}", path.display());
            let bytes = std::fs::read(&path).unwrap_or_else(|error| {
                panic!("ANET_RELEASE_KEYS names {}: {error}", path.display())
            });
            if let Err(reason) = check_public_key_file(&bytes) {
                panic!(
                    "ANET_RELEASE_KEYS names {}, which is not a public key file: {reason}",
                    path.display()
                );
            }
            bytes
        }
        None => Vec::new(),
    };
    std::fs::write(&embedded, bytes)
        .unwrap_or_else(|error| panic!("could not write {}: {error}", embedded.display()));
}

/// The shape `anet-sign keygen` writes: format 1 and both keys in base64 at
/// their algorithms' lengths. Whether each key is a valid point is checked
/// when the binary parses it, which a unit test does for the embedded file.
fn check_public_key_file(bytes: &[u8]) -> Result<(), String> {
    use base64::Engine;
    let file: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
    let object = file.as_object().ok_or("not a JSON object")?;
    if object.len() != 3 || file["format_version"] != 1 {
        return Err("it must hold format_version 1, ed25519 and ml_dsa_65 only".to_string());
    }
    for (field, expected) in [
        ("ed25519", ED25519_PUBLIC_KEY_BYTES),
        ("ml_dsa_65", ML_DSA_65_PUBLIC_KEY_BYTES),
    ] {
        let text = file[field]
            .as_str()
            .ok_or_else(|| format!("{field} is not a string"))?;
        let key = base64::engine::general_purpose::STANDARD
            .decode(text)
            .map_err(|error| format!("{field} is not base64: {error}"))?;
        if key.len() != expected {
            return Err(format!("{field} is {} bytes, not {expected}", key.len()));
        }
    }
    Ok(())
}
