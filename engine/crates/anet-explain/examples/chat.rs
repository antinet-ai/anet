//! Minimal streaming chat example.
//!
//! The model must already be imported into a model store as a signed base
//! explanation bundle (see `anet-sign`), and the access store must hold a
//! product program whose key pair this example signs in with (see
//! `anet-access`). Run with:
//!   cargo run --example chat -- <store dir> <security log dir> <access dir> <site key file> <program name> <program secret key file> <bundle digest> <vendor public key file> <threads> <memory budget in MiB>
//! The security log directory must hold a log made with `anet-audit create`,
//! and the site key file the site's 32-byte data key as 64 hex characters.

use anet_explain::chat::ChatBuilder;
use anet_explain::llm::{get_model, ComputeDevice};
use anet_explain::EngineBudget;
use anet_trust::access::LoginPayload;
use anet_trust::{
    AccessConfig, AccessControl, BundleKind, ModelStore, SecurityLog, SecurityLogConfig,
    SignerKeyPair, SignerPublicKeys, SiteKey, TrustAnchor, TrustAnchors,
};
use std::io::Write;
use std::num::NonZeroU32;
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: chat <store dir> <security log dir> <access dir> <site key file> <program name> <program secret key file> <bundle digest> <vendor public key file> <threads> <memory budget in MiB>";
    let argument = |index: usize| std::env::args().nth(index).ok_or(usage);
    let store_root = argument(1)?;
    let security_log_directory = argument(2)?;
    let access_directory = argument(3)?;
    let site_key_path = argument(4)?;
    let program_name = argument(5)?;
    let program_key_path = argument(6)?;
    let bundle_digest = argument(7)?.parse()?;
    let public_key_path = argument(8)?;
    let n_threads: NonZeroU32 = argument(9)?.parse()?;
    let memory_mib: u64 = argument(10)?.parse()?;
    let budget = EngineBudget::new(memory_mib << 20, n_threads)?;

    let vendor_keys = SignerPublicKeys::from_json(&std::fs::read(public_key_path)?)?;
    let anchors = TrustAnchors::new(vec![TrustAnchor::new(
        "vendor",
        vendor_keys,
        [BundleKind::Base],
        anet_trust::RolePatterns::every_role(),
    )?])?;
    let security_log = SecurityLog::open(SecurityLogConfig::new(security_log_directory))?;

    let mut site_key_bytes = [0u8; anet_trust::keys::SITE_KEY_BYTES];
    anet_trust::digest::decode_hex(
        std::fs::read_to_string(site_key_path)?.trim(),
        &mut site_key_bytes,
    )
    .ok_or("the site key file must hold 64 hex characters")?;
    let access = AccessControl::open(AccessConfig::new(
        access_directory,
        SiteKey::from_bytes(site_key_bytes),
        Arc::clone(&security_log),
    ))?;
    let program_keys = SignerKeyPair::from_secret_json(&std::fs::read(program_key_path)?)?;
    let envelope = LoginPayload::new(access.challenge()?, &program_name).sign(&program_keys)?;
    let session = access.login_program(&program_name, &envelope)?;

    let store = ModelStore::new(store_root, anchors, security_log, access)?;
    let bundle = store.verified_bundle(bundle_digest)?;

    let model = Arc::new(get_model(
        &session,
        bundle,
        ComputeDevice::Cpu { repack: true },
        n_threads,
        &budget,
    )?);

    let chat = ChatBuilder::new(model)
        .with_context_size(4096)
        .with_system_prompt(Some("You are a helpful assistant."))
        .build();

    let mut stream = chat.ask("Is a zebra black or white?");
    while let Some(token) = stream.next_token() {
        print!("{token}");
        std::io::stdout().flush()?;
    }
    println!();
    Ok(())
}
