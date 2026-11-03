//! Minimal streaming chat example.
//!
//! The model must already be imported into a model store as a signed base
//! explanation bundle (see `anet-sign`). Run with:
//!   cargo run --example chat -- <store dir> <security log dir> <bundle digest> <vendor public key file> <threads> <memory budget in MiB>
//! The security log directory must hold a log made with `anet-audit create`.

use anet_explain::chat::ChatBuilder;
use anet_explain::llm::{get_model, ComputeDevice};
use anet_explain::EngineBudget;
use anet_trust::{
    BundleKind, ModelStore, SecurityLog, SecurityLogConfig, SignerPublicKeys, TrustAnchor,
    TrustAnchors,
};
use std::io::Write;
use std::num::NonZeroU32;
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: chat <store dir> <security log dir> <bundle digest> <vendor public key file> <threads> <memory budget in MiB>";
    let store_root = std::env::args().nth(1).ok_or(usage)?;
    let security_log_directory = std::env::args().nth(2).ok_or(usage)?;
    let bundle_digest = std::env::args().nth(3).ok_or(usage)?.parse()?;
    let public_key_path = std::env::args().nth(4).ok_or(usage)?;
    let n_threads: NonZeroU32 = std::env::args().nth(5).ok_or(usage)?.parse()?;
    let memory_mib: u64 = std::env::args().nth(6).ok_or(usage)?.parse()?;
    let budget = EngineBudget::new(memory_mib << 20, n_threads)?;

    let vendor_keys = SignerPublicKeys::from_json(&std::fs::read(public_key_path)?)?;
    let anchors = TrustAnchors::new(vec![TrustAnchor::new(
        "vendor",
        vendor_keys,
        [BundleKind::Base],
    )?])?;
    let security_log = SecurityLog::open(SecurityLogConfig::new(security_log_directory))?;
    let store = ModelStore::new(store_root, anchors, security_log)?;
    let bundle = store.verified_bundle(bundle_digest)?;

    let model = Arc::new(get_model(bundle, ComputeDevice::Cpu, n_threads, &budget)?);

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
