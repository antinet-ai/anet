//! Minimal streaming chat example.
//!
//! The model must already be imported into a model store as a signed base
//! explanation bundle (see `anet-sign`). Run with:
//!   cargo run --example chat -- <store dir> <bundle digest> <vendor public key file> <threads>

use anet_explain::chat::ChatBuilder;
use anet_explain::llm::{get_model, ComputeDevice};
use anet_trust::{BundleKind, ModelStore, SignerPublicKeys, TrustAnchor, TrustAnchors};
use std::io::Write;
use std::num::NonZeroU32;
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: chat <store dir> <bundle digest> <vendor public key file> <threads>";
    let store_root = std::env::args().nth(1).ok_or(usage)?;
    let bundle_digest = std::env::args().nth(2).ok_or(usage)?.parse()?;
    let public_key_path = std::env::args().nth(3).ok_or(usage)?;
    let n_threads: NonZeroU32 = std::env::args().nth(4).ok_or(usage)?.parse()?;

    let vendor_keys = SignerPublicKeys::from_json(&std::fs::read(public_key_path)?)?;
    let anchors = TrustAnchors::new(vec![TrustAnchor::new(
        "vendor",
        vendor_keys,
        [BundleKind::Base],
    )?])?;
    let store = ModelStore::new(store_root, anchors)?;
    let bundle = store.verified_bundle(bundle_digest)?;

    let model = Arc::new(get_model(&bundle, ComputeDevice::Cpu, n_threads)?);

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
