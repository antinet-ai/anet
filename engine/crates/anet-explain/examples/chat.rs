//! Minimal streaming chat example.
//!
//! Run with:
//!   cargo run --example chat -- /path/to/model.gguf <threads>

use anet_explain::chat::ChatBuilder;
use anet_explain::llm::{get_model, ComputeDevice};
use std::io::Write;
use std::num::NonZeroU32;
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: chat <path to model.gguf> <threads>";
    let model_path = std::env::args().nth(1).ok_or(usage)?;
    let n_threads: NonZeroU32 = std::env::args().nth(2).ok_or(usage)?.parse()?;

    let model = Arc::new(get_model(&model_path, ComputeDevice::Cpu, n_threads)?);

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
