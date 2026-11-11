//! The conversion tool's half that needs the engine's own the runtime
//! (specs/0027): `quantize` writes a quantized GGUF with
//! `lm_model_quantize`, and `tokenize` and `logits` read a GGUF the way
//! the engine reads it, for the parity check against the source checkpoint.
//! It runs on the vendor's build machine and opens files by path.

mod arguments;
mod errors;
mod evaluate;
mod output;
mod quantize;

use arguments::Command;
use errors::ConvertError;
use anet_lm::backend::LmBackend;
use std::process::ExitCode;
use tracing_subscriber::filter::LevelFilter;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if arguments.first().map(String::as_str) == Some(quantize::CHILD_ARGUMENT) {
        if let Err(error) = start_runtime() {
            eprintln!("anet-convert: {error}");
            return ExitCode::FAILURE;
        }
        return quantize::quantize_in_child(&arguments[1..]);
    }
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("anet-convert: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(arguments: &[String]) -> Result<(), ConvertError> {
    match arguments::parse(arguments)? {
        Command::Version => {
            println!("{}", version_line());
            Ok(())
        }
        Command::Quantize {
            input,
            output,
            quantization,
            threads,
        } => quantize::quantize(&input, &output, quantization, threads),
        Command::Tokenize {
            model,
            texts,
            output,
        } => evaluate::tokenize(&start_runtime()?, &model, &texts, &output),
        Command::Logits {
            model,
            tokens,
            output,
            threads,
        } => evaluate::logits(&start_runtime()?, &model, &tokens, &output, threads),
    }
}

/// The runtime's errors reach stderr through tracing; its progress lines stay
/// out, so a successful run prints nothing.
fn start_runtime() -> Result<LmBackend, ConvertError> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .with_max_level(LevelFilter::ERROR)
        .init();
    anet_lm::send_logs_to_tracing(anet_lm::LogOptions::default().with_logs_enabled(true));
    LmBackend::init().map_err(ConvertError::Backend)
}

/// The tool's version and the anet build it links, for the conversion's
/// provenance record (CNV-8).
fn version_line() -> String {
    format!(
        "anet-convert {} anet {}",
        env!("CARGO_PKG_VERSION"),
        static_c_string(unsafe { anet_lm_sys::anet_version() })
    )
}

/// anet_version returns a pointer to a string compiled into anet, valid for
/// the whole process. anet_commit is left out: the crate's build does not
/// set it, so it reads "unknown".
fn static_c_string(pointer: *const std::ffi::c_char) -> String {
    unsafe { std::ffi::CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}
