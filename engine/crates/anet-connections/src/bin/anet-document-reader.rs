//! The program that reads one document, for a product that holds the engine and for this crate's
//! tests. The service starts its own executable in this role instead.

use std::process::ExitCode;

fn main() -> ExitCode {
    match anet_connections::run_document_reader() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("anet-document-reader: {error}");
            ExitCode::FAILURE
        }
    }
}
