//! The program that reads a connected database, for a product that holds the engine and for this
//! crate's tests. The service starts its own executable in this role instead.

use std::process::ExitCode;

fn main() -> ExitCode {
    match anet_connections::run_database_reader() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("anet-database-reader: {error}");
            ExitCode::FAILURE
        }
    }
}
