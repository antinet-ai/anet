//! The `anet` executable. The command itself is the library beside it, so
//! that tests and fuzz targets reach the code that draws on a terminal.

fn main() -> std::process::ExitCode {
    anet_cli::run_command_line()
}
