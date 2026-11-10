//! The worker process the service starts for its language models
//! (specs/0028). It takes no argument and reads nothing from its
//! environment: everything arrives over the channel it inherits.

fn main() -> std::process::ExitCode {
    anet_serve::worker::child::run()
}
