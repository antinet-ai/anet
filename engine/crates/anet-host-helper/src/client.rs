//! The service's side of the helper's socket (specs/0039, HHL-5).

use crate::HelperError;
use crate::change::{HostAnswer, HostChange, MAX_REQUEST_BYTES};
use std::io::{Read, Write};
use std::path::Path;
use std::time::Duration;

/// Sends one change and waits up to `deadline` for its answer.
#[cfg(unix)]
pub fn request(socket: &Path, change: &HostChange, deadline: Duration) -> Result<(), HelperError> {
    let connection =
        |error: std::io::Error| HelperError::Connection(format!("{}: {error}", socket.display()));
    let mut stream = std::os::unix::net::UnixStream::connect(socket).map_err(connection)?;
    stream
        .set_read_timeout(Some(deadline))
        .map_err(connection)?;
    stream
        .set_write_timeout(Some(deadline))
        .map_err(connection)?;
    let body = serde_json::to_vec(change).map_err(|error| {
        HelperError::Connection(format!("the change could not be written: {error}"))
    })?;
    stream.write_all(&body).map_err(connection)?;
    stream
        .shutdown(std::net::Shutdown::Write)
        .map_err(connection)?;
    let mut answer = Vec::new();
    stream
        .take(MAX_REQUEST_BYTES as u64 + 1)
        .read_to_end(&mut answer)
        .map_err(connection)?;
    let answer: HostAnswer = serde_json::from_slice(&answer)
        .map_err(|error| HelperError::Connection(format!("the answer is out of form: {error}")))?;
    match (answer.ok, answer.error) {
        (true, None) => Ok(()),
        (false, Some(reason)) => Err(HelperError::Failed(reason)),
        _ => Err(HelperError::Connection(
            "the answer is out of form".to_string(),
        )),
    }
}
