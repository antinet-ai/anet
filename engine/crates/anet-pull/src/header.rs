//! The headers of a model's files, read before the files are downloaded
//! (specs/0192, FAM-11), so that whoever would load the model can say
//! whether it can (specs/0191, MSR-13).

use crate::fetch::{RangeSource, is_interruption};
use crate::{HttpsClient, PinnedFile, PullError};
use anet_gguf::{GgufError, GgufHeader};
use http_body_util::BodyExt;
use std::io::ErrorKind;
use std::time::Duration;

/// A header is first looked for once this much of a file is there, and
/// again each time that amount has doubled.
const FIRST_LOOK_BYTES: usize = 1 << 20;
/// More than twice the largest header seen.
const MOST_HEADER_BYTES: usize = 64 << 20;
const MOST_ATTEMPTS: u32 = 4;

/// The header of each of a model's files in order, one or every part of a
/// split model.
pub async fn read_headers(
    client: &HttpsClient,
    files: &[PinnedFile],
) -> Result<Vec<GgufHeader>, PullError> {
    let mut headers = Vec::with_capacity(files.len());
    for file in files {
        headers.push(header_from(client, file, file.size).await?);
    }
    Ok(headers)
}

/// The header of a file that is published in raw pieces. Only the digest of
/// the first piece, which nobody has seen whole yet, says whether these are
/// the published bytes, so a header that cannot be read is none.
pub async fn read_joined_header(
    client: &HttpsClient,
    pieces: &[PinnedFile],
) -> Result<Option<GgufHeader>, PullError> {
    let Some(first) = pieces.first() else {
        return Ok(None);
    };
    let file_bytes = crate::download::total_size(pieces)?;
    match header_from(client, first, file_bytes).await {
        Ok(header) => Ok(Some(header)),
        Err(PullError::Header(_)) => Ok(None),
        Err(error) => Err(error),
    }
}

async fn header_from<Source: RangeSource>(
    source: &Source,
    file: &PinnedFile,
    file_bytes: u64,
) -> Result<GgufHeader, PullError> {
    let mut attempt = 0;
    loop {
        match header_in_one_go(source, file, file_bytes).await {
            Err(error) if is_interruption(&error) && attempt + 1 < MOST_ATTEMPTS => {
                tokio::time::sleep(Duration::from_secs(1 << attempt)).await;
                attempt += 1;
            }
            answer => return answer,
        }
    }
}

/// Reads the start of the file until its header is complete, and leaves the
/// rest where it is.
async fn header_in_one_go<Source: RangeSource>(
    source: &Source,
    file: &PinnedFile,
    file_bytes: u64,
) -> Result<GgufHeader, PullError> {
    let mut body = source.open(file, 0).await?.body;
    let mut start = Vec::new();
    let mut look_at = FIRST_LOOK_BYTES;
    loop {
        let frame = body
            .frame()
            .await
            .transpose()
            .map_err(|error| PullError::Connection {
                host: file.repository.clone(),
                reason: error.to_string(),
            })?;
        let is_at_its_end = frame.is_none();
        if let Some(data) = frame.and_then(|frame| frame.into_data().ok()) {
            start.extend_from_slice(&data);
        }
        if !is_at_its_end && start.len() < look_at {
            continue;
        }
        while look_at <= start.len() {
            look_at = look_at.saturating_mul(2);
        }
        match anet_gguf::read_reader(start.as_slice(), file_bytes) {
            Err(GgufError::Io(error))
                if error.kind() == ErrorKind::UnexpectedEof
                    && !is_at_its_end
                    && start.len() < MOST_HEADER_BYTES => {}
            read => return Ok(read?),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fetch::tests::{Connection, Line};
    use crate::test_files::{gguf, pinned_as};

    #[tokio::test(start_paused = true)]
    async fn only_the_start_of_a_large_file_is_read() {
        let tensors: Vec<String> = (0..40_000).map(|index| format!("tensor.{index}")).collect();
        let names: Vec<&str> = tensors.iter().map(String::as_str).collect();
        let mut file = gguf(None, &names);
        let pinned = pinned_as(&file);
        let whole = file.len() as u64;
        // What follows the header is not there, so reading it would fail.
        let header = anet_gguf::parse(&file).unwrap();
        file.truncate((header.data_offset as usize).next_multiple_of(2 << 20));
        let line = Line::new(file, [Connection::BreaksAfter(100), Connection::Whole]);
        let read = header_from(&line, &pinned, whole).await.unwrap();
        assert_eq!(read, header);
        assert_eq!(line.asked_from(), [0, 0]);
    }

    #[tokio::test]
    async fn a_file_that_is_no_model_is_refused() {
        let file = b"not a model".repeat(100);
        let line = Line::new(file.clone(), [Connection::Whole]);
        let refused = header_from(&line, &pinned_as(&file), file.len() as u64).await;
        assert!(matches!(refused, Err(PullError::Header(_))), "{refused:?}");
    }
}
