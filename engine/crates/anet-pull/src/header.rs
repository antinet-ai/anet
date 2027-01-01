//! The headers of a model's files, read before the files are downloaded
//! (specs/0192, FAM-11), so that whoever would load the model can say
//! whether it can (specs/0191, MSR-13).

use crate::fetch::{RangeSource, is_interruption};
use crate::https::IDLE_TIMEOUT;
use crate::{HttpsClient, PinnedFile, PullError};
use anet_gguf::{GgufError, GgufHeader};
use bytes::Bytes;
use http_body_util::BodyExt;
use hyper::body::Body;
use std::fmt::Display;
use std::io::ErrorKind;
use std::time::Duration;

/// The first part of a file that is asked for. Each further part is as long
/// as all that was read before it, so what is read of a file is at most
/// twice its header, and this much of a file whose header is shorter.
const FIRST_PART_BYTES: u64 = 64 << 10;
/// More than twice the largest header seen.
const MOST_HEADER_BYTES: u64 = 64 << 20;
const MOST_ATTEMPTS: u32 = 4;

/// The header of each of a model's files in order, one or every part of a
/// split model.
pub async fn read_headers(
    client: &HttpsClient,
    files: &[PinnedFile],
) -> Result<Vec<GgufHeader>, PullError> {
    headers_from(client, files).await
}

async fn headers_from<Source: RangeSource>(
    source: &Source,
    files: &[PinnedFile],
) -> Result<Vec<GgufHeader>, PullError> {
    let mut headers = Vec::with_capacity(files.len());
    for file in files {
        headers.push(header_from(source, file, file.size).await?);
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
    joined_header_from(client, pieces).await
}

async fn joined_header_from<Source: RangeSource>(
    source: &Source,
    pieces: &[PinnedFile],
) -> Result<Option<GgufHeader>, PullError> {
    let Some(first) = pieces.first() else {
        return Ok(None);
    };
    let file_bytes = crate::download::total_size(pieces)?;
    match header_from(source, first, file_bytes).await {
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
        match header_in_parts(source, file, file_bytes).await {
            Err(error) if is_interruption(&error) && attempt + 1 < MOST_ATTEMPTS => {
                tokio::time::sleep(Duration::from_secs(1 << attempt)).await;
                attempt += 1;
            }
            answer => return answer,
        }
    }
}

/// Whether more of the file has to be read before `read` says what its
/// header is.
fn needs_more(read: &Result<GgufHeader, GgufError>, have: u64, there_is_more: bool) -> bool {
    matches!(read, Err(GgufError::Io(error)) if error.kind() == ErrorKind::UnexpectedEof)
        && there_is_more
        && have < MOST_HEADER_BYTES
}

/// Reads the start of the file part by part until its header is complete
/// (specs/0192, FAM-11). `file_bytes` is the size of the model file, which
/// is more than `file` holds where `file` is its first raw piece.
async fn header_in_parts<Source: RangeSource>(
    source: &Source,
    file: &PinnedFile,
    file_bytes: u64,
) -> Result<GgufHeader, PullError> {
    let mut start = Vec::new();
    let mut part_bytes = FIRST_PART_BYTES;
    loop {
        let have = start.len() as u64;
        let answer = source.open_part(file, have, part_bytes).await?;
        if !answer.is_part {
            // The source gives no parts, so the file comes whole and is
            // let go as soon as its header is there.
            return header_of_a_whole_file(answer.body, file, file_bytes).await;
        }
        let asked = part_bytes.min(file.size.saturating_sub(have));
        let mut body = answer.body;
        while let Some(data) = next_data(&mut body, file).await? {
            start.extend_from_slice(&data);
            if start.len() as u64 > have + asked {
                return Err(connection_error(file, "more arrived than was asked for"));
            }
        }
        if start.len() as u64 == have && asked > 0 {
            return Err(connection_error(file, "a part of the file came empty"));
        }
        let have = start.len() as u64;
        let read = anet_gguf::read_reader(start.as_slice(), file_bytes);
        if !needs_more(&read, have, have < file.size) {
            return Ok(read?);
        }
        part_bytes = have;
    }
}

/// Reads a file that comes whole until its header is complete, looking
/// each time as much again has arrived, and leaves the rest where it is.
async fn header_of_a_whole_file<Content>(
    mut body: Content,
    file: &PinnedFile,
    file_bytes: u64,
) -> Result<GgufHeader, PullError>
where
    Content: Body<Data = Bytes, Error: Display> + Unpin,
{
    let mut start = Vec::new();
    let mut look_at = FIRST_PART_BYTES;
    loop {
        let data = next_data(&mut body, file).await?;
        let is_at_its_end = data.is_none();
        if let Some(data) = data {
            start.extend_from_slice(&data);
        }
        let have = start.len() as u64;
        if !is_at_its_end && have < look_at {
            continue;
        }
        while look_at <= have {
            look_at = look_at.saturating_mul(2);
        }
        let read = anet_gguf::read_reader(start.as_slice(), file_bytes);
        if !needs_more(&read, have, !is_at_its_end) {
            return Ok(read?);
        }
    }
}

fn connection_error(file: &PinnedFile, reason: impl ToString) -> PullError {
    PullError::Connection {
        host: file.repository.clone(),
        reason: reason.to_string(),
    }
}

/// The next bytes of `body`, and none at its end.
async fn next_data<Content>(
    body: &mut Content,
    file: &PinnedFile,
) -> Result<Option<Bytes>, PullError>
where
    Content: Body<Data = Bytes, Error: Display> + Unpin,
{
    loop {
        let frame = tokio::time::timeout(IDLE_TIMEOUT, body.frame())
            .await
            .map_err(|_| PullError::Stalled {
                host: file.repository.clone(),
                seconds: IDLE_TIMEOUT.as_secs(),
            })?;
        match frame {
            None => return Ok(None),
            Some(Err(error)) => return Err(connection_error(file, error)),
            Some(Ok(frame)) => {
                if let Ok(data) = frame.into_data() {
                    return Ok(Some(data));
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "header_tests.rs"]
mod tests;
