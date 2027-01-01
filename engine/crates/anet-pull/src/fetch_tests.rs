use super::*;
use crate::test_files::{gguf, pinned_as};
use crate::unfinished::MAX_IDLE_ATTEMPTS;
use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context as TaskContext, Poll};
use std::time::Duration;

const CHUNK_BYTES: usize = 64 << 10;

/// What one opened connection does.
pub(crate) enum Connection {
    /// Gives the asked range, and fails after this many bytes of it.
    BreaksAfter(usize),
    /// Gives the whole file whatever was asked for.
    IgnoresTheRange,
    Whole,
    Refuses,
}

pub(crate) struct Chunks {
    left: VecDeque<Bytes>,
    breaks: bool,
    /// The bytes that were taken off the line, counted for whoever serves.
    taken: Arc<AtomicU64>,
}

impl Chunks {
    /// `bytes` in pieces of `chunk_bytes`.
    pub(crate) fn of(bytes: &[u8], chunk_bytes: usize, breaks: bool) -> Self {
        Self {
            left: bytes
                .chunks(chunk_bytes)
                .map(Bytes::copy_from_slice)
                .collect(),
            breaks,
            taken: Arc::default(),
        }
    }
}

impl Body for Chunks {
    type Data = Bytes;
    type Error = String;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _context: &mut TaskContext<'_>,
    ) -> Poll<Option<Result<hyper::body::Frame<Bytes>, String>>> {
        Poll::Ready(match self.left.pop_front() {
            Some(chunk) => {
                self.taken.fetch_add(chunk.len() as u64, Ordering::Relaxed);
                Some(Ok(hyper::body::Frame::data(chunk)))
            }
            None if self.breaks => Some(Err("the line dropped".to_string())),
            None => None,
        })
    }
}

/// Serves `file` over the listed connections in turn.
pub(crate) struct Line {
    file: Vec<u8>,
    connections: Mutex<VecDeque<Connection>>,
    asked_from: Mutex<Vec<u64>>,
    /// Each part that was asked for: where it starts and how long it is.
    asked_parts: Mutex<Vec<(u64, u64)>>,
    taken: Arc<AtomicU64>,
}

impl Line {
    pub(crate) fn new(file: Vec<u8>, connections: impl IntoIterator<Item = Connection>) -> Self {
        Self {
            file,
            connections: Mutex::new(connections.into_iter().collect()),
            asked_from: Mutex::new(Vec::new()),
            asked_parts: Mutex::new(Vec::new()),
            taken: Arc::default(),
        }
    }

    pub(crate) fn asked_parts(&self) -> Vec<(u64, u64)> {
        self.asked_parts.lock().unwrap().clone()
    }

    /// The bytes that left this line over all its connections.
    pub(crate) fn taken_bytes(&self) -> u64 {
        self.taken.load(Ordering::Relaxed)
    }

    /// What the next connection does with bytes `start` to `end` of the
    /// file.
    fn answer(&self, start: usize, end: usize) -> Result<RangeAnswer<Chunks>, PullError> {
        let connection = self.connections.lock().unwrap().pop_front();
        let (starts_at, end, breaks, is_part) = match connection.expect("one connection too many") {
            Connection::BreaksAfter(bytes) => (start, start + bytes, true, true),
            Connection::IgnoresTheRange => (0, self.file.len(), false, false),
            Connection::Whole => (start, end, false, true),
            Connection::Refuses => {
                return Err(PullError::Connection {
                    host: "o".to_string(),
                    reason: "refused".to_string(),
                });
            }
        };
        Ok(RangeAnswer {
            starts_at: starts_at as u64,
            is_part,
            body: Chunks {
                taken: Arc::clone(&self.taken),
                ..Chunks::of(
                    &self.file[starts_at..end.min(self.file.len())],
                    CHUNK_BYTES,
                    breaks,
                )
            },
        })
    }

    pub(crate) fn asked_from(&self) -> Vec<u64> {
        self.asked_from.lock().unwrap().clone()
    }
}

impl RangeSource for Line {
    type Body = Chunks;

    async fn open(&self, _: &PinnedFile, from: u64) -> Result<RangeAnswer<Chunks>, PullError> {
        self.asked_from.lock().unwrap().push(from);
        let answer = self.answer(usize::try_from(from).unwrap(), self.file.len())?;
        // An answer that goes to the file's end is no part of it.
        Ok(RangeAnswer {
            is_part: false,
            ..answer
        })
    }

    async fn open_part(
        &self,
        _: &PinnedFile,
        from: u64,
        bytes: u64,
    ) -> Result<RangeAnswer<Chunks>, PullError> {
        self.asked_parts.lock().unwrap().push((from, bytes));
        let start = usize::try_from(from).unwrap();
        self.answer(start, start + usize::try_from(bytes).unwrap())
    }
}

#[derive(Default)]
pub(crate) struct Told {
    pub(crate) last: u64,
    pub(crate) interruptions: Vec<u64>,
}

impl Progress for Told {
    fn advanced(&mut self, received: u64, _total: u64) {
        self.last = received;
    }

    fn interrupted(&mut self, _error: &PullError, wait: Duration) {
        self.interruptions.push(wait.as_secs());
    }
}

/// A GGUF file a few chunks long, whose tensors start with other bytes than
/// zero so that a wrong range shows.
fn model_file() -> Vec<u8> {
    let mut file = gguf(None, &["a", "b"]);
    let tail = (0..CHUNK_BYTES as u32 * 3).flat_map(u32::to_le_bytes);
    file.extend(tail);
    file
}

async fn fetch(line: &Line, staging: &Path, told: &mut Told) -> Result<PathBuf, PullError> {
    let pinned = pinned_as(&line.file);
    fetch_file(line, &Target::whole(&pinned), staging, told)
        .await
        .map(|fetched| fetched.path)
}

fn partial_of(line: &Line, staging: &Path) -> PathBuf {
    staging.join(format!("{}.partial", pinned_as(&line.file).sha256))
}

/// PFR-5: the connection is opened again from the byte reached.
#[tokio::test(start_paused = true)]
async fn a_dropped_connection_goes_on_from_the_byte_reached() {
    let staging = tempfile::tempdir().unwrap();
    let line = Line::new(
        model_file(),
        [
            Connection::BreaksAfter(100_000),
            Connection::Refuses,
            Connection::BreaksAfter(50_000),
            Connection::Whole,
        ],
    );
    let mut told = Told::default();
    let path = fetch(&line, staging.path(), &mut told).await.unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), line.file);
    assert_eq!(line.asked_from(), [0, 100_000, 100_000, 150_000]);
    assert_eq!(told.interruptions, [1, 2, 1]);
    assert_eq!(told.last, line.file.len() as u64);
    assert!(!partial_of(&line, staging.path()).exists());
}

/// PFR-5 and PFR-6: a dead line ends the pull, and the next pull asks only
/// for what is missing.
#[tokio::test(start_paused = true)]
async fn a_pull_goes_on_where_the_last_one_ended() {
    let staging = tempfile::tempdir().unwrap();
    let first = std::iter::once(Connection::BreaksAfter(100_000));
    let line = Line::new(
        model_file(),
        first.chain((0..MAX_IDLE_ATTEMPTS).map(|_| Connection::Refuses)),
    );
    let mut told = Told::default();
    let error = fetch(&line, staging.path(), &mut told).await.unwrap_err();
    assert!(matches!(error, PullError::Connection { .. }), "{error}");
    assert_eq!(told.interruptions, [1, 2, 4, 8, 16]);
    let partial = partial_of(&line, staging.path());
    assert_eq!(std::fs::metadata(&partial).unwrap().len(), 100_000);

    line.connections
        .lock()
        .unwrap()
        .push_back(Connection::Whole);
    let path = fetch(&line, staging.path(), &mut told).await.unwrap();
    assert_eq!(std::fs::read(path).unwrap(), line.file);
    assert_eq!(line.asked_from().last(), Some(&100_000));
}

/// A machine that is offline from the start is told so at once.
#[tokio::test(start_paused = true)]
async fn a_line_that_never_brought_a_byte_is_not_waited_for() {
    let staging = tempfile::tempdir().unwrap();
    let line = Line::new(model_file(), [Connection::Refuses]);
    let mut told = Told::default();
    fetch(&line, staging.path(), &mut told).await.unwrap_err();
    assert!(told.interruptions.is_empty());
}

/// PFR-5: a server that does not give the range is read from the start.
#[tokio::test(start_paused = true)]
async fn an_ignored_range_starts_the_file_over() {
    let staging = tempfile::tempdir().unwrap();
    let line = Line::new(
        model_file(),
        [
            Connection::BreaksAfter(100_000),
            Connection::IgnoresTheRange,
        ],
    );
    let path = fetch(&line, staging.path(), &mut Told::default())
        .await
        .unwrap();
    assert_eq!(std::fs::read(path).unwrap(), line.file);
}

/// PFR-6: a damaged start is refused by the whole file's digest and never
/// continued again.
#[tokio::test]
async fn a_damaged_unfinished_file_is_refused_and_removed() {
    let staging = tempfile::tempdir().unwrap();
    let line = Line::new(model_file(), [Connection::Whole, Connection::Whole]);
    let partial = partial_of(&line, staging.path());
    std::fs::write(&partial, vec![7u8; 1000]).unwrap();
    let error = fetch(&line, staging.path(), &mut Told::default())
        .await
        .unwrap_err();
    assert!(matches!(error, PullError::Digest { .. }), "{error}");
    assert!(!partial.exists());
    fetch(&line, staging.path(), &mut Told::default())
        .await
        .unwrap();
    assert_eq!(line.asked_from(), [1000, 0]);
}

/// PFR-7: the second of two pulls of one file is refused and harms nothing.
#[tokio::test]
async fn one_unfinished_file_has_one_writer() {
    let staging = tempfile::tempdir().unwrap();
    let line = Line::new(model_file(), [Connection::Whole]);
    let pinned = pinned_as(&line.file);
    let target = Target::whole(&pinned);
    let first = Unfinished::open(staging.path(), &target).await.unwrap();
    let error = fetch(&line, staging.path(), &mut Told::default())
        .await
        .unwrap_err();
    assert!(matches!(error, PullError::UnderWay(_)), "{error}");
    assert!(first.path.exists());
    drop(first);
    fetch(&line, staging.path(), &mut Told::default())
        .await
        .unwrap();
}

/// PFR-8, for a new file and for one an older release left.
#[cfg(unix)]
#[tokio::test]
async fn an_unfinished_file_is_its_owners_alone() {
    use std::os::unix::fs::PermissionsExt;
    let staging = tempfile::tempdir().unwrap();
    let pinned = pinned_as(&model_file());
    let target = Target::whole(&pinned);
    for _ in 0..2 {
        let unfinished = Unfinished::open(staging.path(), &target).await.unwrap();
        let mode = || std::fs::metadata(&unfinished.path).unwrap().permissions();
        assert_eq!(mode().mode() & 0o777, 0o600);
        std::fs::set_permissions(&unfinished.path, PermissionsExt::from_mode(0o664)).unwrap();
    }
}

/// PFR-6: a finished file that was not handed on is used as it is, and one
/// that changed since is fetched again.
#[tokio::test]
async fn a_finished_file_is_hashed_and_used_again() {
    let staging = tempfile::tempdir().unwrap();
    let line = Line::new(model_file(), [Connection::Whole, Connection::Whole]);
    let path = fetch(&line, staging.path(), &mut Told::default())
        .await
        .unwrap();
    let mut told = Told::default();
    assert_eq!(fetch(&line, staging.path(), &mut told).await.unwrap(), path);
    assert_eq!(told.last, line.file.len() as u64);
    assert_eq!(line.asked_from(), [0]);

    let mut changed = line.file.clone();
    *changed.last_mut().unwrap() ^= 1;
    std::fs::write(&path, changed).unwrap();
    fetch(&line, staging.path(), &mut Told::default())
        .await
        .unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), line.file);
    assert_eq!(line.asked_from(), [0, 0]);
}

/// What a pull leaves out it leaves nowhere, unless another pull is at it.
#[test]
fn what_is_discarded_leaves_nothing_but_another_pulls_file() {
    let staging = tempfile::tempdir().unwrap();
    let pinned = pinned_as(b"a drafter");
    let [partial, checked] = ["partial", "gguf"]
        .map(|ending| staging.path().join(format!("{}.{ending}", pinned.sha256)));
    let other = staging.path().join("other.gguf");
    for path in [&partial, &checked, &other] {
        std::fs::write(path, b"bytes").unwrap();
    }
    let under_way = std::fs::File::open(&partial).unwrap();
    under_way.lock().unwrap();
    discard(&pinned, staging.path()).unwrap();
    assert!(partial.exists() && !checked.exists());
    drop(under_way);
    discard(&pinned, staging.path()).unwrap();
    assert!(!partial.exists() && other.exists());
    discard(&pinned, staging.path()).unwrap();
}
