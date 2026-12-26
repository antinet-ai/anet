//! Models published in raw pieces (specs/0178, WPM-10, WPM-11).

use super::*;
use crate::fetch::tests::{Chunks, Told};
use crate::https::RangeAnswer;
use crate::test_files::{gguf, pinned_as};
use bytes::Bytes;
use std::collections::VecDeque;
use std::sync::Mutex;

const CHUNK_BYTES: usize = 10_000;

/// What the hub does at one request for a piece.
enum Answer {
    /// Drops the line after this many bytes.
    BreaksAfter(usize),
    /// Gives the piece from its start whatever was asked for.
    IgnoresTheRange,
    /// Gives other bytes than were published.
    Wrong,
    /// The same, from the first byte on.
    WrongFromTheStart,
    /// One byte more than was published.
    TooLong,
    TooShort,
}

/// Serves the pieces. A request that has no answer of its own is served as
/// asked.
struct Hub {
    pieces: Vec<Vec<u8>>,
    answers: Mutex<VecDeque<(usize, Answer)>>,
    asked: Mutex<Vec<(usize, u64)>>,
}

impl Hub {
    /// A model of a few chunks cut in three pieces, the first within the
    /// tensors and none at a chunk's end.
    fn new(answers: impl IntoIterator<Item = (usize, Answer)>) -> Self {
        let mut model = gguf(None, &["a", "b"]);
        model.extend((0..30_000u32).flat_map(u32::to_le_bytes));
        let (first, rest) = model.split_at(33_333);
        let (second, third) = rest.split_at(44_444);
        Self {
            pieces: [first, second, third].map(<[u8]>::to_vec).to_vec(),
            answers: Mutex::new(answers.into_iter().collect()),
            asked: Mutex::new(Vec::new()),
        }
    }

    fn pinned(&self) -> Vec<PinnedFile> {
        self.pieces.iter().map(|piece| pinned_as(piece)).collect()
    }

    fn whole(&self) -> Vec<u8> {
        self.pieces.concat()
    }

    fn asked(&self) -> Vec<(usize, u64)> {
        std::mem::take(&mut *self.asked.lock().unwrap())
    }

    async fn join(&self, staging: &Path) -> Result<JoinedModel, PullError> {
        let mut told = Told::default();
        let joined = join_from(self, &self.pinned(), staging, &|_, _| Ok(()), &mut told).await?;
        assert_eq!(told.last, self.whole().len() as u64);
        Ok(joined)
    }

    async fn is_joined(&self, staging: &Path) {
        let joined = self.join(staging).await.unwrap();
        assert_eq!(std::fs::read(&joined.path).unwrap(), self.whole());
        assert_eq!(joined.sha256, pinned_as(&self.whole()).sha256);
        assert_eq!(std::fs::read_dir(staging).unwrap().count(), 1);
    }

    fn kept_bytes(&self, staging: &Path) -> usize {
        let partial = staging.join(format!("{}.partial", crate::joined_key(&self.pinned())));
        std::fs::read(partial).unwrap().len()
    }
}

impl RangeSource for Hub {
    type Body = Chunks;

    async fn open(&self, pinned: &PinnedFile, from: u64) -> Result<RangeAnswer<Chunks>, PullError> {
        let index = self
            .pieces
            .iter()
            .position(|piece| pinned_as(piece).sha256 == pinned.sha256)
            .unwrap();
        self.asked.lock().unwrap().push((index, from));
        let mut piece = self.pieces[index].clone();
        let mut start = usize::try_from(from).unwrap();
        let mut breaks = false;
        let mut answers = self.answers.lock().unwrap();
        if answers.front().is_some_and(|(asked, _)| *asked == index) {
            match answers.pop_front().unwrap().1 {
                Answer::BreaksAfter(bytes) => {
                    piece.truncate(start + bytes);
                    breaks = true;
                }
                Answer::IgnoresTheRange => start = 0,
                Answer::Wrong => *piece.last_mut().unwrap() ^= 1,
                Answer::WrongFromTheStart => piece[0] ^= 1,
                Answer::TooLong => piece.push(0),
                Answer::TooShort => {
                    piece.pop();
                }
            }
        }
        Ok(RangeAnswer {
            starts_at: start as u64,
            body: Chunks {
                left: piece[start..]
                    .chunks(CHUNK_BYTES)
                    .map(Bytes::copy_from_slice)
                    .collect(),
                breaks,
            },
        })
    }
}

#[tokio::test]
async fn pieces_become_the_one_file_they_were_cut_from() {
    let staging = tempfile::tempdir().unwrap();
    let hub = Hub::new([]);
    hub.is_joined(staging.path()).await;
    assert_eq!(hub.asked(), [(0, 0), (1, 0), (2, 0)]);
    // A finished file that was not handed on is hashed and used again.
    hub.is_joined(staging.path()).await;
    assert!(hub.asked().is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_dropped_line_goes_on_inside_the_piece_it_dropped_in() {
    let staging = tempfile::tempdir().unwrap();
    let hub = Hub::new([
        (1, Answer::BreaksAfter(12_345)),
        (1, Answer::BreaksAfter(1_000)),
        (2, Answer::BreaksAfter(500)),
        (2, Answer::IgnoresTheRange),
    ]);
    hub.is_joined(staging.path()).await;
    let expected = [(0, 0), (1, 0), (1, 12_345), (1, 13_345), (2, 0), (2, 500)];
    assert_eq!(hub.asked(), expected);
}

/// WPM-10: the pull names the wrong piece and keeps those before it, and
/// the next pull asks for nothing else.
#[tokio::test]
async fn a_wrong_piece_costs_itself_alone() {
    for answer in [Answer::Wrong, Answer::TooLong, Answer::TooShort] {
        let staging = tempfile::tempdir().unwrap();
        let hub = Hub::new([(1, answer)]);
        let error = hub.join(staging.path()).await.unwrap_err();
        assert!(matches!(error, PullError::WrongPiece { .. }), "{error}");
        assert_eq!(hub.kept_bytes(staging.path()), hub.pieces[0].len());
        assert_eq!(hub.asked(), [(0, 0), (1, 0)]);
        hub.is_joined(staging.path()).await;
        assert_eq!(hub.asked(), [(1, 0), (2, 0)]);
    }
}

/// WPM-10: a header that cannot be read is the wrong piece's fault, and the
/// pull says so.
#[tokio::test]
async fn a_damaged_header_is_told_as_the_wrong_piece() {
    let staging = tempfile::tempdir().unwrap();
    let hub = Hub::new([(0, Answer::WrongFromTheStart)]);
    let mut told = Told::default();
    let error = join_from(
        &hub,
        &hub.pinned(),
        staging.path(),
        &|_, _| Ok(()),
        &mut told,
    )
    .await
    .unwrap_err();
    assert!(matches!(error, PullError::WrongPiece { .. }), "{error}");
    hub.is_joined(staging.path()).await;
}

/// What an earlier pull left is hashed piece by piece, and a piece that
/// changed since is fetched again.
#[tokio::test]
async fn a_damaged_piece_of_an_earlier_pull_is_fetched_again() {
    let staging = tempfile::tempdir().unwrap();
    let hub = Hub::new([]);
    let partial = staging
        .path()
        .join(format!("{}.partial", crate::joined_key(&hub.pinned())));
    let mut left = [hub.pieces[0].as_slice(), &hub.pieces[1], &[7; 9]].concat();
    left[40_000] ^= 1;
    std::fs::write(&partial, &left).unwrap();
    hub.is_joined(staging.path()).await;
    assert_eq!(hub.asked(), [(1, 0), (2, 0)]);
}

#[tokio::test]
async fn a_joined_model_that_does_not_fit_leaves_nothing() {
    let staging = tempfile::tempdir().unwrap();
    let hub = Hub::new([]);
    let refuses = |header: &GgufHeader, further: u64| {
        assert_eq!((header.tensors.len(), further), (2, 0));
        Err("too large".to_string())
    };
    let mut told = Told::default();
    let error = join_from(&hub, &hub.pinned(), staging.path(), &refuses, &mut told)
        .await
        .unwrap_err();
    assert_eq!(error.to_string(), "too large");
    assert_eq!(std::fs::read_dir(staging.path()).unwrap().count(), 0);
}

/// WPM-11: two models that begin with the same piece are two files.
#[test]
fn a_joined_file_is_known_by_every_piece_in_order() {
    let hub = Hub::new([]);
    let pieces = hub.pinned();
    let mut turned = pieces.clone();
    turned.swap(1, 2);
    let keys = [&pieces[..], &pieces[..2], &turned].map(crate::joined_key);
    assert!(keys[0] != keys[1] && keys[0] != keys[2]);
    assert_eq!(keys[0], crate::joined_key(&pieces));
}
