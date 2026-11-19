use aws_lc_rs::digest::{Context, SHA256};
use bytes::Bytes;
use tokio::sync::mpsc::Sender;
use tokio::sync::mpsc::error::TrySendError;

/// What the service knows of one file answer or live stream while it
/// streams (specs/0038, VSA-1 and VSA-2; specs/0043, LIV-2). Every check
/// here is one the worker can break only by breaking the protocol, so each
/// error ends the worker.
pub(crate) struct StreamState {
    /// The file's declared size, or none for a live stream, which has no
    /// size and no digest and passes each piece on at once.
    declared: Option<u64>,
    received: u64,
    credit: u64,
    hasher: Context,
    /// The last piece, held back until the digest is checked, so a caller
    /// never receives a whole body whose bytes the worker changed.
    held: Option<Bytes>,
    /// Gone once the caller left, the stream was cancelled or it failed;
    /// pieces still in flight under credit are then checked and dropped.
    queue: Option<Sender<Bytes>>,
}

impl StreamState {
    pub(crate) fn new(declared: u64, queue: Sender<Bytes>) -> Self {
        Self::with_size(Some(declared), queue)
    }

    pub(crate) fn live(queue: Sender<Bytes>) -> Self {
        Self::with_size(None, queue)
    }

    fn with_size(declared: Option<u64>, queue: Sender<Bytes>) -> Self {
        Self {
            declared,
            received: 0,
            credit: 0,
            hasher: Context::new(&SHA256),
            held: None,
            queue: Some(queue),
        }
    }

    pub(crate) fn grant(&mut self, pieces: u32) {
        self.credit += u64::from(pieces);
    }

    pub(crate) fn cancel(&mut self) {
        self.queue = None;
        self.held = None;
    }

    pub(crate) fn piece(&mut self, piece: Vec<u8>, piece_bound: u64) -> Result<(), String> {
        let length = piece.len() as u64;
        if self.credit == 0 {
            return Err("a piece without credit".to_string());
        }
        if length == 0 || length > piece_bound {
            return Err(format!(
                "a piece of {length} bytes, outside 1 to {piece_bound}"
            ));
        }
        if let Some(declared) = self.declared
            && self.received + length > declared
        {
            return Err(format!(
                "pieces beyond the declared size of {declared} bytes"
            ));
        }
        self.credit -= 1;
        self.received += length;
        if self.declared.is_some() {
            self.hasher.update(&piece);
        }
        let Some(queue) = &self.queue else {
            return Ok(());
        };
        let piece = Bytes::from(piece);
        if self.declared == Some(self.received) {
            self.held = Some(piece);
            return Ok(());
        }
        match queue.try_send(piece) {
            Ok(()) => Ok(()),
            Err(TrySendError::Closed(_)) => {
                self.cancel();
                Ok(())
            }
            Err(TrySendError::Full(_)) => Err("more pieces queued than credit allows".to_string()),
        }
    }

    /// The stream's last message. A digest must match the bytes declared and
    /// sent; no digest means the worker stopped the stream, which fails it
    /// for the caller without being a violation.
    pub(crate) fn end(mut self, sha256: Option<&str>) -> Result<(), String> {
        let Some(declared) = self.declared else {
            return Err("a file end for a live stream".to_string());
        };
        let Some(stated) = sha256 else {
            return Ok(());
        };
        if self.received != declared {
            return Err(format!(
                "the stream ended at {} of {declared} declared bytes",
                self.received
            ));
        }
        let digest = self.hasher.finish();
        let computed: String = digest
            .as_ref()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        if stated != computed {
            return Err("the stream's digest does not match its bytes".to_string());
        }
        if let (Some(queue), Some(held)) = (self.queue.take(), self.held.take())
            && let Err(TrySendError::Full(_)) = queue.try_send(held)
        {
            return Err("more pieces queued than credit allows".to_string());
        }
        Ok(())
    }
}

impl StreamState {
    /// The end of a live stream: whatever was passed on stands, and the
    /// caller's body ends with it (specs/0043, LIV-2).
    pub(crate) fn end_live(self) -> Result<(), String> {
        match self.declared {
            None => Ok(()),
            Some(_) => Err("a live end for a file stream".to_string()),
        }
    }

    pub(crate) fn is_live(&self) -> bool {
        self.declared.is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::mpsc;

    const BOUND: u64 = 4;

    fn hex(bytes: &[u8]) -> String {
        anet_trust::Sha256Digest::of_bytes(bytes).to_string()
    }

    fn drain(receiver: &mut mpsc::Receiver<Bytes>) -> Vec<u8> {
        let mut bytes = Vec::new();
        while let Ok(piece) = receiver.try_recv() {
            bytes.extend_from_slice(&piece);
        }
        bytes
    }

    #[test]
    fn a_whole_stream_reaches_the_queue_only_after_its_digest() {
        let (sender, mut receiver) = mpsc::channel(4);
        let mut state = StreamState::new(10, sender);
        state.grant(3);
        for piece in [&b"abcd"[..], b"efgh", b"ij"] {
            state.piece(piece.to_vec(), BOUND).unwrap();
        }
        assert_eq!(drain(&mut receiver), b"abcdefgh");
        state.end(Some(&hex(b"abcdefghij"))).unwrap();
        assert_eq!(drain(&mut receiver), b"ij");
        assert!(receiver.try_recv().is_err());
    }

    #[test]
    fn each_violation_is_refused() {
        let fresh = || {
            let (sender, receiver) = mpsc::channel(4);
            (StreamState::new(6, sender), receiver)
        };
        let (mut state, _receiver) = fresh();
        assert!(state.piece(b"ab".to_vec(), BOUND).is_err(), "no credit");

        let (mut state, _receiver) = fresh();
        state.grant(1);
        assert!(
            state.piece(b"abcde".to_vec(), BOUND).is_err(),
            "over the piece bound"
        );
        assert!(state.piece(Vec::new(), BOUND).is_err(), "an empty piece");

        let (mut state, _receiver) = fresh();
        state.grant(2);
        state.piece(b"abcd".to_vec(), BOUND).unwrap();
        assert!(
            state.piece(b"efg".to_vec(), BOUND).is_err(),
            "past the size"
        );

        let (mut state, _receiver) = fresh();
        state.grant(1);
        state.piece(b"abcd".to_vec(), BOUND).unwrap();
        assert!(state.end(Some(&hex(b"abcd"))).is_err(), "ended short");

        let (mut state, mut receiver) = fresh();
        state.grant(2);
        state.piece(b"abcd".to_vec(), BOUND).unwrap();
        state.piece(b"ef".to_vec(), BOUND).unwrap();
        assert!(state.end(Some(&hex(b"abcdeX"))).is_err(), "wrong digest");
        assert_eq!(drain(&mut receiver), b"abcd", "the last piece is withheld");
    }

    #[test]
    fn a_stopped_or_cancelled_stream_fails_without_a_violation() {
        let (sender, mut receiver) = mpsc::channel(4);
        let mut state = StreamState::new(8, sender);
        state.grant(2);
        state.piece(b"abcd".to_vec(), BOUND).unwrap();
        state.end(None).unwrap();
        assert_eq!(drain(&mut receiver), b"abcd");
        assert!(receiver.try_recv().is_err(), "the queue closed short");

        let (sender, mut receiver) = mpsc::channel(4);
        let mut state = StreamState::new(8, sender);
        state.grant(2);
        state.cancel();
        state.piece(b"abcd".to_vec(), BOUND).unwrap();
        state.piece(b"efgh".to_vec(), BOUND).unwrap();
        state.end(Some(&hex(b"abcdefgh"))).unwrap();
        assert!(drain(&mut receiver).is_empty());
    }

    #[test]
    fn a_live_stream_passes_pieces_on_under_credit_and_never_ends_as_a_file() {
        let (sender, mut receiver) = mpsc::channel(4);
        let mut state = StreamState::live(sender);
        assert!(state.piece(b"flv".to_vec(), BOUND).is_err(), "no credit");
        state.grant(2);
        state.piece(b"FLV1".to_vec(), BOUND).unwrap();
        state.piece(b"tag".to_vec(), BOUND).unwrap();
        assert_eq!(drain(&mut receiver), b"FLV1tag", "nothing is held back");
        assert!(state.piece(b"x".to_vec(), BOUND).is_err(), "credit spent");
        state.end_live().unwrap();

        let (sender, _receiver) = mpsc::channel(4);
        assert!(StreamState::live(sender).end(None).is_err());
        let (sender, _receiver) = mpsc::channel(4);
        assert!(StreamState::new(4, sender).end_live().is_err());
    }

    #[test]
    fn an_empty_file_ends_at_once() {
        let (sender, mut receiver) = mpsc::channel(4);
        StreamState::new(0, sender).end(Some(&hex(b""))).unwrap();
        assert!(receiver.try_recv().is_err());
    }
}
