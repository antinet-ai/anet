//! What the person types (TCH-10, TCH-11) and a piped message (TCH-14).

use std::io::{self, BufRead, Read};

/// The longest line a conversation reads; a longer one is refused whole.
pub const MAX_LINE_BYTES: usize = 1 << 20;
/// The most a piped message may hold.
pub const MAX_PIPED_BYTES: usize = 16 << 20;

#[derive(Debug, PartialEq, Eq)]
pub enum TypedLine {
    Text(String),
    TooLong,
    NotText,
    /// End of input: Ctrl-D, or Ctrl-Z then Enter on Windows.
    Ended,
}

/// Lines from stdin, read one at a time on a thread of their own so that
/// a Ctrl-C can end the wait for one. A line asked for and not yet taken
/// stays asked for, so an interrupted wait never starts a second read.
pub struct TerminalInput {
    ask: std::sync::mpsc::Sender<()>,
    lines: tokio::sync::mpsc::UnboundedReceiver<io::Result<TypedLine>>,
    asked: bool,
}

impl TerminalInput {
    pub fn start() -> io::Result<Self> {
        let (ask, asked_for) = std::sync::mpsc::channel::<()>();
        let (send_line, lines) = tokio::sync::mpsc::unbounded_channel();
        std::thread::Builder::new()
            .name("anet-chat-input".to_string())
            .spawn(move || {
                let stdin = io::stdin();
                while asked_for.recv().is_ok() {
                    let line = read_bounded_line(&mut stdin.lock(), MAX_LINE_BYTES);
                    if send_line.send(line).is_err() {
                        return;
                    }
                }
            })?;
        Ok(Self {
            ask,
            lines,
            asked: false,
        })
    }

    /// Forgets everything typed so far, so that it answers nothing that was
    /// not on the screen yet.
    pub fn forget_typed(&mut self) -> io::Result<()> {
        if self.asked && self.lines.try_recv().is_ok() {
            self.asked = false;
        }
        crate::screen::forget_typed_ahead()
    }

    /// The next line. Safe to cancel: the line then comes on the next call.
    pub async fn next_line(&mut self) -> io::Result<TypedLine> {
        if !self.asked {
            self.ask
                .send(())
                .map_err(|_| io::Error::other("the input reader has stopped"))?;
            self.asked = true;
        }
        let line = self
            .lines
            .recv()
            .await
            .ok_or_else(|| io::Error::other("the input reader has stopped"))?;
        self.asked = false;
        line
    }
}

/// One line without its newline. A line over `limit` bytes is read to its
/// end and refused, so its tail is not taken for the next message.
pub fn read_bounded_line(reader: &mut impl BufRead, limit: usize) -> io::Result<TypedLine> {
    let mut line = Vec::new();
    let mut too_long = false;
    loop {
        let available = match reader.fill_buf() {
            Ok(available) => available,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        if available.is_empty() {
            if line.is_empty() && !too_long {
                return Ok(TypedLine::Ended);
            }
            break;
        }
        let (piece, found_newline) = match available.iter().position(|byte| *byte == b'\n') {
            Some(newline) => (&available[..newline], true),
            None => (available, false),
        };
        if !too_long {
            if line.len() + piece.len() > limit {
                too_long = true;
                line = Vec::new();
            } else {
                line.extend_from_slice(piece);
            }
        }
        let consumed = piece.len() + usize::from(found_newline);
        reader.consume(consumed);
        if found_newline {
            break;
        }
    }
    if too_long {
        return Ok(TypedLine::TooLong);
    }
    if line.last() == Some(&b'\r') {
        line.pop();
    }
    Ok(match String::from_utf8(line) {
        Ok(text) => TypedLine::Text(text),
        Err(_) => TypedLine::NotText,
    })
}

#[derive(Debug, thiserror::Error)]
pub enum PipedMessageError {
    #[error("could not read stdin: {0}")]
    Read(#[source] io::Error),
    #[error("stdin holds more than {} MiB; a message must be smaller", MAX_PIPED_BYTES >> 20)]
    TooLarge,
    #[error("stdin is not UTF-8 text")]
    NotText,
    #[error("stdin held no message to send")]
    Empty,
}

/// All of a piped stdin as one message, without its surrounding blanks.
pub fn read_piped_message(reader: impl Read, limit: usize) -> Result<String, PipedMessageError> {
    let mut bytes = Vec::new();
    let limit_plus_one = u64::try_from(limit).map_or(u64::MAX, |limit| limit.saturating_add(1));
    reader
        .take(limit_plus_one)
        .read_to_end(&mut bytes)
        .map_err(PipedMessageError::Read)?;
    if bytes.len() > limit {
        return Err(PipedMessageError::TooLarge);
    }
    let text = String::from_utf8(bytes).map_err(|_| PipedMessageError::NotText)?;
    let message = text.trim();
    if message.is_empty() {
        return Err(PipedMessageError::Empty);
    }
    Ok(message.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reader that hands out at most `step` bytes a call, as a terminal or
    /// pipe does.
    fn lines(input: &[u8], step: usize, limit: usize) -> Vec<TypedLine> {
        let mut reader = io::BufReader::with_capacity(step, input);
        let mut read = Vec::new();
        loop {
            let line = read_bounded_line(&mut reader, limit).unwrap();
            let ended = line == TypedLine::Ended;
            read.push(line);
            if ended {
                return read;
            }
        }
    }

    #[test]
    fn lines_lose_their_newline_and_input_ends_with_ended() {
        for step in [1, 2, 7, 4096] {
            assert_eq!(
                lines(b"hello\r\n\nlast without newline", step, 64),
                [
                    TypedLine::Text("hello".to_string()),
                    TypedLine::Text(String::new()),
                    TypedLine::Text("last without newline".to_string()),
                    TypedLine::Ended,
                ],
                "step {step}"
            );
        }
    }

    #[test]
    fn a_long_line_is_refused_whole_and_the_next_line_is_read_cleanly() {
        let mut input = vec![b'a'; 100];
        input.extend_from_slice(b"\nnext\n\xff\xfe\n");
        for step in [1, 3, 4096] {
            assert_eq!(
                lines(&input, step, 64),
                [
                    TypedLine::TooLong,
                    TypedLine::Text("next".to_string()),
                    TypedLine::NotText,
                    TypedLine::Ended,
                ],
                "step {step}"
            );
        }
        assert_eq!(
            lines(&[b'a'; 64], 8, 64),
            [TypedLine::Text("a".repeat(64)), TypedLine::Ended]
        );
    }

    #[test]
    fn a_piped_message_is_all_of_stdin_trimmed_and_bounded() {
        assert_eq!(
            read_piped_message(&b"  line one\nline two\n\n"[..], 64).unwrap(),
            "line one\nline two"
        );
        assert!(matches!(
            read_piped_message(&b" \n\t"[..], 64),
            Err(PipedMessageError::Empty)
        ));
        assert!(matches!(
            read_piped_message(&[b'a'; 65][..], 64),
            Err(PipedMessageError::TooLarge)
        ));
        assert_eq!(read_piped_message(&[b'a'; 64][..], 64).unwrap().len(), 64);
        assert!(matches!(
            read_piped_message(&b"\xff"[..], 64),
            Err(PipedMessageError::NotText)
        ));
    }
}
