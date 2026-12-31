//! A streamed answer ends looking exactly like the same answer given whole
//! (specs/0199, TSC-28, TSC-29): 500 answers, recorded and generated, each
//! cut into pieces of every size from one byte up and written to a terminal
//! that keeps what it was sent.

use super::document::draw_whole;
use super::generated::{Random, generated_answer, with_marks_removed};
use super::test_terminal::{Shown, TestTerminal};
use super::tests::{ORANGE, page};
use super::writer::AnswerWriter;
use crate::screen::TerminalSize;
use std::time::{Duration, Instant};

const ANSWERS: usize = 500;
const WIDTHS: [usize; 5] = [40, 60, 80, 100, 132];
const TERMINAL_ROWS: usize = 50;

/// Replies of models as the service sent them, each under a line that
/// starts with `%%%%` and says where it was recorded.
const RECORDED: &str = include_str!("recorded_answers.txt");

fn recorded_answers() -> Vec<String> {
    RECORDED
        .split("%%%%")
        .skip(1)
        .map(|recorded| {
            let (_, answer) = recorded.split_once('\n').expect("a line that names it");
            answer.to_string()
        })
        .collect()
}

/// `answer` in pieces of `bytes` bytes, each ended at a whole character.
fn pieces(answer: &str, bytes: usize) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut from = 0;
    while from < answer.len() {
        let mut to = (from + bytes).min(answer.len());
        while !answer.is_char_boundary(to) {
            to += 1;
        }
        pieces.push(&answer[from..to]);
        from = to;
    }
    pieces
}

struct Streamed {
    screen: Vec<Vec<Shown>>,
    slowest_piece: Duration,
}

/// Writes `answer` piece by piece and checks at each piece that no row
/// above the block being written was written again.
fn streamed(answer: &str, piece_bytes: usize, size: TerminalSize) -> Streamed {
    let mut terminal = TestTerminal::new(size.columns, size.rows);
    let mut writer = AnswerWriter::new(ORANGE, 4, false);
    let mut slowest_piece = Duration::ZERO;
    let mut arrived = 0;
    for piece in pieces(answer, piece_bytes) {
        let settled_before = writer.settled_terminal_rows();
        let mut bytes = Vec::new();
        let began = Instant::now();
        writer.piece(&mut bytes, piece, size).unwrap();
        slowest_piece = slowest_piece.max(began.elapsed());
        arrived += piece.len();
        terminal.write(std::str::from_utf8(&bytes).unwrap());
        if let Some(first_touched) = terminal.take_first_row_touched() {
            assert!(
                first_touched >= settled_before,
                "row {first_touched} was written again though {settled_before} rows were settled, \
                 at byte {arrived} in pieces of {piece_bytes} at {} columns: {answer:?}",
                size.columns
            );
        }
    }
    let mut bytes = Vec::new();
    writer.finish(&mut bytes, size).unwrap();
    terminal.write(std::str::from_utf8(&bytes).unwrap());
    assert_eq!(
        terminal.cursor().1,
        0,
        "the answer ends at the start of a line"
    );
    Streamed {
        screen: terminal.screen(),
        slowest_piece,
    }
}

/// The screen of `answer` given whole: its rows written once, top to
/// bottom.
fn given_whole(answer: &str, size: TerminalSize) -> Vec<Vec<Shown>> {
    let mut terminal = TestTerminal::new(size.columns, size.rows);
    for row in draw_whole(answer, &page(size.columns)) {
        let mut bytes = String::new();
        row.write_from(0, ORANGE, &mut bytes);
        bytes.push('\n');
        terminal.write(&bytes);
    }
    terminal.screen()
}

fn check_every_piece_size(answer: &str, columns: usize) {
    let size = TerminalSize {
        columns,
        rows: TERMINAL_ROWS,
    };
    let whole = given_whole(answer, size);
    for piece_bytes in 1..=answer.len() {
        let in_pieces = streamed(answer, piece_bytes, size).screen;
        if in_pieces != whole {
            let differs = in_pieces
                .iter()
                .zip(&whole)
                .position(|(streamed, whole)| streamed != whole)
                .unwrap_or(in_pieces.len().min(whole.len()));
            panic!(
                "in pieces of {piece_bytes} at {columns} columns row {differs} differs from the \
                 whole answer's: {answer:?}\n  streamed: {:?}\n  whole:    {:?}",
                in_pieces.get(differs),
                whole.get(differs)
            );
        }
    }
}

fn text_of(screen: &[Vec<Shown>]) -> String {
    let lines: Vec<String> = screen
        .iter()
        .map(|line| line.iter().map(|(character, _)| *character).collect())
        .collect();
    lines.join("\n")
}

fn the_500_answers() -> Vec<String> {
    let mut answers = recorded_answers();
    let mut random = Random::new(0x0199_2026_1231);
    while answers.len() < ANSWERS {
        let answer = generated_answer(&mut random);
        answers.push(with_marks_removed(&answer, &mut random));
        answers.push(answer);
    }
    answers.truncate(ANSWERS);
    answers
}

#[test]
fn a_streamed_answer_ends_as_the_whole_answer_whatever_the_pieces() {
    let answers = the_500_answers();
    assert_eq!(answers.len(), ANSWERS);
    let workers = std::thread::available_parallelism().map_or(4, usize::from);
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(answer) = answers.get(index) else {
                        return;
                    };
                    check_every_piece_size(answer, WIDTHS[index % WIDTHS.len()]);
                }
            });
        }
    });
}

/// Reading an answer again at each piece is work that grows with the block
/// being written, so the longest recorded answer is timed in the pieces a
/// model sends: a few characters each. It is run alone, since a timing
/// taken beside the other tests measures them.
#[test]
#[ignore = "a timing: run it alone with -- --ignored"]
fn the_longest_recorded_answer_is_drawn_faster_than_it_arrives() {
    let longest = recorded_answers()
        .into_iter()
        .max_by_key(String::len)
        .expect("a recorded answer");
    let size = TerminalSize {
        columns: 100,
        rows: TERMINAL_ROWS,
    };
    let began = Instant::now();
    let streamed = streamed(&longest, 4, size);
    let pieces = longest.len().div_ceil(4);
    let each = began.elapsed() / u32::try_from(pieces).unwrap();
    println!(
        "{} bytes in {pieces} pieces: {each:?} a piece with this test's own checks, \
         {:?} for the slowest write",
        longest.len(),
        streamed.slowest_piece
    );
    assert!(
        streamed.slowest_piece < Duration::from_millis(50),
        "a piece took {:?}",
        streamed.slowest_piece
    );
}

/// The one exception of TSC-28: a block taller than the terminal. Its rows
/// that have left the screen keep what they showed.
#[test]
fn rows_that_left_the_screen_keep_what_they_showed() {
    let words = "word ".repeat(120);
    let answer = format!("**{words}");
    let size = TerminalSize {
        columns: 40,
        rows: 6,
    };
    let whole = given_whole(&answer, size);
    let in_pieces = streamed(&answer, 7, size).screen;
    assert!(
        whole.len() > 12,
        "taller than the terminal: {}",
        whole.len()
    );
    assert_eq!(in_pieces.len(), whole.len());
    let left_the_screen = whole.len() - size.rows;
    assert!(in_pieces[left_the_screen..] == whole[left_the_screen..]);
    assert!(in_pieces[..left_the_screen] != whole[..left_the_screen]);
    assert!(text_of(&whole).starts_with("    **word"));
    assert!(text_of(&in_pieces).starts_with("    word"));
}
