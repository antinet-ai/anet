use super::*;
use crate::fetch::tests::{Connection, Line};
use crate::https::RangeAnswer;
use crate::test_files::{gguf, pinned_as};

const PART: u64 = FIRST_PART_BYTES;

/// A file whose header is far longer than the first part, and what is left
/// of it once everything after the header is cut off: reading further
/// would fail.
fn large_file() -> (Vec<u8>, PinnedFile, GgufHeader) {
    let tensors: Vec<String> = (0..8_000).map(|index| format!("tensor.{index}")).collect();
    let names: Vec<&str> = tensors.iter().map(String::as_str).collect();
    let mut file = gguf(None, &names);
    let pinned = pinned_as(&file);
    let header = anet_gguf::parse(&file).unwrap();
    file.truncate(header.data_offset as usize);
    (file, pinned, header)
}

fn whole_connections(count: usize) -> Vec<Connection> {
    (0..count).map(|_| Connection::Whole).collect()
}

/// FAM-11: a header is fetched by range, in parts that double, so no more
/// than twice its size leaves the server.
#[tokio::test]
async fn a_header_is_read_in_parts_of_at_most_twice_its_size() {
    let (file, pinned, header) = large_file();
    let header_bytes = header.data_offset;
    assert!(header_bytes > 4 * PART);
    let line = Line::new(file, whole_connections(8));
    let read = header_from(&line, &pinned, pinned.size).await.unwrap();
    assert_eq!(read, header);
    let asked = line.asked_parts();
    assert_eq!(
        asked,
        [
            (0, PART),
            (PART, PART),
            (2 * PART, 2 * PART),
            (4 * PART, 4 * PART)
        ]
    );
    assert!(line.asked_from().is_empty(), "the whole file was asked for");
    assert!(
        line.taken_bytes() <= 2 * header_bytes,
        "{} bytes for a header of {header_bytes}",
        line.taken_bytes()
    );
}

#[tokio::test(start_paused = true)]
async fn a_header_whose_line_drops_is_read_again() {
    let (file, pinned, header) = large_file();
    let mut connections = vec![Connection::Whole, Connection::BreaksAfter(100)];
    connections.extend(whole_connections(8));
    let line = Line::new(file, connections);
    let read = header_from(&line, &pinned, pinned.size).await.unwrap();
    assert_eq!(read, header);
    assert_eq!(
        line.asked_parts()[..3],
        [(0, PART), (PART, PART), (0, PART)]
    );
}

/// FAM-11: from a server that gives no ranges the file comes whole, and is
/// let go once its header is there.
#[tokio::test]
async fn a_source_without_ranges_is_read_as_far_as_the_header() {
    let tensors: Vec<String> = (0..8_000).map(|index| format!("tensor.{index}")).collect();
    let names: Vec<&str> = tensors.iter().map(String::as_str).collect();
    let file = gguf(None, &names);
    let header = anet_gguf::parse(&file).unwrap();
    let whole = file.len() as u64;
    assert!(whole > 3 * header.data_offset / 2);
    let pinned = pinned_as(&file);
    let line = Line::new(file, [Connection::IgnoresTheRange]);
    let read = header_from(&line, &pinned, whole).await.unwrap();
    assert_eq!(read, header);
    assert_eq!(line.asked_parts(), [(0, PART)]);
    // One piece of the line's own may arrive beyond a look.
    assert!(
        line.taken_bytes() <= 2 * header.data_offset + PART,
        "{} bytes for a header of {}",
        line.taken_bytes(),
        header.data_offset
    );
    assert!(line.taken_bytes() < whole);
}

/// Several files, each on a line of its own.
struct Shelf(Vec<(PinnedFile, Line)>);

impl Shelf {
    fn of(files: &[Vec<u8>]) -> Self {
        Self(
            files
                .iter()
                .map(|file| {
                    (
                        pinned_as(file),
                        Line::new(file.clone(), whole_connections(4)),
                    )
                })
                .collect(),
        )
    }

    fn files(&self) -> Vec<PinnedFile> {
        self.0.iter().map(|(pinned, _)| pinned.clone()).collect()
    }

    fn line_of(&self, pinned: &PinnedFile) -> &Line {
        let found = self.0.iter().find(|(held, _)| held.sha256 == pinned.sha256);
        &found.expect("a file of the shelf").1
    }
}

impl RangeSource for Shelf {
    type Body = <Line as RangeSource>::Body;

    async fn open(
        &self,
        pinned: &PinnedFile,
        from: u64,
    ) -> Result<RangeAnswer<Self::Body>, PullError> {
        self.line_of(pinned).open(pinned, from).await
    }

    async fn open_part(
        &self,
        pinned: &PinnedFile,
        from: u64,
        bytes: u64,
    ) -> Result<RangeAnswer<Self::Body>, PullError> {
        self.line_of(pinned).open_part(pinned, from, bytes).await
    }
}

/// FAM-11: the headers of all parts of a split model are read, each from
/// its own file and none further than its header.
#[tokio::test]
async fn every_part_of_a_split_model_gives_its_header() {
    let parts = [
        gguf(Some((0, 3, 4)), &["a"]),
        gguf(Some((1, 3, 0)), &["b", "c"]),
        gguf(Some((2, 3, 0)), &["d"]),
    ];
    let shelf = Shelf::of(&parts);
    let headers = headers_from(&shelf, &shelf.files()).await.unwrap();
    let expected: Vec<GgufHeader> = parts
        .iter()
        .map(|part| anet_gguf::parse(part).unwrap())
        .collect();
    assert_eq!(headers, expected);
    for (pinned, line) in &shelf.0 {
        assert_eq!(line.asked_parts(), [(0, PART)], "{}", pinned.sha256);
        assert!(line.asked_from().is_empty());
    }
    anet_gguf::split::merge_split_parts(headers).expect("the parts of one model");
}

/// FAM-11: a model published in raw pieces is judged as the joined file,
/// whose header the first piece holds.
#[tokio::test]
async fn the_first_raw_piece_gives_the_joined_files_header() {
    let (_, _, header) = large_file();
    let tensors: Vec<String> = (0..8_000).map(|index| format!("tensor.{index}")).collect();
    let names: Vec<&str> = tensors.iter().map(String::as_str).collect();
    let whole = gguf(None, &names);
    let first_bytes = header.data_offset as usize + 1_000;
    let pieces = [whole[..first_bytes].to_vec(), whole[first_bytes..].to_vec()];
    let shelf = Shelf(
        pieces
            .iter()
            .map(|piece| {
                (
                    pinned_as(piece),
                    Line::new(piece.clone(), whole_connections(8)),
                )
            })
            .collect(),
    );
    let joined = joined_header_from(&shelf, &shelf.files()).await.unwrap();
    assert_eq!(joined, Some(anet_gguf::parse(&whole).unwrap()));
    assert!(
        shelf.0[1].1.asked_parts().is_empty(),
        "the second piece was read"
    );
    assert!(shelf.0[0].1.taken_bytes() <= 2 * header.data_offset);

    // A first piece that ends before the header does shows none.
    let short = header.data_offset as usize / 2;
    let pieces = [whole[..short].to_vec(), whole[short..].to_vec()];
    let shelf = Shelf(
        pieces
            .iter()
            .map(|piece| {
                (
                    pinned_as(piece),
                    Line::new(piece.clone(), whole_connections(8)),
                )
            })
            .collect(),
    );
    assert_eq!(
        joined_header_from(&shelf, &shelf.files()).await.unwrap(),
        None
    );
    assert!(shelf.0[1].1.asked_parts().is_empty());
}

#[tokio::test]
async fn a_file_that_is_no_model_is_refused() {
    let file = b"not a model".repeat(100);
    let line = Line::new(file.clone(), [Connection::Whole]);
    let refused = header_from(&line, &pinned_as(&file), file.len() as u64).await;
    assert!(matches!(refused, Err(PullError::Header(_))), "{refused:?}");
}
