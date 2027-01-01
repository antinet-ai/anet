//! PDF files in a connected folder, read by a process of their own (specs/0200, FIL-8, FIL-9,
//! FIL-11, FIL-13, FIL-15 and FIL-18). The files are made by `tools/pdf-comparison` in the
//! records: page N of a file with known pages holds the paragraphs "Section 2N-1" and
//! "Section 2N".
#![cfg(any(target_os = "linux", target_os = "macos"))]

use anet_connections::{
    CallError, CallLimits, CallResult, DocumentRefusal, DocumentTexts, DocumentsState, Folder,
    FolderDraft, HelperProgram, ProgramDeaths, Source, StopSignal, TextRoom,
};
use anet_host::EngineBudget;
use serde_json::json;
use std::fs;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tempfile::TempDir;

const READER: &str = env!("CARGO_BIN_EXE_anet-document-reader");

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/documents")
        .join(name)
}

fn budget_of(bytes: u64) -> Arc<EngineBudget> {
    EngineBudget::new(bytes, NonZeroU32::MIN).unwrap()
}

fn reader_at(executable: impl Into<PathBuf>) -> HelperProgram {
    HelperProgram {
        executable: executable.into(),
        arguments: Vec::new(),
    }
}

struct Connected {
    place: TempDir,
    folder: Folder,
    room: Arc<TextRoom>,
}

impl Connected {
    /// A folder that holds the named files, connected with a place for their text.
    fn with(files: &[&str]) -> Self {
        Self::with_reader(files, reader_at(READER), 64 * 1024 * 1024)
    }

    fn with_reader(files: &[&str], reader: HelperProgram, room_bytes: usize) -> Self {
        let place = tempfile::tempdir().unwrap();
        for file in files {
            fs::copy(fixture(file), place.path().join(file)).unwrap();
        }
        let room = TextRoom::within(room_bytes, budget_of(1 << 30));
        let folder = Folder::new(place.path().to_path_buf())
            .reading_documents_with(DocumentTexts::new(reader, Arc::clone(&room)));
        Self {
            place,
            folder,
            room,
        }
    }

    fn read_ahead(&self) -> DocumentsState {
        last_state_of(&self.folder)
    }

    fn search(&self, query: &str) -> CallResult {
        self.folder
            .call("search", &json!({ "query": query }), &limits())
            .unwrap()
    }

    fn read(&self, file: &str) -> Result<CallResult, CallError> {
        self.folder
            .call("read", &json!({ "file": file }), &limits())
    }

    fn refusal_of(&self, file: &str) -> DocumentRefusal {
        match self.read(file) {
            Err(CallError::DocumentNotRead(reason)) => reason,
            other => panic!("{file} was not refused as a document: {other:?}"),
        }
    }
}

/// What a look at the folder says at each step, which reads what waits.
fn states_of(folder: &Folder) -> Vec<DocumentsState> {
    let mut states = Vec::new();
    folder
        .read_documents_ahead(&limits().stop, |state| states.push(state.clone()))
        .unwrap();
    states
}

/// How far the documents are before the look reads any.
fn first_state_of(folder: &Folder) -> DocumentsState {
    let stop = limits().stop;
    let mut first = None;
    let ended = folder.read_documents_ahead(&stop, |state| {
        first.get_or_insert_with(|| state.clone());
        stop.stop();
    });
    assert!(ended.is_ok() || matches!(ended, Err(CallError::Stopped)));
    first.unwrap()
}

fn last_state_of(folder: &Folder) -> DocumentsState {
    states_of(folder).pop().unwrap()
}

fn limits() -> CallLimits {
    CallLimits {
        max_result_bytes: 16 * 1024,
        stop: StopSignal::after(Duration::from_secs(120)),
        deaths: ProgramDeaths::default(),
        passages_not_shown: Vec::new(),
        passages_shown_before: Vec::new(),
    }
}

fn pages_of(result: &CallResult) -> Vec<(usize, usize)> {
    result
        .sources
        .iter()
        .map(|source| match source {
            Source::FileLines {
                first_page: Some(first),
                last_page: Some(last),
                ..
            } => (*first, *last),
            other => panic!("a source without pages: {other:?}"),
        })
        .collect()
}

#[test]
fn a_pdf_is_searched_and_read_with_the_pages_of_what_was_found() {
    for file in ["three-pages.pdf", "three-pages-plain.pdf"] {
        let connected = Connected::with(&[file, "pages-two-and-four-are-pictures.pdf"]);
        assert_eq!(connected.read_ahead().read, 2);

        let found = connected.search("Section 5");
        assert!(found.text.contains("Section 5."), "{}", found.text);
        assert!(
            found.text.starts_with(&format!("{file}, line")),
            "{}",
            found.text
        );
        // A passage may begin with the end of the page before.
        assert_eq!(pages_of(&found)[0].1, 3);

        let whole = connected.read(file).unwrap();
        for section in 1..=6 {
            assert!(whole.text.contains(&format!("Section {section}.")));
        }
        assert_eq!(pages_of(&whole), [(1, 3)]);
        let line_count = whole.text.lines().count();
        let last_lines = connected
            .folder
            .call(
                "read",
                &json!({ "file": file, "first_line": line_count - 1, "last_line": line_count }),
                &limits(),
            )
            .unwrap();
        assert_eq!(pages_of(&last_lines), [(3, 3)]);
        assert!(!last_lines.text.contains("Section 1."));
    }
}

#[test]
fn a_search_does_not_wait_for_a_document_and_says_how_many_wait() {
    let connected = Connected::with(&["three-pages.pdf"]);
    fs::write(
        connected.place.path().join("note.txt"),
        "Section 5 is in the lease.\n",
    )
    .unwrap();
    let before = connected.search("Section 5");
    assert!(before.text.contains("note.txt, line 1"));
    assert!(!before.text.contains("three-pages.pdf, line"));
    assert!(
        before
            .text
            .contains("1 document is not read yet and was not searched"),
        "{}",
        before.text
    );
    let state = first_state_of(&connected.folder);
    assert_eq!((state.read, state.waiting), (0, 1));

    assert_eq!(connected.read_ahead().read, 1);
    let after = connected.search("Section 5");
    assert!(after.text.contains("three-pages.pdf, line"));
    assert!(!after.text.contains("not read yet"));
}

#[test]
fn a_read_of_one_document_waits_for_its_reader() {
    let connected = Connected::with(&["three-pages.pdf"]);
    assert!(
        connected
            .read("three-pages.pdf")
            .unwrap()
            .text
            .contains("Section 1.")
    );
    // What the read took is kept for the searches that follow.
    assert!(
        connected
            .search("Section 2")
            .text
            .contains("three-pages.pdf, line")
    );
}

#[test]
fn documents_without_text_locked_or_damaged_are_left_out_with_the_reason() {
    let connected = Connected::with(&[
        "three-pages.pdf",
        "only-pictures.pdf",
        "locked.pdf",
        "locked-but-opens.pdf",
        "cut-short.pdf",
        "without-its-table.pdf",
        "with-changed-bytes.pdf",
    ]);
    let state = connected.read_ahead();
    assert_eq!(state.read, 2);
    assert_eq!(state.waiting, 0);
    assert_eq!(
        state.left_out,
        [
            (DocumentRefusal::NoText, 1),
            (DocumentRefusal::Locked, 1),
            (DocumentRefusal::Damaged, 3)
        ]
        .into()
    );
    let found = connected.search("Section 3");
    for notice in [
        "1 document was left out: it holds no text, only pictures.",
        "1 document was left out: it is locked with a password.",
        "3 documents were left out: each is damaged.",
    ] {
        assert!(found.text.contains(notice), "{}", found.text);
    }
    assert!(found.text.contains("locked-but-opens.pdf, line"));
    assert_eq!(
        connected.refusal_of("only-pictures.pdf"),
        DocumentRefusal::NoText
    );
    assert_eq!(connected.refusal_of("locked.pdf"), DocumentRefusal::Locked);
    for damaged in [
        "cut-short.pdf",
        "without-its-table.pdf",
        "with-changed-bytes.pdf",
    ] {
        assert_eq!(connected.refusal_of(damaged), DocumentRefusal::Damaged);
    }
    assert_eq!(
        connected.read("locked.pdf").unwrap_err().to_string(),
        "that document is locked with a password"
    );
}

#[test]
fn the_pages_that_are_pictures_are_named_beside_the_text_of_the_others() {
    let connected = Connected::with(&["pages-two-and-four-are-pictures.pdf"]);
    let whole = connected
        .read("pages-two-and-four-are-pictures.pdf")
        .unwrap();
    assert!(whole.text.contains("Section 1.") && whole.text.contains("Section 5."));
    assert!(!whole.text.contains("Section 3."));
    assert!(
        whole.text.ends_with(
            "[pages-two-and-four-are-pictures.pdf holds no text on pages 2 and 4, only pictures.]"
        ),
        "{}",
        whole.text
    );
    let found = connected.search("Section 5");
    assert_eq!(pages_of(&found)[0].1, 3);
    assert!(
        found
            .text
            .contains("holds no text on pages 2 and 4, only pictures")
    );
}

#[test]
fn pages_in_a_script_written_from_right_to_left_are_said_and_no_others() {
    let connected = Connected::with(&[
        "system-ar.pdf",
        "system-he.pdf",
        "system-tr.pdf",
        "system-zh.pdf",
        "second-page-arabic.pdf",
    ]);
    assert_eq!(connected.read_ahead().read, 5);
    for (file, pages) in [
        ("system-ar.pdf", "page 1"),
        ("system-he.pdf", "page 1"),
        ("second-page-arabic.pdf", "page 2"),
    ] {
        let text = connected.read(file).unwrap().text;
        let notice = format!(
            "[Words on {pages} of {file} may be wrong: the script there is not read reliably.]"
        );
        assert!(text.ends_with(&notice), "{text}");
    }
    for file in ["system-tr.pdf", "system-zh.pdf"] {
        let text = connected.read(file).unwrap().text;
        assert!(!text.contains("not read reliably"), "{text}");
    }
    // A word the reader returns as it is written; it returns others with letters out of place.
    let found = connected.search("الخارجية");
    assert!(found.text.contains("not read reliably"), "{}", found.text);
    let turkish = connected.search("Kiracı");
    assert!(turkish.text.contains("system-tr.pdf, line"));
    assert!(
        !turkish.text.contains("not read reliably"),
        "{}",
        turkish.text
    );
}

#[test]
fn the_bytes_of_a_file_decide_its_kind_and_not_its_name() {
    let connected = Connected::with(&["three-pages.pdf"]);
    let place = connected.place.path();
    fs::copy(fixture("three-pages.pdf"), place.join("report.docx")).unwrap();
    fs::copy(fixture("three-pages.pdf"), place.join("notes.txt")).unwrap();
    fs::write(
        place.join("about-the-format.txt"),
        "%PDF-1.7 is how such a file begins.\n",
    )
    .unwrap();
    fs::write(
        place.join("plain.pdf"),
        "A note that is only named like a document.\n",
    )
    .unwrap();

    assert!(
        connected
            .read("report.docx")
            .unwrap()
            .text
            .contains("Section 1.")
    );
    assert!(
        connected
            .read("notes.txt")
            .unwrap()
            .text
            .contains("Section 1.")
    );
    // A file that begins as a document and is none is damaged, and is not read as the text
    // it would pass for.
    assert_eq!(
        connected.refusal_of("about-the-format.txt"),
        DocumentRefusal::Damaged
    );
    assert!(
        connected
            .read("plain.pdf")
            .unwrap()
            .text
            .contains("only named")
    );
    let contents = connected.folder.contents(&limits().stop).unwrap();
    assert_eq!((contents.documents, contents.text_files), (4, 1));
}

#[test]
fn a_document_is_never_changed() {
    let connected = Connected::with(&["three-pages-plain.pdf"]);
    let mut draft = FolderDraft::default();
    let refused = connected.folder.call_preparing(
        "edit",
        &json!({ "file": "three-pages-plain.pdf", "old_text": "Section", "new_text": "Part" }),
        &limits(),
        &mut draft,
    );
    assert_eq!(
        refused.unwrap_err().to_string(),
        "that file may not be changed: a document is read and not changed"
    );
}

#[test]
fn the_text_is_kept_and_a_changed_file_is_read_again() {
    let place_of_reader = tempfile::tempdir().unwrap();
    let reader = place_of_reader.path().join("reader");
    fs::copy(READER, &reader).unwrap();
    let connected = Connected::with_reader(&["three-pages.pdf"], reader_at(&reader), 1 << 20);
    assert_eq!(connected.read_ahead().read, 1);
    assert!(connected.room.used_bytes() > 0);

    // With the reader's program gone, no process can start: what follows comes from memory.
    fs::remove_file(&reader).unwrap();
    assert!(
        connected
            .search("Section 4")
            .text
            .contains("three-pages.pdf, line")
    );
    assert!(
        connected
            .read("three-pages.pdf")
            .unwrap()
            .text
            .contains("Section 6.")
    );
    assert_eq!(connected.read_ahead().read, 1);

    // A file that changed is not answered from what was read of it before.
    let file = connected.place.path().join("three-pages.pdf");
    fs::copy(fixture("three-pages-plain.pdf"), &file).unwrap();
    let found = connected.search("Section 4");
    assert!(!found.text.contains("three-pages.pdf, line"));
    assert!(
        found.text.contains("1 document is not read yet"),
        "{}",
        found.text
    );
    assert_eq!(
        connected.refusal_of("three-pages.pdf"),
        DocumentRefusal::ReaderNotStarted
    );
    assert_eq!(
        connected.read("three-pages.pdf").unwrap_err().to_string(),
        "that document could not be read, since the reader did not start"
    );
}

#[test]
fn each_connection_keeps_its_own_text_within_the_room_of_the_site() {
    let first = Connected::with(&["three-pages.pdf"]);
    let second = Folder::new(first.place.path().to_path_buf()).reading_documents_with(
        DocumentTexts::new(reader_at(READER), Arc::clone(&first.room)),
    );
    assert_eq!(first.read_ahead().read, 1);
    // The second connection to the same folder has read nothing yet.
    let state = first_state_of(&second);
    assert_eq!((state.read, state.waiting), (0, 1));
    let used_by_one = first.room.used_bytes();
    assert_eq!(last_state_of(&second).read, 1);
    assert_eq!(first.room.used_bytes(), 2 * used_by_one);
    drop(second);
    assert_eq!(first.room.used_bytes(), used_by_one);

    // A file that is gone gives its room back at the next look.
    fs::remove_file(first.place.path().join("three-pages.pdf")).unwrap();
    assert_eq!(first.read_ahead().read, 0);
    assert_eq!(first.room.used_bytes(), 0);
}

#[test]
fn a_text_that_does_not_fit_the_room_is_left_out_with_that_reason() {
    let connected = Connected::with_reader(&["three-pages.pdf"], reader_at(READER), 100);
    let state = connected.read_ahead();
    assert_eq!(state.left_out, [(DocumentRefusal::NoRoom, 1)].into());
    assert_eq!(connected.room.used_bytes(), 0);
    assert_eq!(
        connected.refusal_of("three-pages.pdf"),
        DocumentRefusal::NoRoom
    );
}

#[test]
fn a_folder_without_a_place_for_text_reads_no_document_and_says_so() {
    let connected = Connected::with(&["three-pages.pdf"]);
    let bare = Folder::new(connected.place.path().to_path_buf());
    let error = bare
        .call("read", &json!({ "file": "three-pages.pdf" }), &limits())
        .unwrap_err();
    assert!(matches!(
        error,
        CallError::DocumentNotRead(DocumentRefusal::ReaderNotStarted)
    ));
}

#[test]
fn a_text_that_did_not_fit_is_read_once_there_is_room() {
    let first = Connected::with(&["three-pages.pdf"]);
    first.read_ahead();
    let one_text = first.room.used_bytes();
    let first = Connected::with_reader(&["three-pages.pdf"], reader_at(READER), one_text);
    let second = Folder::new(first.place.path().to_path_buf()).reading_documents_with(
        DocumentTexts::new(reader_at(READER), Arc::clone(&first.room)),
    );
    assert_eq!(first.read_ahead().read, 1);
    let state = last_state_of(&second);
    assert_eq!(state.left_out, [(DocumentRefusal::NoRoom, 1)].into());
    fs::remove_file(first.place.path().join("three-pages.pdf")).unwrap();
    first.read_ahead();
    fs::copy(
        fixture("three-pages.pdf"),
        first.place.path().join("three-pages.pdf"),
    )
    .unwrap();
    assert_eq!(last_state_of(&second).read, 1);
}

#[test]
fn the_text_counts_toward_the_memory_budget_of_the_engine() {
    let connected = Connected::with(&["three-pages.pdf"]);
    connected.read_ahead();
    let one_text = connected.room.used_bytes();

    for (budget_bytes, is_read) in [(one_text as u64, true), (one_text as u64 - 1, false)] {
        let budget = budget_of(budget_bytes);
        let room = TextRoom::within(1 << 20, Arc::clone(&budget));
        let folder = Folder::new(connected.place.path().to_path_buf())
            .reading_documents_with(DocumentTexts::new(reader_at(READER), room));
        let state = last_state_of(&folder);
        assert_eq!(state.read == 1, is_read, "{state:?}");
        assert_eq!(
            budget.reserved_bytes(),
            if is_read { budget_bytes } else { 0 }
        );
        drop(folder);
        assert_eq!(budget.reserved_bytes(), 0);
    }
}

#[test]
fn a_folder_and_a_file_whose_names_begin_alike_both_keep_their_text() {
    let connected = Connected::with(&["three-pages.pdf"]);
    let inner = connected.place.path().join("three-pages");
    fs::create_dir(&inner).unwrap();
    fs::copy(fixture("system-tr.pdf"), inner.join("x.pdf")).unwrap();
    assert_eq!(connected.read_ahead().read, 2);
    assert_eq!(connected.read_ahead().read, 2);
    let found = connected.search("Kiracı");
    assert!(
        found.text.contains("three-pages/x.pdf, line"),
        "{}",
        found.text
    );
    assert!(!found.text.contains("not read yet"), "{}", found.text);
}

#[test]
fn a_look_says_how_far_it_is_after_each_document() {
    let connected = Connected::with(&["three-pages.pdf", "locked.pdf", "system-tr.pdf"]);
    let waiting: Vec<usize> = states_of(&connected.folder)
        .iter()
        .map(|state| state.waiting)
        .collect();
    assert_eq!(waiting, [3, 2, 1, 0]);
}
