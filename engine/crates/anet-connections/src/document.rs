//! A document in a connected folder: a file whose text has to be taken out of it by a reader
//! (specs/0200, FIL-8, FIL-10, FIL-15 and FIL-18).

use serde::{Deserialize, Serialize};

pub(crate) const MAX_DOCUMENT_BYTES: u64 = 64 * 1024 * 1024;
pub(crate) const MAX_PAGES: usize = 5_000;
pub(crate) const MAX_TEXT_BYTES: usize = 16 * 1024 * 1024;

const PDF_START: &[u8] = b"%PDF-";
/// From this share of a page's letters on, the page counts as written in a
/// script whose words the reader may get wrong (FIL-18: one letter in ten).
const MISREAD_SCRIPT_LETTERS_IN_A_HUNDRED: usize = 10;

/// The formats a document reader knows, each told by how a file begins and
/// never by its name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DocumentKind {
    Pdf,
}

impl DocumentKind {
    /// The kind of the file that begins with `start`, where it is a document.
    pub(crate) fn of_start(start: &[u8]) -> Option<Self> {
        start.starts_with(PDF_START).then_some(Self::Pdf)
    }

    /// What the log calls it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pdf => "pdf",
        }
    }
}

/// Why a document's text is not there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DocumentRefusal {
    NoText,
    Locked,
    Damaged,
    BeyondALimit,
    /// The texts of the site's documents fill the memory kept for them.
    NoRoom,
    ReaderNotStarted,
    /// This system cannot keep the reader from files and sockets.
    NotConfinedHere,
}

impl DocumentRefusal {
    /// The reason as it follows "it" or a count, for a model and for a person.
    pub fn as_words(self) -> &'static str {
        match self {
            Self::NoText => "holds no text, only pictures",
            Self::Locked => "is locked with a password",
            Self::Damaged => "is damaged",
            Self::BeyondALimit => "is beyond what a document may take to read",
            Self::NoRoom => "does not fit in the memory kept for documents",
            Self::ReaderNotStarted => "could not be read, since the reader did not start",
            Self::NotConfinedHere => "is not read on this system, which cannot confine the reader",
        }
    }

    /// What the log calls it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoText => "no_text",
            Self::Locked => "locked",
            Self::Damaged => "damaged",
            Self::BeyondALimit => "beyond_a_limit",
            Self::NoRoom => "no_room",
            Self::ReaderNotStarted => "reader_not_started",
            Self::NotConfinedHere => "not_confined_here",
        }
    }
}

/// What a reader process returns of a document it read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PagesRead {
    /// The text of each page, in the document's order.
    pub(crate) pages: Vec<String>,
    /// Pages the reader could not decode, counted from zero.
    pub(crate) pages_not_read: Vec<usize>,
    /// Whether the reader left out a part of the document it could not
    /// decode.
    pub(crate) has_lost_a_part: bool,
}

/// The pages a passage of a document stands on, counted from one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pages {
    pub first: usize,
    pub last: usize,
}

/// The text of a document as a model reads it, in lines, with the page of
/// every line as the reader gave it.
#[derive(Debug, PartialEq, Eq)]
pub struct DocumentText {
    text: String,
    /// The line each page begins on, counted from zero, and after the last
    /// page the number of lines.
    first_line_of_page: Vec<usize>,
    pages_without_text: Vec<usize>,
    pages_not_read: Vec<usize>,
    pages_in_a_misread_script: Vec<usize>,
    has_lost_a_part: bool,
}

impl DocumentText {
    /// Checks what a reader returned against the limits and lays it out in
    /// lines. A reply beyond a limit or with a zero byte is refused whole.
    pub(crate) fn of(read: PagesRead) -> Result<Self, DocumentRefusal> {
        if read.pages.len() > MAX_PAGES {
            return Err(DocumentRefusal::BeyondALimit);
        }
        let text_bytes: usize = read.pages.iter().map(String::len).sum();
        if text_bytes > MAX_TEXT_BYTES {
            return Err(DocumentRefusal::BeyondALimit);
        }
        let is_form_broken = read.pages.iter().any(|page| page.contains('\0'))
            || !read
                .pages_not_read
                .is_sorted_by(|earlier, later| earlier < later)
            || read
                .pages_not_read
                .last()
                .is_some_and(|&page| page >= read.pages.len());
        if is_form_broken {
            return Err(DocumentRefusal::Damaged);
        }
        let mut text = String::with_capacity(text_bytes + read.pages.len());
        let mut first_line_of_page = Vec::with_capacity(read.pages.len() + 1);
        let mut line_count = 0;
        let mut pages_without_text = Vec::new();
        let mut pages_in_a_misread_script = Vec::new();
        for (index, page) in read.pages.iter().enumerate() {
            first_line_of_page.push(line_count);
            let page = page.trim();
            if page.is_empty() {
                if read.pages_not_read.binary_search(&index).is_err() {
                    pages_without_text.push(index + 1);
                }
                continue;
            }
            if is_in_a_misread_script(page) {
                pages_in_a_misread_script.push(index + 1);
            }
            for line in page.lines() {
                text.push_str(line.trim_end());
                text.push('\n');
                line_count += 1;
            }
        }
        first_line_of_page.push(line_count);
        if line_count == 0 {
            return Err(if read.pages_not_read.is_empty() {
                DocumentRefusal::NoText
            } else {
                DocumentRefusal::Damaged
            });
        }
        Ok(Self {
            text,
            first_line_of_page,
            pages_without_text,
            pages_not_read: read.pages_not_read.iter().map(|page| page + 1).collect(),
            pages_in_a_misread_script,
            has_lost_a_part: read.has_lost_a_part,
        })
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    /// The bytes this text takes of the memory kept for documents.
    pub(crate) fn kept_bytes(&self) -> usize {
        self.text.len() + self.first_line_of_page.len() * size_of::<usize>()
    }

    /// The pages that hold the lines from `first_line` to `last_line`, both
    /// counted from one.
    pub fn pages_of_lines(&self, first_line: usize, last_line: usize) -> Pages {
        Pages {
            first: self.page_of_line(first_line),
            last: self.page_of_line(last_line.max(first_line)),
        }
    }

    fn page_of_line(&self, line: usize) -> usize {
        let line_from_zero = line.saturating_sub(1);
        let page_count = self.first_line_of_page.len() - 1;
        // The last page that begins at or before the line holds it; pages without lines
        // begin where the next one does and so come before it.
        self.first_line_of_page[..page_count]
            .partition_point(|&first_line| first_line <= line_from_zero)
            .clamp(1, page_count)
    }

    /// What has to be said with the text of these lines, or nothing: the
    /// pages of the document that gave no text, and the pages of these lines
    /// on which words may be wrong (FIL-8, FIL-18).
    pub fn notice(&self, file: &str, first_line: usize, last_line: usize) -> Option<String> {
        let shown = self.pages_of_lines(first_line, last_line);
        let misread: Vec<usize> = self
            .pages_in_a_misread_script
            .iter()
            .copied()
            .filter(|page| (shown.first..=shown.last).contains(page))
            .collect();
        let mut notices = Vec::new();
        if !self.pages_without_text.is_empty() {
            notices.push(format!(
                "{file} holds no text on {}, only pictures.",
                named_pages(&self.pages_without_text)
            ));
        }
        if !self.pages_not_read.is_empty() {
            notices.push(format!(
                "{file} could not be read on {}.",
                named_pages(&self.pages_not_read)
            ));
        }
        if self.has_lost_a_part {
            notices.push(format!(
                "A part of {file} could not be decoded, so its text may be incomplete."
            ));
        }
        if !misread.is_empty() {
            notices.push(format!(
                "Words on {} of {file} may be wrong: the script there is not read reliably.",
                named_pages(&misread)
            ));
        }
        (!notices.is_empty()).then(|| notices.join(" "))
    }
}

/// Whether enough of the letters of `page` are of a script written from right
/// to left, in which the comparison of readers found words misread
/// (specs/0200, FIL-18).
fn is_in_a_misread_script(page: &str) -> bool {
    let mut letters = 0;
    let mut misread = 0;
    for character in page.chars().filter(|character| character.is_alphabetic()) {
        letters += 1;
        let code = u32::from(character);
        let is_misread = (0x0590..=0x08FF).contains(&code)
            || (0xFB1D..=0xFDFF).contains(&code)
            || (0xFE70..=0xFEFF).contains(&code);
        misread += usize::from(is_misread);
    }
    misread * 100 >= letters.max(1) * MISREAD_SCRIPT_LETTERS_IN_A_HUNDRED
}

/// "page 3", "pages 3 to 5" or "pages 2, 4 to 6 and 9", with no more runs
/// named than a notice has room for.
fn named_pages(pages: &[usize]) -> String {
    const MOST_RUNS_NAMED: usize = 12;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &page in pages {
        match runs.last_mut() {
            Some((_, last)) if *last + 1 == page => *last = page,
            _ => runs.push((page, page)),
        }
    }
    let named: Vec<String> = runs
        .iter()
        .take(MOST_RUNS_NAMED)
        .map(|&(first, last)| {
            if first == last {
                first.to_string()
            } else {
                format!("{first} to {last}")
            }
        })
        .collect();
    let word = if pages.len() == 1 { "page" } else { "pages" };
    if runs.len() > MOST_RUNS_NAMED {
        let named_count: usize = runs[..MOST_RUNS_NAMED]
            .iter()
            .map(|(first, last)| last - first + 1)
            .sum();
        return format!(
            "{word} {} and {} more",
            named.join(", "),
            pages.len() - named_count
        );
    }
    match named.split_last() {
        Some((last, before)) if !before.is_empty() => {
            format!("{word} {} and {last}", before.join(", "))
        }
        _ => format!("{word} {}", named.join(", ")),
    }
}

#[cfg(test)]
#[path = "document_tests.rs"]
mod tests;
