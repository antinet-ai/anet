//! The text of a PDF file, page by page (specs/0200, FIL-8). This runs in the reader process
//! only.
//!
//! The package that parses the file repairs what it can and reports it. Nothing it repaired is
//! passed on as text: a file whose table of parts it rebuilt, whose end is missing, that breaks a
//! rule of the format, or that names a font or a part of a page it cannot read, is damaged
//! (FIL-18). In the comparison of 2027-01-01 a file cut short gave letters that were not its own
//! without this.

use crate::document::{DocumentRefusal, MAX_PAGES, MAX_TEXT_BYTES, PagesRead};
use pdf_oxide::document::PdfDocument;
use pdf_oxide::error::Error;
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::parser_config::ParserOptions;
use std::collections::BTreeSet;

pub(crate) fn pages_of(document: Vec<u8>) -> Result<PagesRead, DocumentRefusal> {
    let document = PdfDocument::from_bytes(document)
        .map_err(reason_of)?
        .with_parser_options(ParserOptions::strict());
    let page_count = document.page_count().map_err(reason_of)?;
    if page_count > MAX_PAGES {
        return Err(DocumentRefusal::BeyondALimit);
    }
    let mut pages = Vec::with_capacity(page_count);
    let mut text_bytes = 0;
    for page in 0..page_count {
        let text = shown_characters_of(&document.extract_text(page).map_err(reason_of)?);
        text_bytes += text.len();
        if text_bytes > MAX_TEXT_BYTES {
            return Err(DocumentRefusal::BeyondALimit);
        }
        pages.push(text);
    }
    let mut pages_with_a_report = BTreeSet::new();
    let mut has_lost_a_part = false;
    for warning in document.take_structured_warnings() {
        match warning.category {
            WarningCategory::XrefRecovery
            | WarningCategory::EofPremature
            | WarningCategory::FontLoadFailed
            | WarningCategory::SpecViolation => return Err(DocumentRefusal::Damaged),
            // The package stopped reading a page that holds more than it takes.
            WarningCategory::OperatorCapExceeded => return Err(DocumentRefusal::BeyondALimit),
            // A page that is a picture is reported too, and is no fault of the file.
            WarningCategory::NoTextLayer => {}
            WarningCategory::ContentSkipped => has_lost_a_part = true,
            _ => {}
        }
        if warning.category != WarningCategory::NoTextLayer
            && let Some(page) = warning.page
        {
            pages_with_a_report.insert(page);
        }
    }
    // A page that comes back empty with a report was not read; without one it holds no text.
    let pages_not_read = pages_with_a_report
        .into_iter()
        .filter(|&page| pages.get(page).is_some_and(|text| text.trim().is_empty()))
        .collect();
    Ok(PagesRead {
        pages,
        pages_not_read,
        has_lost_a_part,
    })
}

fn reason_of(error: Error) -> DocumentRefusal {
    match error {
        Error::EncryptedPdf => DocumentRefusal::Locked,
        _ => DocumentRefusal::Damaged,
    }
}

/// The text without the characters that show nothing and only steer what
/// displays them. Line ends and tabs stay.
fn shown_characters_of(text: &str) -> String {
    text.chars()
        .filter(|&character| character == '\n' || character == '\t' || !character.is_control())
        .collect()
}

/// What a reader process makes of `document`, for the fuzzer.
#[cfg(fuzzing)]
pub fn text_of_pdf(document: Vec<u8>) -> Result<crate::DocumentText, DocumentRefusal> {
    pages_of(document).and_then(crate::DocumentText::of)
}
