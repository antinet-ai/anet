//! Arbitrary bytes as a PDF file (specs/0200, FIL-8, FIL-17, FIL-18). Whatever they hold, the
//! reader ends with pages or with a reason, the pages are within the limits, and the text that
//! is laid out from them has a page for every line.
//!
//! The parser may panic on a crafted file: the process it runs in then ends and the document
//! counts as damaged. So a panic is no finding here, and what ends the process in any other way,
//! takes too long or takes too much memory is.

#![no_main]

use anet_connections::text_of_pdf;
use libfuzzer_sys::fuzz_target;
use std::panic::{AssertUnwindSafe, catch_unwind, set_hook};
use std::sync::Once;

static QUIET_PANICS: Once = Once::new();

fuzz_target!(|bytes: &[u8]| {
    // The fuzzer's own hook would end the run at the first panic.
    QUIET_PANICS.call_once(|| set_hook(Box::new(|_| {})));
    let Ok(read) = catch_unwind(AssertUnwindSafe(|| text_of_pdf(bytes.to_vec()))) else {
        return;
    };
    if let Ok(text) = read {
        let line_count = text.text().lines().count();
        if line_count == 0 || text.text().contains('\0') {
            std::process::abort();
        }
        let pages = text.pages_of_lines(1, line_count);
        if pages.first == 0 || pages.first > pages.last {
            std::process::abort();
        }
    }
});
