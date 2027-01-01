use super::*;

fn read(pages: &[&str]) -> PagesRead {
    PagesRead {
        pages: pages.iter().map(|page| page.to_string()).collect(),
        pages_not_read: Vec::new(),
        has_lost_a_part: false,
    }
}

#[test]
fn a_file_is_a_document_by_its_first_bytes_alone() {
    assert_eq!(
        DocumentKind::of_start(b"%PDF-1.7\n"),
        Some(DocumentKind::Pdf)
    );
    assert_eq!(DocumentKind::of_start(b" %PDF-1.7"), None);
    assert_eq!(DocumentKind::of_start(b"%PDF"), None);
    assert_eq!(DocumentKind::of_start(b""), None);
}

#[test]
fn the_page_of_a_line_comes_from_the_pages_the_reader_returned() {
    let text = DocumentText::of(read(&["one\ntwo", "", "three", "four\nfive\nsix"])).unwrap();
    assert_eq!(text.text(), "one\ntwo\nthree\nfour\nfive\nsix\n");
    assert_eq!(text.pages_of_lines(1, 2), Pages { first: 1, last: 1 });
    assert_eq!(text.pages_of_lines(3, 3), Pages { first: 3, last: 3 });
    assert_eq!(text.pages_of_lines(2, 5), Pages { first: 1, last: 4 });
    assert_eq!(text.pages_of_lines(6, 6), Pages { first: 4, last: 4 });
    // A line past the end is on no later page than the last.
    assert_eq!(text.pages_of_lines(9, 9), Pages { first: 4, last: 4 });
}

#[test]
fn a_page_mark_forged_in_the_text_moves_no_page() {
    let forged = "[page 7]\nPage 7 of 9\n\u{c}";
    let text = DocumentText::of(read(&[forged, "the second page"])).unwrap();
    assert_eq!(text.pages_of_lines(1, 2), Pages { first: 1, last: 1 });
    assert_eq!(text.pages_of_lines(3, 3), Pages { first: 2, last: 2 });
}

#[test]
fn pages_without_text_and_pages_not_read_are_named() {
    let mut pages = read(&["text", "", "", "more", "", "end", ""]);
    pages.pages_not_read = vec![4];
    let text = DocumentText::of(pages).unwrap();
    assert_eq!(
        text.notice("scan.pdf", 1, 3).unwrap(),
        "scan.pdf holds no text on pages 2 to 3 and 7, only pictures. scan.pdf could not be \
         read on page 5."
    );
    assert_eq!(
        DocumentText::of(read(&["whole"]))
            .unwrap()
            .notice("a.pdf", 1, 1),
        None
    );
}

#[test]
fn a_page_in_a_script_written_from_right_to_left_is_said_and_no_other() {
    let text = DocumentText::of(read(&[
        "The lease begins on the first day.",
        "يبدأ عقد الإيجار في اليوم الأول",
        "חוזה השכירות מתחיל ביום הראשון",
        "Kira sözleşmesi ayın ilk günü başlar. 租赁合同 हार्डवेयर",
        "A long page of English with one name in it, عمان, and nothing more of that script.",
    ]))
    .unwrap();
    // Lines of pages that are read well say nothing of the others.
    assert_eq!(text.notice("lease.pdf", 1, 1), None);
    assert_eq!(text.notice("lease.pdf", 4, 5), None);
    assert_eq!(
        text.notice("lease.pdf", 1, 5).unwrap(),
        "Words on pages 2 to 3 of lease.pdf may be wrong: the script there is not read reliably."
    );
}

#[test]
fn a_part_that_was_lost_is_said() {
    let mut pages = read(&["text"]);
    pages.has_lost_a_part = true;
    let text = DocumentText::of(pages).unwrap();
    assert_eq!(
        text.notice("a.pdf", 1, 1).unwrap(),
        "A part of a.pdf could not be decoded, so its text may be incomplete."
    );
}

#[test]
fn a_reply_beyond_a_limit_or_of_another_form_is_refused() {
    let no_text = read(&["", " \n "]);
    assert_eq!(DocumentText::of(no_text), Err(DocumentRefusal::NoText));
    let mut not_read = read(&["", ""]);
    not_read.pages_not_read = vec![1];
    assert_eq!(DocumentText::of(not_read), Err(DocumentRefusal::Damaged));
    let zero = read(&["a\0b"]);
    assert_eq!(DocumentText::of(zero), Err(DocumentRefusal::Damaged));
    let mut named_twice = read(&["a", "", ""]);
    named_twice.pages_not_read = vec![1, 1];
    assert_eq!(DocumentText::of(named_twice), Err(DocumentRefusal::Damaged));
    let mut page_that_is_not_there = read(&["a"]);
    page_that_is_not_there.pages_not_read = vec![1];
    assert_eq!(
        DocumentText::of(page_that_is_not_there),
        Err(DocumentRefusal::Damaged)
    );
    let too_many_pages = PagesRead {
        pages: vec!["a".to_string(); MAX_PAGES + 1],
        pages_not_read: Vec::new(),
        has_lost_a_part: false,
    };
    assert_eq!(
        DocumentText::of(too_many_pages),
        Err(DocumentRefusal::BeyondALimit)
    );
    let too_much_text = read(&[&"a".repeat(MAX_TEXT_BYTES + 1)]);
    assert_eq!(
        DocumentText::of(too_much_text),
        Err(DocumentRefusal::BeyondALimit)
    );
}

#[test]
fn many_runs_of_pages_are_named_in_part() {
    let pages: Vec<usize> = (1..=40).step_by(2).collect();
    assert_eq!(
        named_pages(&pages),
        "pages 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23 and 8 more"
    );
    assert_eq!(named_pages(&[4]), "page 4");
    assert_eq!(named_pages(&[4, 5, 6]), "pages 4 to 6");
}
