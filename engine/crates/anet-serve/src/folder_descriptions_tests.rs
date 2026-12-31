use super::*;
use std::fs;

fn text_of(descriptions: &FolderDescriptions, folder: &Path) -> Option<String> {
    descriptions
        .kept(folder)
        .map(|description| description.text().to_string())
}

/// Waits for a look in the background to change what is kept.
fn wait_until_changed(descriptions: &FolderDescriptions, folder: &Path, from: &Option<String>) {
    let started = Instant::now();
    while text_of(descriptions, folder) == *from {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "no new description"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn a_description_stays_the_same_while_the_folder_changes() {
    let place = tempfile::tempdir().unwrap();
    fs::write(place.path().join("a.txt"), "one").unwrap();
    let descriptions = FolderDescriptions::new();
    assert_eq!(descriptions.kept(place.path()), None);
    descriptions.be_ready_for_a_request(place.path()).unwrap();
    let first = text_of(&descriptions, place.path());
    assert_eq!(
        first.as_deref(),
        Some("It holds 1 file that can be read. At its top is the file a.txt.")
    );
    fs::write(place.path().join("b.txt"), "two").unwrap();
    descriptions.be_ready_for_a_request(place.path()).unwrap();
    assert_eq!(text_of(&descriptions, place.path()), first);

    // A service that starts looks anew.
    let after_a_start = FolderDescriptions::new();
    after_a_start
        .look_in_background(vec![place.path().to_path_buf()])
        .unwrap();
    wait_until_changed(&after_a_start, place.path(), &None);
    assert_eq!(
        text_of(&after_a_start, place.path()).as_deref(),
        Some(
            "It holds 2 files that can be read, most of them .txt files. At its top are the \
             files a.txt and b.txt."
        )
    );
}

#[test]
fn an_old_description_is_given_once_more_and_made_again_for_the_next_request() {
    let place = tempfile::tempdir().unwrap();
    fs::write(place.path().join("a.txt"), "one").unwrap();
    let descriptions = FolderDescriptions::made_again_after(Duration::ZERO);
    descriptions.be_ready_for_a_request(place.path()).unwrap();
    let old = text_of(&descriptions, place.path());
    fs::write(place.path().join("b.txt"), "two").unwrap();
    // Nothing is looked at between two requests.
    assert_eq!(text_of(&descriptions, place.path()), old);
    descriptions.be_ready_for_a_request(place.path()).unwrap();
    wait_until_changed(&descriptions, place.path(), &old);
    assert!(
        text_of(&descriptions, place.path())
            .unwrap()
            .contains("a.txt and b.txt")
    );
}

#[test]
fn a_folder_that_cannot_be_listed_has_no_description() {
    let place = tempfile::tempdir().unwrap();
    let gone = place.path().join("gone");
    let descriptions = FolderDescriptions::new();
    descriptions.be_ready_for_a_request(&gone).unwrap();
    assert_eq!(descriptions.kept(&gone), None);

    // One that was there keeps what it had until it is looked at again.
    let there = place.path().join("there");
    fs::create_dir(&there).unwrap();
    fs::write(there.join("a.txt"), "one").unwrap();
    descriptions.be_ready_for_a_request(&there).unwrap();
    assert!(descriptions.kept(&there).is_some());
    descriptions.keep_only(&BTreeSet::new());
    assert_eq!(descriptions.kept(&there), None);
}
