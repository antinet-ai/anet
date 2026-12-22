use super::*;
use std::fs;
use std::time::Duration;

fn stop() -> StopSignal {
    StopSignal::after(Duration::from_secs(30))
}

#[test]
fn hidden_entries_are_left_out_and_the_rest_is_listed_by_name() {
    let folder = tempfile::tempdir().unwrap();
    fs::create_dir_all(folder.path().join("b/.git")).unwrap();
    for file in ["b/two.txt", "a.txt", ".secret", "b/.git/config"] {
        fs::write(folder.path().join(file), "text").unwrap();
    }
    let files = FolderFiles::open(folder.path()).unwrap();
    let list = files.list(&stop()).unwrap();
    assert_eq!(list.paths, ["a.txt", "b/two.txt"]);
    assert!(list.is_whole);
    for path in [".secret", "b/.git/config"] {
        assert!(matches!(files.read_text(path), Err(CallError::NoSuchFile)));
    }
}

#[test]
fn no_path_leads_out_of_the_folder() {
    let outside = tempfile::tempdir().unwrap();
    fs::write(outside.path().join("key.txt"), "outside").unwrap();
    let folder = outside.path().join("notes");
    fs::create_dir(&folder).unwrap();
    fs::write(folder.join("in.txt"), "inside").unwrap();
    let files = FolderFiles::open(&folder).unwrap();
    assert_eq!(files.read_text("./in.txt").unwrap(), "inside");
    let absolute = outside.path().join("key.txt");
    for path in [
        "../key.txt",
        "..\\key.txt",
        "a/../../key.txt",
        absolute.to_str().unwrap(),
        "",
        "/",
        "in.txt/",
    ] {
        assert!(
            matches!(files.read_text(path), Err(CallError::NoSuchFile)),
            "{path}"
        );
    }
}

#[cfg(unix)]
#[test]
fn links_are_neither_listed_nor_followed() {
    use std::os::unix::fs::symlink;
    let outside = tempfile::tempdir().unwrap();
    fs::write(outside.path().join("key.txt"), "outside").unwrap();
    let folder = tempfile::tempdir().unwrap();
    fs::create_dir(folder.path().join(".hidden")).unwrap();
    fs::write(folder.path().join(".hidden/key.txt"), "hidden").unwrap();
    symlink(outside.path(), folder.path().join("out")).unwrap();
    symlink(
        outside.path().join("key.txt"),
        folder.path().join("key.txt"),
    )
    .unwrap();
    symlink(".hidden", folder.path().join("in")).unwrap();
    let files = FolderFiles::open(folder.path()).unwrap();
    assert!(files.list(&stop()).unwrap().paths.is_empty());
    for path in ["out/key.txt", "key.txt", "in/key.txt"] {
        assert!(files.read_text(path).is_err(), "{path}");
    }
}

/// Swaps a file and a folder with links that lead out, over and over, while
/// they are read.
#[cfg(unix)]
#[test]
fn a_link_swapped_in_during_a_read_leads_nowhere() {
    use std::os::unix::fs::symlink;
    use std::sync::atomic::{AtomicBool, Ordering};
    let outside = tempfile::tempdir().unwrap();
    fs::write(outside.path().join("a.txt"), "outside").unwrap();
    let place = tempfile::tempdir().unwrap();
    let folder = place.path().join("folder");
    fs::create_dir_all(folder.join("inner")).unwrap();
    fs::write(folder.join("inner/a.txt"), "inside").unwrap();
    symlink(outside.path(), place.path().join("link")).unwrap();
    let files = FolderFiles::open(&folder).unwrap();
    let is_done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !is_done.load(Ordering::Relaxed) {
                fs::rename(folder.join("inner"), place.path().join("kept")).unwrap();
                fs::rename(place.path().join("link"), folder.join("inner")).unwrap();
                fs::rename(folder.join("inner"), place.path().join("link")).unwrap();
                fs::rename(place.path().join("kept"), folder.join("inner")).unwrap();
            }
        });
        let mut read_count = 0;
        for _ in 0..20_000 {
            if let Ok(text) = files.read_text("inner/a.txt") {
                assert_eq!(text, "inside");
                read_count += 1;
            }
        }
        is_done.store(true, Ordering::Relaxed);
        assert!(read_count > 0);
    });
}

#[cfg(unix)]
#[test]
fn a_named_pipe_is_no_file_and_does_not_hold_up_the_read() {
    let folder = tempfile::tempdir().unwrap();
    let made = std::process::Command::new("mkfifo")
        .arg(folder.path().join("pipe.txt"))
        .status()
        .unwrap();
    assert!(made.success());
    let files = FolderFiles::open(folder.path()).unwrap();
    assert!(files.list(&stop()).unwrap().paths.is_empty());
    assert!(matches!(
        files.read_text("pipe.txt"),
        Err(CallError::NoSuchFile)
    ));
}

#[test]
fn only_text_of_a_bounded_size_is_read() {
    let folder = tempfile::tempdir().unwrap();
    fs::write(folder.path().join("binary"), b"a\0b").unwrap();
    fs::write(folder.path().join("latin"), b"caf\xe9").unwrap();
    fs::write(folder.path().join("marked"), "\u{feff}text").unwrap();
    let large = fs::File::create(folder.path().join("large")).unwrap();
    large.set_len(MAX_FILE_BYTES + 1).unwrap();
    let files = FolderFiles::open(folder.path()).unwrap();
    assert!(matches!(files.read_text("binary"), Err(CallError::NotText)));
    assert!(matches!(files.read_text("latin"), Err(CallError::NotText)));
    assert_eq!(files.read_text("marked").unwrap(), "text");
    assert!(matches!(
        files.read_text("large"),
        Err(CallError::FileTooLarge { .. })
    ));
}

#[test]
fn a_stopped_call_lists_nothing() {
    let folder = tempfile::tempdir().unwrap();
    let files = FolderFiles::open(folder.path()).unwrap();
    let stopped = stop();
    stopped.clone().stop();
    assert!(matches!(files.list(&stopped), Err(CallError::Stopped)));
    let late = StopSignal::after(Duration::ZERO);
    assert!(matches!(files.list(&late), Err(CallError::TimedOut)));
}
