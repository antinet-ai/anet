use super::*;
use std::collections::BTreeMap;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

struct Place(tempfile::TempDir);

impl Place {
    /// `a.txt` and `inner/b.txt` to change, and `keep.txt` to leave alone.
    fn new() -> Self {
        let place = tempfile::tempdir().unwrap();
        fs::create_dir(place.path().join("inner")).unwrap();
        fs::write(place.path().join("a.txt"), "a before").unwrap();
        fs::write(place.path().join("inner/b.txt"), "b before").unwrap();
        fs::write(place.path().join("keep.txt"), "keep").unwrap();
        Self(place)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.path().join(name)
    }

    fn texts(&self) -> BTreeMap<String, String> {
        let mut texts = BTreeMap::new();
        for (folder, prefix) in [(self.path(""), ""), (self.path("inner"), "inner/")] {
            for entry in fs::read_dir(folder).unwrap() {
                let entry = entry.unwrap();
                if entry.file_type().unwrap().is_file() {
                    let name = entry.file_name().into_string().unwrap();
                    texts.insert(
                        format!("{prefix}{name}"),
                        fs::read_to_string(entry.path()).unwrap(),
                    );
                }
            }
        }
        texts
    }
}

fn change_of(file: &str, before: Option<&str>, after: Option<&str>) -> FileChange {
    FileChange {
        file: file.to_string(),
        before: before.map(str::to_string),
        after: after.map(str::to_string),
    }
}

/// Two files changed and one made.
fn three_files() -> FolderChange {
    FolderChange {
        files: vec![
            change_of("a.txt", Some("a before"), Some("a after")),
            change_of("inner/b.txt", Some("b before"), Some("b after")),
            change_of("new.txt", None, Some("new after")),
        ],
    }
}

fn texts_of(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|&(name, text)| (name.to_string(), text.to_string()))
        .collect()
}

fn before() -> BTreeMap<String, String> {
    texts_of(&[
        ("a.txt", "a before"),
        ("inner/b.txt", "b before"),
        ("keep.txt", "keep"),
    ])
}

fn after() -> BTreeMap<String, String> {
    texts_of(&[
        ("a.txt", "a after"),
        ("inner/b.txt", "b after"),
        ("keep.txt", "keep"),
        ("new.txt", "new after"),
    ])
}

/// Every step of making `change`, in order.
fn steps_of(change: &FolderChange, prepared: impl Fn(&Place)) -> Vec<Step> {
    let place = Place::new();
    prepared(&place);
    let mut steps = Vec::new();
    change
        .make_watched(place.0.path(), "m", &mut |step| steps.push(step))
        .unwrap();
    steps
}

#[test]
fn a_change_is_made_and_taken_back() {
    let place = Place::new();
    three_files().make(place.0.path(), "7").unwrap();
    assert_eq!(place.texts(), after());
    three_files().reversed().make(place.0.path(), "7").unwrap();
    assert_eq!(place.texts(), before());
}

#[test]
fn a_change_whose_file_differs_is_not_made_at_all() {
    for name in ["a.txt", "inner/b.txt", "new.txt"] {
        let place = Place::new();
        fs::write(place.path(name), "someone else").unwrap();
        let expected = place.texts();
        assert_eq!(
            three_files().make(place.0.path(), "7"),
            Err(ChangeFailure::OutOfDate {
                places: vec![name.to_string()],
                kept: Vec::new()
            })
        );
        assert_eq!(place.texts(), expected, "{name}");
    }
}

#[test]
fn a_file_that_became_a_link_is_not_followed() {
    let place = Place::new();
    fs::remove_file(place.path("a.txt")).unwrap();
    fs::write(place.path("target.txt"), "a before").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(place.path("target.txt"), place.path("a.txt")).unwrap();
    three_files().make(place.0.path(), "7").unwrap_err();
    assert_eq!(
        fs::read_to_string(place.path("target.txt")).unwrap(),
        "a before"
    );
}

/// Ends the making at step after step, as a stop of the engine does, and
/// looks at the folder as the next start does.
fn stopped_at_every_step(change: &FolderChange, is_undo: bool) {
    let prepare = |place: &Place| {
        if is_undo {
            three_files().make(place.0.path(), "0").unwrap();
        }
    };
    let (start, end) = if is_undo {
        (after(), before())
    } else {
        (before(), after())
    };
    let steps = steps_of(change, prepare);
    let mut outcomes = Vec::new();
    for (stop_at, stopped_at) in steps.iter().enumerate() {
        let place = Place::new();
        prepare(&place);
        let mut seen = 0;
        catch_unwind(AssertUnwindSafe(|| {
            change.make_watched(place.0.path(), "m", &mut |_| {
                assert!(seen < stop_at, "stopped");
                seen += 1;
            })
        }))
        .unwrap_err();
        let settled = change.settle(place.0.path(), "m");
        let expected = match &settled {
            Settled::Made => &end,
            Settled::NotMade => &start,
            unsettled => panic!("{unsettled:?} at {stopped_at:?}"),
        };
        assert_eq!(&place.texts(), expected, "{stop_at} {stopped_at:?}");
        outcomes.push(settled);
    }
    assert_eq!(outcomes.first(), Some(&Settled::NotMade));
    assert_eq!(outcomes.last(), Some(&Settled::Made));
}

#[test]
fn a_stop_at_any_step_leaves_a_whole_change_or_none() {
    stopped_at_every_step(&three_files(), false);
}

#[test]
fn a_stop_while_taking_back_leaves_a_whole_change_or_none() {
    stopped_at_every_step(&three_files().reversed(), true);
}

/// Another program writes to a file at step after step.
fn written_at_every_step(change: &FolderChange, name: &str, is_undo: bool) {
    let prepare = |place: &Place| {
        if is_undo {
            three_files().make(place.0.path(), "0").unwrap();
        }
    };
    let steps = steps_of(change, prepare);
    for (write_at, written_at) in steps.iter().enumerate() {
        let place = Place::new();
        prepare(&place);
        let mut seen = 0;
        let made = change.make_watched(place.0.path(), "m", &mut |_| {
            if seen == write_at {
                // As an editor saves: a file of its own put over the old one.
                fs::write(place.path("theirs"), "theirs").unwrap();
                fs::rename(place.path("theirs"), place.path(name)).unwrap();
            }
            seen += 1;
        });
        let texts = place.texts();
        assert!(
            texts.values().any(|text| text == "theirs"),
            "{write_at} {written_at:?} {made:?} {texts:?}"
        );
        assert!(
            !texts.keys().any(|name| name.contains(".anet-")),
            "{texts:?}"
        );
        if texts[name] != "theirs" {
            assert!(made.is_err(), "{written_at:?} {texts:?}");
        }
    }
}

#[test]
fn what_another_program_writes_meanwhile_is_never_lost() {
    for name in ["a.txt", "inner/b.txt", "new.txt"] {
        written_at_every_step(&three_files(), name, false);
        written_at_every_step(&three_files().reversed(), name, true);
    }
}

#[test]
fn a_failure_at_the_last_file_takes_the_others_back() {
    let place = Place::new();
    let mut seen = 0;
    let failure = three_files()
        .make_watched(place.0.path(), "m", &mut |step| {
            if step == Step::FileDone {
                seen += 1;
            }
            if seen == 2 && step == Step::NewVersionWritten {
                fs::write(place.path("new.txt"), "theirs").unwrap();
            }
        })
        .unwrap_err();
    assert_eq!(
        failure,
        ChangeFailure::OutOfDate {
            places: vec!["new.txt".to_string()],
            kept: Vec::new()
        }
    );
    let mut expected = before();
    expected.insert("new.txt".to_string(), "theirs".to_string());
    assert_eq!(place.texts(), expected);
}

#[test]
fn a_file_in_neither_state_is_left_alone_after_a_stop() {
    let place = Place::new();
    fs::write(place.path("a.txt"), "a after").unwrap();
    fs::write(place.path("inner/b.txt"), "theirs").unwrap();
    let expected = place.texts();
    let Settled::Mixed(states) = three_files().settle(place.0.path(), "m") else {
        panic!("not mixed");
    };
    let sides: Vec<Side> = states.iter().map(|state| state.side).collect();
    assert_eq!(sides, [Side::After, Side::Neither, Side::Before]);
    assert_eq!(place.texts(), expected);
}

/// The same change made by hand after a stop is whole, and what the stop left
/// is only its beginning.
#[test]
fn what_someone_finished_by_hand_after_a_stop_stays() {
    let place = Place::new();
    fs::write(place.path("a.txt"), "a after").unwrap();
    fs::write(place.path(".anet-m-0"), "a af").unwrap();
    let change = FolderChange {
        files: vec![change_of("a.txt", Some("a before"), Some("a after"))],
    };
    assert_eq!(change.settle(place.0.path(), "m"), Settled::Made);
    let mut expected = before();
    expected.insert("a.txt".to_string(), "a after".to_string());
    assert_eq!(place.texts(), expected);
}

#[test]
fn a_file_that_goes_while_it_is_taken_back_stays_gone() {
    let place = Place::new();
    three_files().make(place.0.path(), "m").unwrap();
    let new_file = place.path("new.txt");
    let is_last = |place: &Place| place.texts()["inner/b.txt"] == "b before";
    let failure = three_files()
        .reversed()
        .make_watched(place.0.path(), "m", &mut |_| {
            if is_last(&place) && new_file.exists() {
                fs::remove_file(&new_file).unwrap();
            }
        })
        .unwrap_err();
    assert!(
        matches!(failure, ChangeFailure::OutOfDate { .. }),
        "{failure:?}"
    );
    assert!(!new_file.exists());
}

#[test]
fn a_folder_that_can_change_is_found_out_without_a_trace() {
    let place = Place::new();
    check_can_change(place.0.path()).unwrap();
    assert_eq!(place.texts(), before());
}

#[cfg(unix)]
#[test]
fn a_changed_file_keeps_its_permissions_and_is_newer() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let place = Place::new();
    let path = place.path("a.txt");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
    let long_ago = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000);
    fs::File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_modified(long_ago)
        .unwrap();
    let before = fs::metadata(&path).unwrap();
    three_files().make(place.0.path(), "7").unwrap();
    let after = fs::metadata(&path).unwrap();
    assert_eq!(
        (before.mode(), before.uid(), before.gid()),
        (after.mode(), after.uid(), after.gid())
    );
    assert!(after.modified().unwrap() > long_ago);
}

#[cfg(target_os = "macos")]
#[test]
fn a_changed_file_keeps_its_access_list_and_attributes() {
    let place = Place::new();
    let path = place.path("a.txt");
    let run = |program: &str, arguments: &[&str]| run_on(&path, program, arguments);
    run("/usr/bin/xattr", &["-w", "org.example.tag", "blue"]);
    run("/bin/chmod", &["+a", "everyone allow read,write"]);
    let list = || {
        let text = run("/bin/ls", &["-le"]);
        text.lines().skip(1).map(str::to_string).collect::<Vec<_>>()
    };
    let before = list();
    assert_eq!(before.len(), 1);
    three_files().make(place.0.path(), "7").unwrap();
    assert_eq!(list(), before);
    assert_eq!(run("/usr/bin/xattr", &["-p", "org.example.tag"]), "blue\n");
}

/// What a folder gives its new files is not for the new version of a file
/// that has it not.
#[cfg(target_os = "macos")]
#[test]
fn a_private_file_stays_private_in_a_folder_that_shares_its_files() {
    use std::os::unix::fs::PermissionsExt;
    let place = Place::new();
    let path = place.path("a.txt");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    let shared = ["+a", "everyone allow read,file_inherit"];
    run_on(place.0.path(), "/bin/chmod", &shared);
    three_files().make(place.0.path(), "7").unwrap();
    let list = run_on(&path, "/bin/ls", &["-le"]);
    assert_eq!(list.lines().count(), 1, "{list}");
    let made = run_on(&place.path("new.txt"), "/bin/ls", &["-le"]);
    assert!(made.contains("everyone inherited allow read"), "{made}");
}

/// Such a file can be written, and neither moved nor removed.
#[cfg(target_os = "macos")]
#[test]
fn a_file_that_may_not_be_moved_is_not_changed_and_leaves_nothing_behind() {
    let place = Place::new();
    run_on(
        &place.path("inner/b.txt"),
        "/bin/chmod",
        &["+a", "everyone deny delete"],
    );
    let failure = three_files().make(place.0.path(), "7").unwrap_err();
    assert!(
        matches!(failure, ChangeFailure::Failed { .. }),
        "{failure:?}"
    );
    assert_eq!(place.texts(), before());
}

#[cfg(target_os = "macos")]
fn run_on(path: &Path, program: &str, arguments: &[&str]) -> String {
    let output = std::process::Command::new(program)
        .args(arguments)
        .arg(path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    String::from_utf8(output.stdout).unwrap()
}
