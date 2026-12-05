use super::header::{BLOCK_BYTES, Header};
use super::*;

fn archive_of(entries: &[(ArchiveEntry, &[u8])]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for (entry, content) in entries {
        bytes.extend_from_slice(&Header::encode(entry).unwrap());
        bytes.extend_from_slice(content);
        let padding = (BLOCK_BYTES - content.len() % BLOCK_BYTES) % BLOCK_BYTES;
        bytes.extend(std::iter::repeat_n(0u8, padding));
    }
    bytes.extend_from_slice(&[0u8; BLOCK_BYTES * 2]);
    bytes
}

fn directory(path: &str) -> (ArchiveEntry, &'static [u8]) {
    (
        ArchiveEntry {
            path: path.to_string(),
            kind: ArchiveKind::Directory,
        },
        b"",
    )
}

fn file(path: &str, content: &'static [u8]) -> (ArchiveEntry, &'static [u8]) {
    (
        ArchiveEntry {
            path: path.to_string(),
            kind: ArchiveKind::File {
                executable: false,
                size: content.len() as u64,
            },
        },
        content,
    )
}

fn link(path: &str, target: &str) -> (ArchiveEntry, &'static [u8]) {
    (
        ArchiveEntry {
            path: path.to_string(),
            kind: ArchiveKind::Link {
                target: target.to_string(),
            },
        },
        b"",
    )
}

fn read(bytes: &[u8]) -> Result<Vec<ArchiveEntry>, VisionArchiveError> {
    read_archive(bytes, |_: &ArchiveEntry, _: &mut dyn Read| {
        Ok::<(), VisionArchiveError>(())
    })
}

fn refusal(bytes: &[u8]) -> String {
    match read(bytes) {
        Err(VisionArchiveError::Refused { reason, .. }) => reason,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

fn valid() -> Vec<(ArchiveEntry, &'static [u8])> {
    vec![
        directory("lib"),
        link("lib/libz.so", "libz.so.1"),
        file("lib/libz.so.1", b"library bytes"),
    ]
}

#[test]
fn a_canonical_archive_is_read_with_its_contents() {
    let bytes = archive_of(&valid());
    let mut contents = Vec::new();
    let entries = read_archive(
        &bytes[..],
        |entry: &ArchiveEntry, content: &mut dyn Read| {
            let mut text = Vec::new();
            content.read_to_end(&mut text).unwrap();
            contents.push((entry.path.clone(), text));
            Ok::<(), VisionArchiveError>(())
        },
    )
    .unwrap();
    assert_eq!(entries.len(), 3);
    assert_eq!(
        contents[2],
        ("lib/libz.so.1".to_string(), b"library bytes".to_vec())
    );
}

#[test]
fn long_paths_use_the_prefix_and_too_long_ones_are_refused() {
    let deep = format!("{}/{}", "d".repeat(120), "f".repeat(90));
    let entry = ArchiveEntry {
        path: deep.clone(),
        kind: ArchiveKind::Directory,
    };
    let block = Header::encode(&entry).unwrap();
    assert_eq!(Header::parse(&block).unwrap().path, deep);
    let too_long = ArchiveEntry {
        path: "x".repeat(300),
        kind: ArchiveKind::Directory,
    };
    assert!(Header::encode(&too_long).is_err());
}

#[test]
fn every_departure_from_the_written_form_is_refused() {
    let base = archive_of(&valid());

    let mut bad_checksum = base.clone();
    bad_checksum[0] ^= 1;
    assert!(refusal(&bad_checksum).contains("checksum"));

    let mut hard_link = archive_of(&[directory("a")]);
    hard_link[156] = b'1';
    let sum: u64 = hard_link[..BLOCK_BYTES]
        .iter()
        .enumerate()
        .map(|(index, byte)| {
            if (148..156).contains(&index) {
                32
            } else {
                u64::from(*byte)
            }
        })
        .sum();
    hard_link[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
    assert!(refusal(&hard_link).contains("type"));

    assert!(refusal(&archive_of(&[directory("a/../b")])).contains(".."));
    assert!(refusal(&archive_of(&[directory("a"), directory("a")])).contains("repeated"));
    assert!(refusal(&archive_of(&[directory("b"), directory("a")])).contains("order"));
    assert!(refusal(&archive_of(&[file("lib/x", b"x")])).contains("directory"));
    assert!(
        refusal(&archive_of(&[
            directory("lib"),
            link("lib/out", "../../etc/passwd")
        ]))
        .contains("leaves")
    );
    assert!(
        refusal(&archive_of(&[
            directory("lib"),
            link("lib/abs", "/etc/passwd")
        ]))
        .contains("absolute")
    );
    assert!(
        refusal(&archive_of(&[
            directory("lib"),
            link("lib/gone", "missing")
        ]))
        .contains("not in the archive")
    );

    let mut trailing = base.clone();
    trailing.push(0);
    assert!(refusal(&trailing).contains("follows"));
    let truncated = &base[..base.len() - BLOCK_BYTES];
    assert!(refusal(truncated).contains("end"));
    let inside = &base[..BLOCK_BYTES * 3 + 4];
    assert!(refusal(inside).contains("ends inside"));

    let mut padding = base.clone();
    padding[BLOCK_BYTES * 3 + 20] = 1;
    assert!(refusal(&padding).contains("padding"));
}

#[test]
fn the_entry_count_is_bounded() {
    let mut entries = Vec::new();
    for index in 0..=MAX_ENTRIES {
        entries.push(directory(&format!("d{index:06}")));
    }
    assert!(refusal(&archive_of(&entries)).contains("entries"));
}

#[test]
fn links_resolve_inside_the_tree_only() {
    assert_eq!(
        resolve_link("lib/libz.so", "libz.so.1").unwrap(),
        "lib/libz.so.1"
    );
    assert_eq!(resolve_link("bin/tool", "../lib/x").unwrap(), "lib/x");
    assert!(resolve_link("bin/tool", "../../x").is_err());
    assert!(resolve_link("tool", "..").is_err());
    assert!(resolve_link("tool", "").is_err());
}

#[cfg(unix)]
mod on_disk {
    use super::super::*;
    use std::os::unix::fs::PermissionsExt;

    fn sample_tree(root: &std::path::Path) {
        std::fs::create_dir_all(root.join("bin")).unwrap();
        std::fs::create_dir_all(root.join("lib/nested")).unwrap();
        std::fs::write(root.join("bin/anet-vision"), b"executable").unwrap();
        std::fs::set_permissions(
            root.join("bin/anet-vision"),
            std::fs::Permissions::from_mode(0o700),
        )
        .unwrap();
        std::fs::write(root.join("lib/libz.so.1"), vec![7u8; 1500]).unwrap();
        std::fs::write(root.join("lib/nested/data"), b"").unwrap();
        std::os::unix::fs::symlink("libz.so.1", root.join("lib/libz.so")).unwrap();
        std::os::unix::fs::symlink("../lib/libz.so.1", root.join("bin/libz")).unwrap();
    }

    #[test]
    fn a_tree_round_trips_and_writes_the_same_bytes_twice() {
        let work = anet_test_support::private_temp_dir();
        let source = work.path().join("install");
        sample_tree(&source);
        let mut first = Vec::new();
        write_archive(&source, &mut first).unwrap();
        let mut second = Vec::new();
        write_archive(&source, &mut second).unwrap();
        assert_eq!(first, second);

        let unpacked = work.path().join("vision");
        let entries = unpack_archive(&first[..], &unpacked).unwrap();
        assert_eq!(entries.len(), 8);
        let mode = |path: &str| {
            std::fs::metadata(unpacked.join(path))
                .unwrap()
                .permissions()
                .mode()
                & 0o777
        };
        assert_eq!(mode("bin/anet-vision"), 0o755);
        assert_eq!(mode("lib/libz.so.1"), 0o644);
        assert_eq!(
            std::fs::read_link(unpacked.join("lib/libz.so"))
                .unwrap()
                .to_str(),
            Some("libz.so.1")
        );
        compare_tree(&first[..], &unpacked).unwrap();

        let mut again = Vec::new();
        write_archive(&unpacked, &mut again).unwrap();
        assert_eq!(first, again);
    }

    /// A named change made to an unpacked tree.
    type TreeChange = (&'static str, fn(&std::path::Path));

    #[test]
    fn every_change_to_the_unpacked_tree_is_found() {
        let work = anet_test_support::private_temp_dir();
        let source = work.path().join("install");
        sample_tree(&source);
        let mut archive = Vec::new();
        write_archive(&source, &mut archive).unwrap();
        let changes: [TreeChange; 5] = [
            ("bytes", |root| {
                std::fs::write(root.join("lib/libz.so.1"), vec![8u8; 1500]).unwrap()
            }),
            ("mode", |root| {
                std::fs::set_permissions(
                    root.join("lib/libz.so.1"),
                    std::fs::Permissions::from_mode(0o755),
                )
                .unwrap()
            }),
            ("link", |root| {
                std::fs::remove_file(root.join("lib/libz.so")).unwrap();
                std::os::unix::fs::symlink("nested/data", root.join("lib/libz.so")).unwrap();
            }),
            ("extra", |root| {
                std::fs::write(root.join("lib/extra.so"), b"x").unwrap()
            }),
            ("missing", |root| {
                std::fs::remove_file(root.join("lib/nested/data")).unwrap()
            }),
        ];
        for (index, (name, change)) in changes.into_iter().enumerate() {
            let unpacked = work.path().join(format!("vision-{index}"));
            unpack_archive(&archive[..], &unpacked).unwrap();
            change(&unpacked);
            let error = compare_tree(&archive[..], &unpacked).unwrap_err();
            assert!(
                matches!(error, VisionArchiveError::Mismatch { .. }),
                "{name}: {error}"
            );
        }
    }

    #[test]
    fn trees_that_cannot_be_archived_are_refused() {
        let work = anet_test_support::private_temp_dir();
        let escaping = work.path().join("escaping");
        std::fs::create_dir(&escaping).unwrap();
        std::os::unix::fs::symlink("../outside", escaping.join("link")).unwrap();
        assert!(write_archive(&escaping, &mut Vec::new()).is_err());

        let absolute = work.path().join("absolute");
        std::fs::create_dir(&absolute).unwrap();
        std::os::unix::fs::symlink("/etc/passwd", absolute.join("link")).unwrap();
        assert!(write_archive(&absolute, &mut Vec::new()).is_err());

        let dangling = work.path().join("dangling");
        std::fs::create_dir(&dangling).unwrap();
        std::os::unix::fs::symlink("missing", dangling.join("link")).unwrap();
        assert!(write_archive(&dangling, &mut Vec::new()).is_err());

        let special = work.path().join("special");
        std::fs::create_dir(&special).unwrap();
        let _socket = std::os::unix::net::UnixListener::bind(special.join("socket")).unwrap();
        assert!(write_archive(&special, &mut Vec::new()).is_err());
    }

    #[test]
    fn a_damaged_archive_unpacks_nothing_past_the_damage() {
        let work = anet_test_support::private_temp_dir();
        let source = work.path().join("install");
        sample_tree(&source);
        let mut archive = Vec::new();
        write_archive(&source, &mut archive).unwrap();
        let cut = &archive[..archive.len() - 1024 - 100];
        assert!(unpack_archive(cut, &work.path().join("vision")).is_err());
    }
}

#[test]
fn the_fuzz_seed_is_a_valid_archive() {
    let seed = include_bytes!("../../fuzz/seeds/vision_archive/small.tar");
    assert_eq!(read(seed).unwrap().len(), 3);
}
