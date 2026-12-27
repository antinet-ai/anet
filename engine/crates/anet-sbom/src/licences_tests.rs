use super::*;
use std::path::Path;

const APACHE: &[u8] = b"Apache License of anet\n";
const PAGE: &str = "<body><h1>Rust notices</h1></body>";

/// A crate folder under `root` holding `files`, with `licence` in its
/// manifest.
fn package(
    root: &Path,
    name: &str,
    licence: Option<&str>,
    files: &[(&str, &str)],
) -> RegistryCrate {
    let folder = root.join(name);
    std::fs::create_dir_all(&folder).unwrap();
    for (path, text) in files {
        let file = folder.join(path);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, text).unwrap();
    }
    RegistryCrate {
        name: name.to_string(),
        version: "1.0.0".to_string(),
        licence: licence.map(str::to_string),
        licence_file: None,
        folder,
    }
}

fn text_of(crates: Vec<RegistryCrate>) -> String {
    String::from_utf8(document(APACHE, crates, PAGE).unwrap()).unwrap()
}

fn missing(crates: Vec<RegistryCrate>) -> String {
    match document(APACHE, crates, PAGE) {
        Err(error @ LicencesError::TextMissing(_)) => error.to_string(),
        other => panic!("expected a missing text, got {other:?}"),
    }
}

#[test]
fn a_text_two_crates_share_stands_once_with_both_names() {
    let folder = tempfile::tempdir().unwrap();
    let crates = || {
        vec![
            package(
                folder.path(),
                "zeta",
                Some("MIT"),
                &[("LICENSE", "Terms of\n  MIT\n")],
            ),
            package(
                folder.path(),
                "alpha",
                Some("MIT"),
                &[("LICENSE", "Terms  of MIT")],
            ),
            package(folder.path(), "zeta", Some("MIT"), &[]),
        ]
    };
    let text = text_of(crates());
    assert!(text.starts_with("Apache License of anet\n"), "{text}");
    assert!(
        text.contains("Libraries compiled into this release: 2\n"),
        "{text}"
    );
    assert!(
        text.contains("Licence text of: alpha 1.0.0, zeta 1.0.0\n"),
        "{text}"
    );
    assert!(text.contains("Terms  of MIT"), "{text}");
    assert!(!text.contains("Terms of\n"), "{text}");
    assert!(
        text.contains("alpha 1.0.0\n    Licence: MIT\n    Page and source: https://crates.io/crates/alpha/1.0.0\n"),
        "{text}"
    );
    assert!(text.ends_with("Rust notices\n"), "{text}");
    assert_eq!(text, text_of(crates()));
}

#[test]
fn texts_are_found_in_every_folder_and_where_the_manifest_points() {
    let folder = tempfile::tempdir().unwrap();
    let mut found = package(
        folder.path(),
        "alpha",
        None,
        &[
            ("src/inner/COPYING.txt", "terms of the inner library"),
            ("LICENSES/BSD-2-Clause.txt", "terms in the licence folder"),
            ("docs/terms.md", "terms the manifest names"),
            ("src/license.rs", "not a text"),
        ],
    );
    found.licence_file = Some(found.folder.join("docs/terms.md"));
    let text = text_of(vec![found]);
    assert!(text.contains("terms of the inner library"), "{text}");
    assert!(text.contains("terms in the licence folder"), "{text}");
    assert!(text.contains("terms the manifest names"), "{text}");
    assert!(!text.contains("not a text"), "{text}");
}

#[test]
fn a_crate_without_a_text_refers_to_apache_2_only_where_that_is_enough() {
    let folder = tempfile::tempdir().unwrap();
    let text = text_of(vec![package(
        folder.path(),
        "alpha",
        Some("MIT OR Apache-2.0"),
        &[],
    )]);
    assert!(
        text.contains("    Text: Apache-2.0, at the beginning of this file\n"),
        "{text}"
    );
    let named = missing(vec![
        package(folder.path(), "beta", Some("MIT"), &[]),
        package(folder.path(), "gamma", Some("MIT AND Apache-2.0"), &[]),
        package(folder.path(), "delta", None, &[("LICENSE", "terms")]),
    ]);
    assert!(named.contains("beta 1.0.0 (MIT) holds no text"), "{named}");
    assert!(named.contains("gamma 1.0.0"), "{named}");
    assert!(named.contains("delta 1.0.0 states no licence"), "{named}");
}

#[test]
fn a_kept_text_serves_its_exact_version_only() {
    let folder = tempfile::tempdir().unwrap();
    let mut kept = package(folder.path(), "vsimd", Some("MIT"), &[]);
    kept.version = "0.8.0".to_string();
    assert!(text_of(vec![kept.clone()]).contains("Permission is hereby granted"));
    kept.version = "0.8.1".to_string();
    assert!(missing(vec![kept]).contains("vsimd 0.8.1"));
}

#[test]
fn a_page_without_notices_is_refused() {
    assert!(matches!(
        document(APACHE, Vec::new(), "<body></body>"),
        Err(LicencesError::Notices(NoticesError::Empty))
    ));
}
