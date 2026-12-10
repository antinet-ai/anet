use super::*;
use anet_trust::sign::{BundleSpec, sign_bundle_directory};
use anet_trust::{ModelRole, SignerKeyPair};

const PLATFORM: Platform = Platform::LinuxX86_64;

struct Signed {
    _workspace: tempfile::TempDir,
    folder: PathBuf,
    keys: SignerKeyPair,
}

fn anchors_of(keys: &SignerKeyPair) -> TrustAnchors {
    anchors_from_keys(&keys.public_keys().unwrap().to_json().unwrap()).unwrap()
}

/// A release folder with the files `names` (each holding its own name)
/// signed as `role` and `kind` by a new key.
fn signed_with(names: &[String], role: &str, kind: BundleKind, version: u64) -> Signed {
    signed_with_contents(names, role, kind, version, "")
}

fn signed_with_contents(
    names: &[String],
    role: &str,
    kind: BundleKind,
    version: u64,
    suffix: &str,
) -> Signed {
    let workspace = anet_test_support::private_temp_dir();
    let folder = workspace.path().join("release");
    std::fs::create_dir(&folder).unwrap();
    for name in names {
        std::fs::write(folder.join(name), format!("contents of {name}{suffix}")).unwrap();
    }
    let keys = SignerKeyPair::generate().unwrap();
    sign_bundle_directory(
        &folder,
        &BundleSpec {
            role: ModelRole::new(role).unwrap(),
            kind,
            version,
            base_bundle: match kind {
                BundleKind::Base => None,
                BundleKind::Adapter => Some(Sha256Digest::of_bytes(b"base")),
            },
            entry: "anet".to_string(),
        },
        &keys,
    )
    .unwrap();
    Signed {
        _workspace: workspace,
        folder,
        keys,
    }
}

fn signed(version: u64) -> Signed {
    let names: Vec<String> = release_files(PLATFORM).into_iter().collect();
    signed_with(&names, "engine-linux-x86-64", BundleKind::Base, version)
}

fn refusal(result: Result<Release, ReleaseError>) -> String {
    match result {
        Err(ReleaseError::NotARelease { reason, .. }) => reason,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn an_empty_key_is_a_development_build_and_a_bad_one_is_refused() {
    assert!(matches!(
        anchors_from_keys(b""),
        Err(ReleaseError::DevelopmentBuild)
    ));
    assert!(matches!(
        anchors_from_keys(b"{}"),
        Err(ReleaseError::EmbeddedKey(_))
    ));
}

#[test]
fn the_embedded_key_parses_when_the_build_carries_one() {
    match release_anchors() {
        Ok(_) | Err(ReleaseError::DevelopmentBuild) => {}
        Err(error) => panic!("the embedded release key does not parse: {error}"),
    }
}

#[test]
fn a_release_lists_its_platforms_files() {
    let linux = release_files(Platform::LinuxX86_64);
    assert!(linux.contains("anet") && linux.contains("anet-typed"));
    assert!(linux.contains("sbom.cdx.json.dsse.json"));
    assert!(linux.contains("libanet_client.so"));
    assert!(linux.contains("anet_client.h") && linux.contains("anet_client.hpp"));
    assert!(linux.contains("anet-host-helper"));
    assert_eq!(linux.len(), 11);
    let windows = release_files(Platform::WindowsX86_64);
    assert!(windows.contains("anet.exe") && windows.contains("anet-audit.exe"));
    assert!(windows.contains("sbom.cdx.json"));
    assert!(windows.contains("anet_client.dll") && windows.contains("anet_client.dll.lib"));
    assert_eq!(windows.len(), 11);
    assert!(!windows.contains("anet-host-helper.exe") && !windows.contains("anet-host-helper"));
    assert!(release_files(Platform::MacosAarch64).contains("libanet_client.dylib"));
    assert_eq!(
        role(Platform::LinuxAarch64, EngineVariant::Cpu),
        "engine-linux-aarch64"
    );
}

#[test]
fn a_signed_release_passes_and_its_files_match() {
    let release = signed(3);
    let checked = check_release(&release.folder, &anchors_of(&release.keys), PLATFORM).unwrap();
    assert_eq!(checked.number, 3);
    assert_eq!(checked.files.len(), release_files(PLATFORM).len());
    verify_files_in_place(&checked).unwrap();
}

#[test]
fn releases_that_are_not_this_machines_are_refused() {
    let release = signed(1);
    let stranger = SignerKeyPair::generate().unwrap();
    let reason = refusal(check_release(
        &release.folder,
        &anchors_of(&stranger),
        PLATFORM,
    ));
    assert!(reason.contains("signer"), "{reason}");
    let reason = refusal(check_release(
        &release.folder,
        &anchors_of(&release.keys),
        Platform::LinuxAarch64,
    ));
    assert!(reason.contains("engine-linux-aarch64"), "{reason}");

    let names: Vec<String> = release_files(PLATFORM).into_iter().collect();
    let adapter = signed_with(&names, "engine-linux-x86-64", BundleKind::Adapter, 1);
    let reason = refusal(check_release(
        &adapter.folder,
        &anchors_of(&adapter.keys),
        PLATFORM,
    ));
    assert!(reason.contains("Adapter"), "{reason}");

    let model = signed_with(&names, "explanation", BundleKind::Base, 1);
    let reason = refusal(check_release(
        &model.folder,
        &anchors_of(&model.keys),
        PLATFORM,
    ));
    assert!(reason.contains("explanation"), "{reason}");
}

#[test]
fn a_release_with_a_file_too_many_or_too_few_is_refused() {
    let mut names: Vec<String> = release_files(PLATFORM).into_iter().collect();
    names.push("extra".to_string());
    let listed_extra = signed_with(&names, "engine-linux-x86-64", BundleKind::Base, 1);
    let reason = refusal(check_release(
        &listed_extra.folder,
        &anchors_of(&listed_extra.keys),
        PLATFORM,
    ));
    assert!(reason.contains("exactly"), "{reason}");

    names.retain(|name| name != "extra" && name != "anet-audit");
    let listed_missing = signed_with(&names, "engine-linux-x86-64", BundleKind::Base, 1);
    let reason = refusal(check_release(
        &listed_missing.folder,
        &anchors_of(&listed_missing.keys),
        PLATFORM,
    ));
    assert!(reason.contains("exactly"), "{reason}");

    let mut without_library: Vec<String> = release_files(PLATFORM).into_iter().collect();
    without_library.retain(|name| name != "libanet_client.so");
    let listed_without_library =
        signed_with(&without_library, "engine-linux-x86-64", BundleKind::Base, 1);
    let reason = refusal(check_release(
        &listed_without_library.folder,
        &anchors_of(&listed_without_library.keys),
        PLATFORM,
    ));
    assert!(reason.contains("exactly"), "{reason}");

    let release = signed(1);
    std::fs::write(release.folder.join("stray"), b"stray").unwrap();
    let reason = refusal(check_release(
        &release.folder,
        &anchors_of(&release.keys),
        PLATFORM,
    ));
    assert!(reason.contains("stray"), "{reason}");
}

#[test]
fn a_changed_byte_is_caught_in_place_and_on_install() {
    let release = signed(1);
    let checked = check_release(&release.folder, &anchors_of(&release.keys), PLATFORM).unwrap();
    std::fs::write(
        release.folder.join("anet-worker"),
        b"contents of anet-workeR",
    )
    .unwrap();
    assert!(matches!(
        verify_files_in_place(&checked),
        Err(ReleaseError::FileMismatch { .. })
    ));
    let prefix = anet_test_support::private_temp_dir();
    assert!(matches!(
        install_release(&checked, prefix.path()),
        Err(ReleaseError::FileMismatch { .. })
    ));
    assert!(!release_folder(prefix.path(), 1).exists());
    assert!(!prefix.path().join("releases/1.partial").exists());
    assert!(ReleaseState::read(prefix.path()).unwrap().is_none());
}

#[cfg(unix)]
#[test]
fn an_install_copies_the_files_with_their_modes() {
    use std::os::unix::fs::PermissionsExt;
    let release = signed(2);
    let checked = check_release(&release.folder, &anchors_of(&release.keys), PLATFORM).unwrap();
    let prefix = anet_test_support::private_temp_dir();
    assert!(install_release(&checked, prefix.path()).unwrap());
    let installed = release_folder(prefix.path(), 2);
    let mode = |name: &str| {
        std::fs::metadata(installed.join(name))
            .unwrap()
            .permissions()
            .mode()
            & 0o777
    };
    assert_eq!(mode("anet"), 0o755);
    assert_eq!(mode("anet-typed"), 0o755);
    assert_eq!(mode("sbom.cdx.json"), 0o644);
    assert_eq!(mode("libanet_client.so"), 0o644);
    assert_eq!(mode("anet_client.h"), 0o644);
    assert_eq!(mode("anet_client.hpp"), 0o644);
    assert_eq!(mode(ENVELOPE_FILE_NAME), 0o644);
    assert_eq!(
        std::fs::read(installed.join(ENVELOPE_FILE_NAME)).unwrap(),
        checked.envelope
    );
    let reinstalled = check_release(&installed, &anchors_of(&release.keys), PLATFORM).unwrap();
    verify_files_in_place(&reinstalled).unwrap();
    assert_eq!(installed_releases(prefix.path()).unwrap(), vec![2]);
}

#[test]
fn older_and_reused_releases_are_refused() {
    let prefix = anet_test_support::private_temp_dir();
    let second = signed(2);
    let second_checked =
        check_release(&second.folder, &anchors_of(&second.keys), PLATFORM).unwrap();
    assert!(install_release(&second_checked, prefix.path()).unwrap());
    assert_eq!(
        ReleaseState::read(prefix.path()).unwrap(),
        Some(ReleaseState {
            highest: 2,
            digest: second_checked.digest
        })
    );
    assert!(!install_release(&second_checked, prefix.path()).unwrap());

    let first = signed(1);
    let first_checked = check_release(&first.folder, &anchors_of(&first.keys), PLATFORM).unwrap();
    assert!(matches!(
        install_release(&first_checked, prefix.path()),
        Err(ReleaseError::Older {
            offered: 1,
            installed: 2
        })
    ));
    let names: Vec<String> = release_files(PLATFORM).into_iter().collect();
    let other_second = signed_with_contents(
        &names,
        "engine-linux-x86-64",
        BundleKind::Base,
        2,
        " rebuilt",
    );
    let other_checked = check_release(
        &other_second.folder,
        &anchors_of(&other_second.keys),
        PLATFORM,
    )
    .unwrap();
    assert!(matches!(
        install_release(&other_checked, prefix.path()),
        Err(ReleaseError::Reused { number: 2, .. })
    ));

    let third = signed(3);
    let third_checked = check_release(&third.folder, &anchors_of(&third.keys), PLATFORM).unwrap();
    assert!(install_release(&third_checked, prefix.path()).unwrap());
    assert_eq!(installed_releases(prefix.path()).unwrap(), vec![2, 3]);

    std::fs::remove_file(prefix.path().join("release-state.json")).unwrap();
    assert!(matches!(
        install_release(&first_checked, prefix.path()),
        Err(ReleaseError::RecordMissing(_))
    ));
}

/// A Linux release carrying `archive` as its vision tier (specs/0036).
#[cfg(unix)]
fn signed_with_vision(role: &str, version: u64, archive: &[u8]) -> Signed {
    let names: Vec<String> = release_files(PLATFORM).into_iter().collect();
    let release = signed_with(&names, role, BundleKind::Base, version);
    std::fs::write(release.folder.join(VISION_ARCHIVE), archive).unwrap();
    std::fs::remove_file(release.folder.join(ENVELOPE_FILE_NAME)).unwrap();
    sign_bundle_directory(
        &release.folder,
        &BundleSpec {
            role: ModelRole::new(role).unwrap(),
            kind: BundleKind::Base,
            version,
            base_bundle: None,
            entry: "anet".to_string(),
        },
        &release.keys,
    )
    .unwrap();
    release
}

#[cfg(unix)]
fn vision_archive() -> Vec<u8> {
    let tree = anet_test_support::private_temp_dir();
    std::fs::create_dir_all(tree.path().join("bin")).unwrap();
    std::fs::create_dir_all(tree.path().join("lib")).unwrap();
    std::fs::write(tree.path().join("bin/anet-vision"), b"worker").unwrap();
    std::fs::set_permissions(
        tree.path().join("bin/anet-vision"),
        std::os::unix::fs::PermissionsExt::from_mode(0o755),
    )
    .unwrap();
    std::fs::write(tree.path().join("lib/libz.so.1"), b"library").unwrap();
    std::os::unix::fs::symlink("libz.so.1", tree.path().join("lib/libz.so")).unwrap();
    let mut archive = Vec::new();
    anet_trust::vision_archive::write_archive(tree.path(), &mut archive).unwrap();
    archive
}

#[cfg(unix)]
#[test]
fn a_linux_release_carries_the_vision_tier_and_installs_it_unpacked() {
    use std::os::unix::fs::PermissionsExt;
    let release = signed_with_vision("engine-linux-x86-64", 4, &vision_archive());
    let checked = check_release(&release.folder, &anchors_of(&release.keys), PLATFORM).unwrap();
    assert!(checked.has_vision);
    // The offered folder holds no tree: nothing to compare, and no --vision.
    verify_vision_in_place(&checked).unwrap();
    assert!(matches!(
        check_vision_paths(&checked, Path::new("/x"), Path::new("/y")),
        Err(ReleaseError::VisionNotUnpacked(_))
    ));
    let prefix = anet_test_support::private_temp_dir();
    assert!(install_release(&checked, prefix.path()).unwrap());
    let installed = release_folder(prefix.path(), 4);
    let vision = installed.join(VISION_FOLDER);
    let mode = |path: &str| {
        std::fs::metadata(vision.join(path))
            .unwrap()
            .permissions()
            .mode()
            & 0o777
    };
    assert_eq!(mode("bin/anet-vision"), 0o755);
    assert_eq!(mode("lib/libz.so.1"), 0o644);
    assert_eq!(
        std::fs::read_link(vision.join("lib/libz.so")).unwrap(),
        PathBuf::from("libz.so.1")
    );

    // VRL-7: the installed folder checks with its tree, and every change
    // to the tree is found.
    let reinstalled = check_release_folder(
        &installed,
        &anchors_of(&release.keys),
        PLATFORM,
        EngineVariant::Cpu,
        true,
    )
    .unwrap();
    verify_files_in_place(&reinstalled).unwrap();
    verify_vision_in_place(&reinstalled).unwrap();
    std::fs::write(vision.join("lib/extra.so"), b"planted").unwrap();
    assert!(matches!(
        verify_vision_in_place(&reinstalled),
        Err(ReleaseError::VisionArchive(
            anet_trust::vision_archive::VisionArchiveError::Mismatch { .. }
        ))
    ));
    std::fs::remove_file(vision.join("lib/extra.so")).unwrap();
    std::fs::set_permissions(
        vision.join("bin/anet-vision"),
        std::fs::Permissions::from_mode(0o777),
    )
    .unwrap();
    assert!(verify_vision_in_place(&reinstalled).is_err());
    std::fs::set_permissions(
        vision.join("bin/anet-vision"),
        std::fs::Permissions::from_mode(0o755),
    )
    .unwrap();
    verify_vision_in_place(&reinstalled).unwrap();

    // An offered folder never brings its own tree.
    std::fs::create_dir(release.folder.join(VISION_FOLDER)).unwrap();
    assert!(
        refusal(check_release(
            &release.folder,
            &anchors_of(&release.keys),
            PLATFORM
        ))
        .contains("not a regular file")
    );

    // VRL-8: the worker and its install must be the release's own.
    let executable = vision.join("bin/anet-vision");
    check_vision_paths(&reinstalled, &executable, &vision).unwrap();
    let elsewhere = anet_test_support::private_temp_dir();
    std::fs::create_dir_all(elsewhere.path().join("bin")).unwrap();
    std::fs::write(elsewhere.path().join("bin/anet-vision"), b"unsigned").unwrap();
    assert!(matches!(
        check_vision_paths(
            &reinstalled,
            &elsewhere.path().join("bin/anet-vision"),
            &vision
        ),
        Err(ReleaseError::VisionOutsideRelease {
            option: "--vision",
            ..
        })
    ));
    assert!(matches!(
        check_vision_paths(&reinstalled, &executable, elsewhere.path()),
        Err(ReleaseError::VisionOutsideRelease {
            option: "--vision-install",
            ..
        })
    ));
    let linked = elsewhere.path().join("linked");
    std::os::unix::fs::symlink(&vision, &linked).unwrap();
    check_vision_paths(&reinstalled, &linked.join("bin/anet-vision"), &linked).unwrap();
}

#[cfg(unix)]
#[test]
fn a_release_without_the_vision_tier_serves_no_vision() {
    let release = signed(5);
    let checked = check_release(&release.folder, &anchors_of(&release.keys), PLATFORM).unwrap();
    assert!(!checked.has_vision);
    assert!(matches!(
        check_vision_paths(&checked, Path::new("/x"), Path::new("/y")),
        Err(ReleaseError::NoVisionInRelease(5))
    ));
}

#[cfg(unix)]
#[test]
fn only_linux_releases_carry_the_vision_tier() {
    let release = signed_with_vision("engine-macos-aarch64", 1, &vision_archive());
    // The macOS file list differs only in its library; the vision archive is
    // refused before the list is compared.
    let reason = refusal(check_release(
        &release.folder,
        &anchors_of(&release.keys),
        Platform::MacosAarch64,
    ));
    assert!(reason.contains(VISION_ARCHIVE), "{reason}");
}

#[cfg(unix)]
#[test]
fn a_damaged_vision_archive_installs_nothing() {
    let mut archive = vision_archive();
    let length = archive.len();
    archive.truncate(length - 1024 - 200);
    archive.extend(std::iter::repeat_n(0u8, 200));
    let release = signed_with_vision("engine-linux-x86-64", 6, &archive);
    let checked = check_release(&release.folder, &anchors_of(&release.keys), PLATFORM).unwrap();
    let prefix = anet_test_support::private_temp_dir();
    assert!(matches!(
        install_release(&checked, prefix.path()),
        Err(ReleaseError::VisionArchive(_))
    ));
    assert!(!release_folder(prefix.path(), 6).exists());
    assert!(!prefix.path().join("releases/6.partial").exists());
    assert!(ReleaseState::read(prefix.path()).unwrap().is_none());
}

/// specs/0106, CRL-1 and CRL-2: a build without the CUDA features is the
/// CPU variant, CUDA roles carry their variant, and an engine refuses a
/// release of another variant naming both roles.
#[test]
fn an_engine_takes_only_releases_of_its_own_variant() {
    assert_eq!(EngineVariant::of_this_build(), EngineVariant::Cpu);
    assert_eq!(
        role(Platform::LinuxX86_64, EngineVariant::Cuda),
        "engine-linux-x86-64-cuda"
    );
    assert_eq!(
        role(Platform::LinuxAarch64, EngineVariant::CudaJetpack6),
        "engine-linux-aarch64-cuda-jetpack6"
    );
    let names: Vec<String> = release_files(PLATFORM).into_iter().collect();
    let cuda = signed_with(&names, "engine-linux-x86-64-cuda", BundleKind::Base, 2);
    let reason = refusal(check_release(
        &cuda.folder,
        &anchors_of(&cuda.keys),
        PLATFORM,
    ));
    assert!(
        reason.contains("its role is engine-linux-x86-64-cuda")
            && reason.contains("takes engine-linux-x86-64"),
        "{reason}"
    );
    let accepted = check_release_folder(
        &cuda.folder,
        &anchors_of(&cuda.keys),
        PLATFORM,
        EngineVariant::Cuda,
        false,
    )
    .unwrap();
    assert_eq!(accepted.number, 2);
    let cpu = signed(3);
    let reason = refusal(check_release_folder(
        &cpu.folder,
        &anchors_of(&cpu.keys),
        PLATFORM,
        EngineVariant::Cuda,
        false,
    ));
    assert!(reason.contains("engine-linux-x86-64-cuda"), "{reason}");
}

/// specs/0144, LCF-16: a first install cut off before its record leaves a
/// folder without one; the next install names it and replaces it, even
/// with an older release, since no record ever said which are too old.
#[test]
fn a_release_folder_without_its_record_is_replaced() {
    let prefix = anet_test_support::private_temp_dir();
    let third = signed(3);
    let third_checked = check_release(&third.folder, &anchors_of(&third.keys), PLATFORM).unwrap();
    assert!(install_release(&third_checked, prefix.path()).unwrap());
    std::fs::remove_file(prefix.path().join("release-state.json")).unwrap();

    let second = signed(2);
    let second_checked =
        check_release(&second.folder, &anchors_of(&second.keys), PLATFORM).unwrap();
    assert!(install_release(&second_checked, prefix.path()).unwrap());
    assert_eq!(installed_releases(prefix.path()).unwrap(), vec![2]);
    assert_eq!(
        ReleaseState::read(prefix.path()).unwrap(),
        Some(ReleaseState {
            highest: 2,
            digest: second_checked.digest
        })
    );

    std::fs::remove_file(prefix.path().join("release-state.json")).unwrap();
    assert!(install_release(&second_checked, prefix.path()).unwrap());
    assert_eq!(installed_releases(prefix.path()).unwrap(), vec![2]);
}

/// specs/0144, LCF-15: a release whose service install is taken back leaves the record as it was,
/// so installing it again copies it, and the release before it is still the highest.
#[test]
fn a_taken_back_install_is_copied_again() {
    let prefix = anet_test_support::private_temp_dir();
    let second = signed(2);
    let second_checked =
        check_release(&second.folder, &anchors_of(&second.keys), PLATFORM).unwrap();
    assert!(install_release(&second_checked, prefix.path()).unwrap());
    let record_before = ReleaseState::read(prefix.path()).unwrap();

    let third = signed(3);
    let third_checked = check_release(&third.folder, &anchors_of(&third.keys), PLATFORM).unwrap();
    assert!(install_release(&third_checked, prefix.path()).unwrap());
    take_back_install(prefix.path(), 3, record_before).unwrap();
    assert_eq!(installed_releases(prefix.path()).unwrap(), vec![2]);
    assert_eq!(ReleaseState::read(prefix.path()).unwrap(), record_before);

    assert!(install_release(&third_checked, prefix.path()).unwrap());
    assert_eq!(installed_releases(prefix.path()).unwrap(), vec![2, 3]);

    let first_install = anet_test_support::private_temp_dir();
    assert!(install_release(&second_checked, first_install.path()).unwrap());
    take_back_install(first_install.path(), 2, None).unwrap();
    assert_eq!(ReleaseState::read(first_install.path()).unwrap(), None);
    assert!(install_release(&second_checked, first_install.path()).unwrap());
}
